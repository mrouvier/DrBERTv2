"""Mixture-of-Experts feed-forward layer (token-choice top-k routing).

Two implementations sharing the same parameters:
* ``dropless``: tokens are sorted by expert and every expert runs on exactly its tokens
  (no token dropped). Data-dependent shapes; every expert is always called (possibly on
  zero tokens) so all parameters stay in the autograd graph, which DDP requires.
* ``capacity``: GShard/Switch-style dispatch into fixed-size expert buffers
  (capacity = capacity_factor * tokens * top_k / num_experts) computed with batched
  matmuls. Static shapes (torch.compile friendly); overflowing assignments are dropped
  and the token then only goes through the residual connection.

Auxiliary losses: Switch load-balancing loss and ST-MoE router z-loss.

An expert is an FFN: act(x w1 + b1) w2 + b2, or gated (``gated``, model.ffn_type geglu / swiglu)
(act(x w1 + b1) * (x w3 + b3)) w2 + b2, with the names of Mixtral (w1 activated, w3 linear).

Shipped with the exported MoE models (see deberta.py): it only imports torch.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def weighted_auxiliary_loss(aux: List[torch.Tensor], aux_loss_weight: float, z_loss_weight: float) -> torch.Tensor:
    """Auxiliary loss of a model: load-balancing loss and z-loss averaged over its MoE layers, then weighted.

    ``aux`` has one ``[load_balancing, z_loss, max_load]`` tensor per MoE layer (``MoEFeedForward.forward``).
    """
    load_balancing, z_loss, _ = torch.stack(aux).float().mean(dim=0)
    return aux_loss_weight * load_balancing + z_loss_weight * z_loss


class MoEFeedForward(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        activation: Callable[[torch.Tensor], torch.Tensor],
        implementation: str = "dropless",
        capacity_factor: float = 1.25,
        normalize_top_k: bool = True,
        router_jitter: float = 0.0,
        num_shared_experts: int = 0,
        initializer_range: float = 0.02,
        gated: bool = False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.act = activation
        self.implementation = implementation
        self.capacity_factor = capacity_factor
        self.normalize_top_k = normalize_top_k
        self.router_jitter = router_jitter
        self.initializer_range = initializer_range
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        self.w1_bias = nn.Parameter(torch.zeros(num_experts, intermediate_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size))
        self.w2_bias = nn.Parameter(torch.zeros(num_experts, hidden_size))
        if gated:  # linear branch of the gated experts
            self.w3 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
            self.w3_bias = nn.Parameter(torch.zeros(num_experts, intermediate_size))
        else:
            self.w3 = self.w3_bias = None
        if num_shared_experts > 0:
            self.shared_in = nn.Linear(hidden_size, intermediate_size * num_shared_experts)
            self.shared_up = nn.Linear(hidden_size, intermediate_size * num_shared_experts) if gated else None
            self.shared_out = nn.Linear(intermediate_size * num_shared_experts, hidden_size)
        else:
            self.shared_in = self.shared_up = self.shared_out = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = self.initializer_range
        for weight in (self.w1, self.w2, self.w3):
            if weight is not None:
                nn.init.normal_(weight, std=std)
        for bias in (self.w1_bias, self.w2_bias, self.w3_bias):
            if bias is not None:
                nn.init.zeros_(bias)
        nn.init.normal_(self.router.weight, std=std)

    # ------------------------------------------------------------------ dispatch
    def _expert(self, x: torch.Tensor, e: int) -> torch.Tensor:
        h = self.act(torch.addmm(self.w1_bias[e], x, self.w1[e]))
        if self.w3 is not None:
            h = h * torch.addmm(self.w3_bias[e], x, self.w3[e])
        return torch.addmm(self.w2_bias[e], h, self.w2[e])

    def _dropless(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        n_tokens, _ = x.shape
        flat_expert = topk_idx.reshape(-1)  # assignment a = token * k + slot
        order = torch.argsort(flat_expert, stable=True)
        token_of = torch.div(order, self.top_k, rounding_mode="floor")
        counts = torch.bincount(flat_expert, minlength=self.num_experts).tolist()
        xs = x.index_select(0, token_of)
        outputs = []
        start = 0
        for e, count in enumerate(counts):
            outputs.append(self._expert(xs[start : start + count], e))
            start += count
        ys = torch.cat(outputs, dim=0)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        ys = ys.index_select(0, inverse).view(n_tokens, self.top_k, -1)
        return (ys * topk_w.unsqueeze(-1).to(ys.dtype)).sum(dim=1)

    def _capacity(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        n_tokens, hidden = x.shape
        k, n_exp = self.top_k, self.num_experts
        capacity = max(1, math.ceil(self.capacity_factor * n_tokens * k / n_exp))
        # slot-major order: every token's first choice gets priority over second choices
        expert = topk_idx.t().reshape(-1)  # [k * N]
        weight = topk_w.t().reshape(-1)
        token = torch.arange(k * n_tokens, device=x.device) % n_tokens
        one_hot = F.one_hot(expert, n_exp)
        position = (one_hot.cumsum(dim=0) * one_hot).sum(dim=-1) - 1
        keep = position < capacity
        dest = torch.where(keep, expert * capacity + position, torch.full_like(position, n_exp * capacity))
        buffer = x.new_zeros(n_exp * capacity + 1, hidden).index_add(0, dest, x.index_select(0, token))
        buffer = buffer[:-1].view(n_exp, capacity, hidden)
        h = self.act(torch.baddbmm(self.w1_bias.unsqueeze(1), buffer, self.w1))
        if self.w3 is not None:
            h = h * torch.baddbmm(self.w3_bias.unsqueeze(1), buffer, self.w3)
        out = torch.baddbmm(self.w2_bias.unsqueeze(1), h, self.w2).reshape(n_exp * capacity, hidden)
        out = torch.cat([out, out.new_zeros(1, hidden)], dim=0)  # dropped assignments -> 0
        per_assignment = out.index_select(0, dest) * weight.unsqueeze(-1).to(out.dtype)
        return per_assignment.view(k, n_tokens, hidden).sum(dim=0)

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: [B, L, d]. Returns (output [B, L, d], aux = [load_balancing, z_loss, max_load])."""
        batch, length, hidden = x.shape
        flat = x.reshape(-1, hidden)
        router_in = flat
        if self.training and self.router_jitter > 0:
            noise = torch.empty_like(router_in).uniform_(1.0 - self.router_jitter, 1.0 + self.router_jitter)
            router_in = router_in * noise
        with torch.autocast(device_type=x.device.type, enabled=False):  # router in fp32
            logits = F.linear(router_in.float(), self.router.weight.float())
        probs = logits.softmax(dim=-1)
        topk_w, topk_idx = probs.topk(self.top_k, dim=-1)
        if self.normalize_top_k and self.top_k > 1:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        if self.implementation == "capacity":
            y = self._capacity(flat, topk_idx, topk_w)
        else:
            y = self._dropless(flat, topk_idx, topk_w)
        if self.shared_in is not None:
            h = self.act(self.shared_in(flat))
            if self.shared_up is not None:
                h = h * self.shared_up(flat)
            y = y + self.shared_out(h).to(y.dtype)

        # auxiliary losses, computed over real (non padding) tokens
        assigned = F.one_hot(topk_idx, self.num_experts).sum(dim=1).to(probs.dtype)  # [N, E]
        z = torch.logsumexp(logits, dim=-1).pow(2)
        if token_mask is not None:
            m = token_mask.reshape(-1).to(probs.dtype)
            denom = m.sum().clamp(min=1.0)
            assigned = assigned * m.unsqueeze(-1)
            mean_probs = (probs * m.unsqueeze(-1)).sum(dim=0) / denom
            z_loss = (z * m).sum() / denom
        else:
            denom = torch.tensor(float(flat.shape[0]), device=x.device)
            mean_probs = probs.mean(dim=0)
            z_loss = z.mean()
        fraction = assigned.sum(dim=0) / (denom * self.top_k)
        lb_loss = self.num_experts * (fraction * mean_probs).sum()
        max_load = (fraction.max() * self.num_experts).detach()
        aux = torch.stack([lb_loss, z_loss, max_load])
        return y.view(batch, length, hidden), aux
