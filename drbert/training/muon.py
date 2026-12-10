"""Muon for the weight matrices, AdamW for the other parameters, in one optimizer.

Muon (K. Jordan et al., 2024) replaces the update of a weight matrix by its momentum orthogonalised
(approximately U V^T, for the momentum U S V^T), computed with a few Newton-Schulz iterations. Liu et
al. 2025 ("Muon is Scalable for LLM Training", Moonlight) make it usable with the hyper-parameters of
AdamW: the update of an A x B matrix is multiplied by 0.2 * sqrt(max(A, B)), which gives it the RMS of
an AdamW update, and the weight decay is decoupled as in AdamW. The embeddings, the output layers and
the norms stay on AdamW.

The parameter groups say which algorithm updates them (``use_muon``); a single optimizer keeps the
learning-rate schedulers, the gradient scaler and the checkpoints unchanged. With DDP, every rank
computes the same update from the same averaged gradients.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch

# coefficients of the quintic Newton-Schulz iteration (K. Jordan), also used by Liu et al. 2025
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def orthogonalize(matrix: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately U V^T for matrix = U S V^T, for each matrix of the last two dimensions (MoE experts:
    [experts, rows, cols]). The iteration brings the singular values close to 1 (roughly between 0.7 and
    1.2), which is what Muon needs, not an exact orthogonalisation. bfloat16 on GPU, as in Muon."""
    a, b, c = NS_COEFFICIENTS
    x = matrix.to(torch.bfloat16 if matrix.is_cuda else torch.float32)
    transposed = x.size(-2) > x.size(-1)
    if transposed:  # X X^T is then the smaller Gram matrix
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)  # singular values <= 1
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    if transposed:
        x = x.mT
    return x.to(matrix.dtype)


class Muon(torch.optim.Optimizer):
    """Groups with ``use_muon=True``: Muon (Nesterov momentum, Newton-Schulz, update scaled to the RMS of
    AdamW, decoupled weight decay). Other groups: AdamW with ``betas`` and ``eps``."""

    def __init__(self, params: Iterable, lr: float, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 update_scale: float = 0.2, betas=(0.9, 0.98), eps: float = 1e-6, weight_decay: float = 0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, update_scale=update_scale,
                        betas=tuple(betas), eps=eps, weight_decay=weight_decay, use_muon=False)
        super().__init__(params, defaults)
        for group in self.param_groups:
            if group["use_muon"] and any(p.ndim < 2 for p in group["params"]):
                raise ValueError("Muon only updates matrices (2-D, or 3-D for MoE experts)")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon(group)
            else:
                self._adamw(group)
        return loss

    def _muon(self, group: dict) -> None:
        lr, momentum = group["lr"], group["momentum"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p.grad)
            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(p.grad)
            update = p.grad.add(buf, alpha=momentum) if group["nesterov"] else buf
            update = orthogonalize(update, group["ns_steps"])
            scale = group["update_scale"] * math.sqrt(max(p.size(-2), p.size(-1)))
            p.mul_(1.0 - lr * group["weight_decay"])
            p.add_(update, alpha=-lr * scale)

    def _adamw(self, group: dict) -> None:
        lr, (beta1, beta2), eps = group["lr"], group["betas"], group["eps"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "exp_avg" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            step = state["step"]
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.lerp_(p.grad, 1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(p.grad, p.grad, value=1.0 - beta2)
            denom = (exp_avg_sq / (1.0 - beta2 ** step)).sqrt_().add_(eps)
            p.mul_(1.0 - lr * group["weight_decay"])
            p.addcdiv_(exp_avg, denom, value=-lr / (1.0 - beta1 ** step))
