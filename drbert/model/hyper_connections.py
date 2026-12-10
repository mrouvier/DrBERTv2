"""Hyper-connections: several residual streams instead of one.

* HC  : Zhu et al., "Hyper-Connections", ICLR 2025 (arXiv 2409.19606)
* mHC : DeepSeek-AI, "mHC: Manifold-Constrained Hyper-Connections" (arXiv 2512.24880)

A token is represented by n streams H [n, C] instead of one vector [C]. Around each sub-layer T
(attention or FFN, which normalises its own input: pre-norm), with M the mixing of the streams:

    x    = sum_j pre[j] H[j]                       the input of the sub-layer
    H[i] <- sum_j M[i, j] H[j] + post[i] T(x)

HC : pre = A_m, M = A_r^T, post = B. Static values at initialisation: A_m = e_(k mod n) (sub-layer k
     reads stream k mod n), A_r = I and B = 1. Dynamic HC adds s_alpha tanh(LN(H) W_alpha) to [A_m A_r]
     and s_beta tanh(LN(H) W_beta) to B, with W = 0 and s = 0.01 at initialisation.
mHC: pre = sigmoid(.), post = 2 sigmoid(.) and M = Sinkhorn-Knopp(.), a doubly stochastic matrix (rows
     and columns sum to 1). Products of such matrices stay doubly stochastic: through the layers, the
     composite mixing of the streams neither amplifies nor cancels the signal, which HC's unconstrained
     A_r can do. (.) = alpha vec(H) phi / rms(vec(H)) + bias, with phi = 0 and alpha = 0.01 at
     initialisation. The paper does not give the initial biases: those of HC are used, through the
     sigmoid (pre close to e_(k mod n), post = 1, M close to I).

The embedding is copied into the n streams, which are merged after the last layer and then normalised
(deberta.py). The streams, and the coefficients computed from them, are in float32 whatever the
autocast and the dtype of the weights. At initialisation the streams stay equal to each other, and both
variants compute the pre-norm residual connection.

Shipped with the exported models (deberta.py imports it): it imports nothing from the toolkit.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

KINDS = ("hc", "mhc")
# mHC, initial logits: H^pre (sigmoid 0.95 for stream k mod n, 0.05 for the others) and the diagonal of H^res
# (0.95 once doubly stochastic, with 4 streams)
PRE_INIT_LOGIT = 3.0
RES_INIT_LOGIT = 4.0


def sinkhorn_knopp(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    """exp(logits) normalised by columns then by rows, ``iterations`` times (mHC, Eq. 9).

    Computed in the log domain: same iterates, without overflow. The rows sum to 1 exactly, the
    columns up to a gap that shrinks with the iterations.
    """
    log_m = logits.float()
    for _ in range(iterations):
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
    return log_m.exp()


class HyperConnection(nn.Module):
    """The hyper-connection (``kind``: hc | mhc) around one sub-layer.

    ``index`` numbers the sub-layers: 2 * layer for the attention, 2 * layer + 1 for the FFN.
    The weights are set here, not by the init functions of the models (which leave this module alone).
    """

    def __init__(self, hidden_size: int, rate: int, index: int, kind: str = "hc", dynamic: bool = True,
                 gate_init: float = 0.01, sinkhorn_iterations: int = 20, eps: float = 1e-7):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"Unknown hyper-connection '{kind}': choose among {list(KINDS)}")
        n = rate
        self.kind, self.rate, self.dynamic = kind, n, dynamic
        self.sinkhorn_iterations, self.eps = sinkhorn_iterations, eps
        stream = index % n
        if kind == "hc":
            static_alpha = torch.zeros(n, n + 1)  # [A_m | A_r]: row j = what stream j gives
            static_alpha[stream, 0] = 1.0
            static_alpha[:, 1:] = torch.eye(n)
            self.static_alpha = nn.Parameter(static_alpha)
            self.static_beta = nn.Parameter(torch.ones(n))
            if dynamic:
                self.norm = nn.LayerNorm(hidden_size, eps=eps)
                self.dynamic_alpha = nn.Parameter(torch.zeros(hidden_size, n + 1))
                self.dynamic_beta = nn.Parameter(torch.zeros(hidden_size, 1))  # 2-D: weight decay, as W_alpha
                self.alpha_scale = nn.Parameter(torch.full((1,), gate_init))
                self.beta_scale = nn.Parameter(torch.full((1,), gate_init))
        else:
            pre_bias = torch.full((n,), -PRE_INIT_LOGIT)
            pre_bias[stream] = PRE_INIT_LOGIT
            self.pre_bias = nn.Parameter(pre_bias)
            self.post_bias = nn.Parameter(torch.zeros(n))
            self.res_bias = nn.Parameter(RES_INIT_LOGIT * torch.eye(n))
            if dynamic:
                self.phi = nn.Parameter(torch.zeros(n * hidden_size, n * n + 2 * n))  # [phi_pre | phi_post | phi_res]
                self.gate = nn.Parameter(torch.full((3,), gate_init))  # alpha_pre, alpha_post, alpha_res

    def extra_repr(self) -> str:
        return f"kind={self.kind}, rate={self.rate}, dynamic={self.dynamic}"

    @property
    def param_dtype(self) -> torch.dtype:
        return (self.static_beta if self.kind == "hc" else self.post_bias).dtype

    def width(self, streams: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streams [..., n, C] -> (input of the sub-layer [..., C], mixing M [..., n, n], output weights [..., n]).

        The input of the sub-layer is returned in the dtype of the weights (float32 under autocast).
        """
        with torch.autocast(device_type=streams.device.type, enabled=False):
            h = streams.float()
            if self.kind == "hc":
                alpha, beta = self.static_alpha.float(), self.static_beta.float()
                if self.dynamic:
                    normed = F.layer_norm(h, h.shape[-1:], self.norm.weight.float(), self.norm.bias.float(), self.eps)
                    alpha = alpha + self.alpha_scale.float() * torch.tanh(normed @ self.dynamic_alpha.float())
                    beta = beta + self.beta_scale.float() * torch.tanh(normed @ self.dynamic_beta.float()).squeeze(-1)
                pre, mix, post = alpha[..., 0], alpha[..., 1:].transpose(-1, -2), beta
            else:
                n = self.rate
                pre, post, res = self.pre_bias.float(), self.post_bias.float(), self.res_bias.float()
                if self.dynamic:
                    flat = h.flatten(-2)  # vec(H): [..., n * C]
                    proj = (flat @ self.phi.float()) * torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                    gate = self.gate.float()
                    pre = pre + gate[0] * proj[..., :n]
                    post = post + gate[1] * proj[..., n:2 * n]
                    res = res + gate[2] * proj[..., 2 * n:].unflatten(-1, (n, n))
                pre, post = torch.sigmoid(pre), 2.0 * torch.sigmoid(post)
                if res.requires_grad and res.dim() > 2:
                    # One matrix per token: the iterations are recomputed in the backward pass instead of stored
                    mix = checkpoint(sinkhorn_knopp, res, self.sinkhorn_iterations, use_reentrant=False)
                else:
                    mix = sinkhorn_knopp(res, self.sinkhorn_iterations)
            x = (pre.unsqueeze(-2) @ h).squeeze(-2)
        return x.to(self.param_dtype), mix, post

    def depth(self, streams: torch.Tensor, mix: torch.Tensor, post: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """The new streams: M H + post (x) output, with ``output`` [..., C] the output of the sub-layer."""
        with torch.autocast(device_type=streams.device.type, enabled=False):
            return mix @ streams.float() + post.unsqueeze(-1) * output.float().unsqueeze(-2)
