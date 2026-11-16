# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Chain-masked visual-contrastive (``veil``) loss for RAPO.

For each sampled trajectory, RAPO runs an extra *vision-reduced* forward pass
under the chain mask: visual tokens are blocked for the anchor queries and
information leakage through earlier anchors is cut. The divergence between
the vision-conditioned distribution ``p_v`` and the vision-reduced reference
``p_nv`` measures how much the next step still depends on visual access, and
is used as a finite-window surrogate for downstream visual dependence:

    loss_veil = -gamma * w_br * sqrt(KL(p_v || p_nv))       on anchor windows

where ``w_br = clamp(exp(H(p_v)) - 2, min=0)`` is the stop-gradient
branching-room weight. Minimizing this loss encourages visual influence to
persist (propagate) over the subsequent tokens.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from verl.trainer.ppo.core_algos import agg_loss

__all__ = ["compute_veil_loss"]


def compute_veil_loss(
    logits: torch.Tensor,
    logits_nv: torch.Tensor,
    anchor_mask: torch.Tensor,
    gamma: float = 1.0,
    loss_agg_mode: str = "token-mean",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the chain-masked visual-contrastive KL loss.

    Args:
        logits: Vision-conditioned logits of response tokens, ``[B, L, V]``.
        logits_nv: Vision-reduced (chain-masked) logits, ``[B, L, V]``.
        anchor_mask: Binary mask of anchor (window) positions, ``[B, L]``.
        gamma: Coefficient ``gamma`` of the visual-dependence surrogate.
        loss_agg_mode: Loss aggregation mode (``token-mean`` by default).

    Returns:
        A tuple ``(veil_loss, loss_pmi)`` of scalar tensors.
    """
    log_p_v = F.log_softmax(logits, dim=-1)  # [B, L, V]
    log_p_nv = F.log_softmax(logits_nv, dim=-1)  # [B, L, V]
    p_v = log_p_v.exp()  # [B, L, V]

    # Token-wise KL(p_v || p_nv).
    kl = (p_v * (log_p_v - log_p_nv)).sum(dim=-1)  # [B, L]

    # Branching-room weight, stop-gradient.
    entropy_p_v = -(p_v * log_p_v).sum(dim=-1)  # [B, L]
    entropy_weight = torch.clamp(torch.exp(entropy_p_v) - 2.0, min=0.0).detach()

    pmi = entropy_weight * torch.sqrt(torch.clamp(kl, min=0.0) + 1e-8)  # [B, L]

    r_pmi = anchor_mask * pmi  # [B, L]
    loss_pmi = -r_pmi  # [B, L]
    veil_loss = gamma * loss_pmi  # [B, L]

    veil_loss = agg_loss(loss_mat=veil_loss, loss_mask=anchor_mask, loss_agg_mode=loss_agg_mode)
    return veil_loss, loss_pmi
