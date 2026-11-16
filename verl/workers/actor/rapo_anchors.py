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
"""Reflection-anchor selection utilities for RAPO.

RAPO only updates a sparse set of decoding steps, called *reflection anchors*.
An anchor is a high-entropy position in the native decoding distribution:
``A = TopK_{t in [T]} { c_t }[ floor(rho * T) ]`` where ``c_t`` is the
(next-token) entropy of the current policy at position ``t`` and ``rho`` is
the anchor ratio (top 20% in the paper).
"""

from __future__ import annotations

import torch

__all__ = ["topk_anchor_mask", "expand_anchor_windows"]


def topk_anchor_mask(entropy: torch.Tensor, response_mask: torch.Tensor, ratio: float = 0.2) -> torch.Tensor:
    """Select the top-``ratio`` highest-entropy response positions as anchors.

    Args:
        entropy: Token entropy of the current policy, shape ``[B, T]``.
        response_mask: Binary mask of response tokens, shape ``[B, T]``.
        ratio: Fraction of response positions kept as anchors.

    Returns:
        A float mask of shape ``[B, T]`` with 1 at anchor positions and 0 elsewhere.
    """
    if ratio <= 0 or ratio > 1:
        raise ValueError(f"anchor ratio must be in (0, 1], got {ratio}")
    entropy_score = entropy.detach()
    anchor_mask = torch.zeros_like(response_mask, dtype=entropy.dtype)
    for b in range(entropy_score.size(0)):
        valid_idx = torch.nonzero(response_mask[b].bool(), as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            continue
        num_top = max(1, int(valid_idx.numel() * ratio))
        selected = torch.topk(entropy_score[b, valid_idx], k=num_top).indices
        anchor_mask[b, valid_idx[selected]] = 1.0
    return anchor_mask


def expand_anchor_windows(anchor_mask: torch.Tensor, response_mask: torch.Tensor, window_size: int) -> torch.Tensor:
    """Expand every anchor into a causal window of ``window_size`` tokens.

    Each anchor at position ``t`` covers positions ``t, ..., t + w - 1`` (clipped
    at the next anchor or the sequence end). Overlapping windows are merged.

    Args:
        anchor_mask: Binary anchor mask of shape ``[B, T]``.
        response_mask: Binary mask of response tokens, shape ``[B, T]``.
        window_size: Window length ``w >= 1``. ``w = 1`` keeps the anchors as-is.

    Returns:
        A float mask of shape ``[B, T]`` covering the anchor windows.
    """
    if window_size <= 1:
        return anchor_mask * response_mask
    expanded_mask = anchor_mask.clone()
    bsz, seq_len = expanded_mask.shape
    for b in range(bsz):
        pos = torch.nonzero(expanded_mask[b], as_tuple=False).squeeze(-1)
        if pos.numel() == 0:
            continue
        next_pos = torch.cat([pos[1:], pos.new_tensor([seq_len])], dim=0)
        win_len = torch.minimum(pos.new_tensor(window_size), next_pos - pos)
        for i in range(pos.numel()):
            cur_pos = int(pos[i].item())
            w = int(win_len[i].item())
            if w > 0:
                expanded_mask[b, cur_pos : cur_pos + w] = 1.0
    return expanded_mask * response_mask
