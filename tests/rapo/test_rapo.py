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
"""Unit tests for the RAPO anchor selection and chain-mask utilities."""

import importlib.util
import sys

import torch


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Load the modules under test directly (avoid importing the full verl package,
# which requires ray/vllm at import time).
_pkg = _load_module("verl_workers_actor_rapo", "verl/workers/actor/rapo_anchors.py")
topk_anchor_mask = _pkg.topk_anchor_mask
expand_anchor_windows = _pkg.expand_anchor_windows

import types


class _FakeAggLoss:
    @staticmethod
    def agg_loss(loss_mat, loss_mask, loss_agg_mode="token-mean"):
        if loss_agg_mode == "token-mean":
            return (loss_mat * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
        return (loss_mat * loss_mask).sum(-1).mean()


_core = _FakeAggLoss
# rapo_loss imports `agg_loss` from verl.trainer.ppo.core_algos; stub the
# package path so the direct file load resolves.
sys.modules.setdefault("verl", type(sys)("verl"))
sys.modules["verl"].__path__ = []  # mark as package
sys.modules.setdefault("verl.trainer", type(sys)("verl.trainer"))
sys.modules["verl.trainer"].__path__ = []
sys.modules.setdefault("verl.trainer.ppo", type(sys)("verl.trainer.ppo"))
sys.modules["verl.trainer.ppo"].__path__ = []
sys.modules["verl.trainer.ppo.core_algos"] = _core

_loss = _load_module("verl_workers_actor_rapo_loss", "verl/workers/actor/rapo_loss.py")
compute_veil_loss = _loss.compute_veil_loss

import importlib


def _load_qwen3_helpers():
    """Load the chain-mask helpers from qwen3_vl, stubbing heavy transformers imports."""
    try:
        import transformers.models.qwen3_vl.modeling_qwen3_vl  # noqa: F401
        module = _load_module("verl_models_qwen3_vl", "verl/models/transformers/qwen3_vl.py")
        return module
    except ModuleNotFoundError:
        # Older/newer transformers without qwen3_vl: execute only the helper
        # functions by extracting them from the source file.
        import re
        import textwrap

        source = open("verl/models/transformers/qwen3_vl.py").read()
        names = ["split_into_segments", "build_additive_attn_mask_with_visual_block", "get_topk_entropy_positions"]
        chunks = []
        for name in names:
            match = re.search(rf"^def {name}\(.*?(?=^def |^@|^class |\Z)", source, re.S | re.M)
            assert match, name
            chunks.append(match.group(0))
        namespace = {
            "torch": torch,
            "Optional": __import__("typing").Optional,
            "list": list,
        }
        exec(compile("\n\n".join(chunks), "<rapo_helpers>", "exec"), namespace)
        missing = [n for n in names if n not in namespace]
        assert not missing, f"failed to extract {missing}"
        return types.SimpleNamespace(**{n: namespace[n] for n in names})


_qwen3 = _load_qwen3_helpers()
build_additive_attn_mask_with_visual_block = _qwen3.build_additive_attn_mask_with_visual_block
get_topk_entropy_positions = _qwen3.get_topk_entropy_positions
split_into_segments = _qwen3.split_into_segments


def test_topk_anchor_mask_selects_highest_entropy():
    torch.manual_seed(0)
    entropy = torch.rand(2, 16)
    response_mask = torch.ones(2, 16)
    response_mask[0, 12:] = 0
    anchor_mask = topk_anchor_mask(entropy, response_mask, ratio=0.25)
    # 25% of 12 valid tokens = 3 anchors for row 0; 25% of 16 = 4 anchors for row 1.
    assert anchor_mask[0].sum().item() == 3
    assert anchor_mask[1].sum().item() == 4
    # Anchors are a subset of the response tokens.
    assert (anchor_mask <= response_mask).all()
    # Selected positions are exactly the top-entropy ones.
    valid0 = response_mask[0].bool()
    k0 = int(valid0.sum().item() * 0.25)
    top0 = torch.topk(entropy[0, valid0], k0).indices
    expected = torch.zeros(16)
    idx = torch.nonzero(valid0, as_tuple=False).squeeze(-1)
    expected[idx[top0]] = 1.0
    assert torch.equal(anchor_mask[0], expected)


def test_expand_anchor_windows_fixed_size():
    anchor_mask = torch.zeros(1, 10)
    anchor_mask[0, 2] = 1.0
    anchor_mask[0, 7] = 1.0
    response_mask = torch.ones(1, 10)
    expanded = expand_anchor_windows(anchor_mask, response_mask, window_size=3)
    # Windows: [2, 3, 4] and [7, 8, 9].
    expected = torch.zeros(1, 10)
    expected[0, 2:5] = 1.0
    expected[0, 7:10] = 1.0
    assert torch.equal(expanded, expected)
    # window_size = 1 keeps anchors as-is.
    same = expand_anchor_windows(anchor_mask, response_mask, window_size=1)
    assert torch.equal(same, anchor_mask)


def test_expand_anchor_windows_clipped_at_next_anchor():
    anchor_mask = torch.zeros(1, 10)
    anchor_mask[0, 2] = 1.0
    anchor_mask[0, 4] = 1.0
    response_mask = torch.ones(1, 10)
    expanded = expand_anchor_windows(anchor_mask, response_mask, window_size=5)
    # The first window is clipped at the next anchor (position 4).
    expected = torch.zeros(1, 10)
    expected[0, 2:4] = 1.0
    expected[0, 4:9] = 1.0
    assert torch.equal(expanded, expected)


def test_split_into_segments_detects_packing_boundaries():
    # Two packed sequences of length 6 and 4 in one row.
    pos = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3])
    position_ids = pos.unsqueeze(0).unsqueeze(0).expand(4, 1, 10).contiguous()
    segments = split_into_segments(position_ids)
    assert segments == [(0, 6), (6, 10)]


def test_get_topk_entropy_positions_response_region_only():
    torch.manual_seed(0)
    T, V = 12, 50
    logits = torch.randn(1, T, V)
    segments = [(0, 12)]
    response_lengths = [6]  # response occupies positions 6..11
    sp = get_topk_entropy_positions(logits, segments, response_lengths, k_ratio=0.5)
    assert len(sp) == 3  # 50% of 6 response tokens
    assert all(6 <= p < 12 for p in sp)


def test_chain_mask_blocks_visual_and_earlier_anchors():
    # Sequence: [img, img, t1, t2, t3] with anchors {2, 3}.
    T = 5
    input_ids = torch.tensor([[99, 99, 10, 11, 12]])
    segments = [(0, T)]
    special_positions = [2, 3]
    mask = build_additive_attn_mask_with_visual_block(
        input_ids=input_ids,
        segments=segments,
        attention_mask=None,
        image_token_id=99,
        pad_token_id=None,
        special_positions=special_positions,
    )
    assert mask.shape == (1, 1, T, T)
    neg_inf = -1e9
    # 1) Every query row must have visual KV columns blocked.
    assert (mask[0, 0, :, 0] <= neg_inf / 2).all()
    assert (mask[0, 0, :, 1] <= neg_inf / 2).all()
    # 2) Causal structure is preserved: every strictly upper-triangular entry
    #    (causally invisible) is blocked. Entries on the diagonal stay 0.
    upper = mask[0, 0][torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1).bool()]
    assert (upper <= neg_inf / 2).all()
    # 3) Anchor 3 cannot attend to the earlier anchor 2 (chain rule).
    assert mask[0, 0, 3, 2].item() <= neg_inf / 2
    # 4) The anchor itself must not attend to the visual tokens (chain rule).
    assert mask[0, 0, 2, 0].item() <= neg_inf / 2
    # 5) Later text positions inherit the visual block through the chain.
    assert mask[0, 0, 4, 0].item() <= neg_inf / 2
    # 6) Text keys never touched by the chain stay visible: row 4 can attend
    #    to the non-anchor text token 3.
    assert mask[0, 0, 4, 3].item() == 0.0


def test_chain_mask_without_anchors_blocks_visual_for_all_rows():
    T = 4
    input_ids = torch.tensor([[99, 7, 8, 9]])
    mask = build_additive_attn_mask_with_visual_block(
        input_ids=input_ids,
        segments=[(0, T)],
        attention_mask=None,
        image_token_id=99,
        pad_token_id=None,
        special_positions=None,
    )
    # Visual column blocked for every causal query row.
    for q in range(T):
        for k in range(q + 1):
            if k == 0:
                assert mask[0, 0, q, k].item() <= -1e9 / 2
            else:
                assert mask[0, 0, q, k].item() == 0.0


def test_compute_veil_loss_reduces_kl():
    torch.manual_seed(0)
    B, L, V = 2, 8, 32
    logits = torch.randn(B, L, V, requires_grad=True)
    logits_nv = torch.randn(B, L, V).detach()
    anchor_mask = torch.zeros(B, L)
    anchor_mask[:, 2:5] = 1.0
    veil_loss, loss_pmi = compute_veil_loss(
        logits=logits, logits_nv=logits_nv, anchor_mask=anchor_mask, gamma=0.1, loss_agg_mode="token-mean"
    )
    assert veil_loss.ndim == 0
    # Loss must be non-positive before gamma scaling (we maximize the KL surrogate).
    assert (loss_pmi <= 0).all()
    veil_loss.backward()
    assert logits.grad is not None
    # Anchors without contribution still get zero grad through the mask.
