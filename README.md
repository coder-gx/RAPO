<div align="center">

# Reflection Anchors for Propagation-Aware Visual Retention in Long-Chain Multimodal Reasoning

</div>

<div align="center">

[![Project Page](https://img.shields.io/badge/🌐%20Project%20Page-Visit-blue)](https://coder-gx.github.io/RAPO)
[![arXiv](https://img.shields.io/badge/arXiv-2605.09614-b31b1b.svg)](https://arxiv.org/abs/2605.09614)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026%20Accepted-4B0082)](https://neurips.cc/)
[![OpenReview](https://img.shields.io/badge/OpenReview-Forum%208A2BE2)](https://openreview.net/forum?id=ntMmMXGVwZ)
[![GitHub](https://img.shields.io/badge/💻%20GitHub-Code-green)](https://github.com/coder-gx/RAPO)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Paper-yellow)](https://huggingface.co/papers/2605.09614)

</div>

This repository contains the official implementation of **RAPO** (Reflection-Anchor Policy Optimization), a GRPO-based reinforcement learning algorithm for long-chain multimodal reasoning.

Long chain-of-thought (CoT) reasoning improves large vision-language models (LVLMs), but **visual information often fades during generation**, limiting long-horizon multimodal reasoning. RAPO studies this problem from an information-theoretic standpoint and derives a lower bound on the downstream visual gain of a one-step intervention, which suggests two factors: **local branching room** (token entropy) and **downstream visual propagation potential** (suffix divergence from a vision-marginalized reference). Guided by this analysis, RAPO selects **high-entropy reflection anchors** and optimizes a **chain-masked finite-window KL surrogate** for downstream visual dependence — without modifying the inference-time decoder, adding extra modules, or relying on external perception heuristics.

<div align="center">
<img src="./assets/overview.png" width="900"/>
</div>

---

## 🚀 News

- **[2026-09-24]** 🎉 **RAPO is accepted to NeurIPS 2026!**
- **[2026-11-16]** Code release for RAPO, including GRPO and DAPO training scripts for Qwen3-VL-2B/8B, the evaluation pipeline, and the mechanism-analysis utilities.
- **[2026-05-10]** RAPO is accepted to the workshop (OpenReview). Paper and reviews are available on [arXiv](https://arxiv.org/abs/2605.09614).

---

## 🎯 The Problem: Visual Forgetting in Long-CoT Reasoning

Unlike text-only LLMs that effectively maintain context through linguistic recurrence, LVLMs struggle to sustain visual information across extended reasoning sequences. Later decoding steps follow the textual prefix and gradually lose dependence on the image. Existing methods either re-inject vision at inference time or train policies for stronger grounding, but *where* to intervene relies on perception heuristics rather than principled gain analysis, and *how* local visual influence propagates remains implicit.

RAPO addresses this with a simple algorithmic principle: **select intervention sites by uncertainty, and train interventions by propagation**.

<div align="center">
<img src="./assets/trajectory.png" width="900"/>
</div>
<p align="center">
  <em>Token-wise contrastive KL along trajectories. Correct trajectories retain larger residual KL and stronger late-stage visual dependence; RAPO amplifies this signal over GRPO.</em>
</p>

## ✨ Method: Reflection-Anchor Policy Optimization

RAPO reshapes the learning signal at sparse decoding steps:

1. **Reflection anchors.** Given a native trajectory, score every decoding step by its native entropy `c_t = H(p_theta(. | v, h_t))` and keep the top-`rho` (20%) highest-entropy positions. High-entropy positions coincide with reasoning-procedural tokens ("examine", "reconsider", ...), i.e. genuine branch points where local reshaping can still change the future.
2. **Chain-masked reference.** For each anchor `t_k`, the chain mask `M_{t_k}` blocks (i) visual access for the anchor query and (ii) information leakage through earlier anchors, while preserving the remaining textual chain. A second forward pass under this mask gives a tractable, in-RL vision-reduced reference `pi^mask_theta(. | h_{t_k}; M_{t_k})`.

<div align="center">
<img src="./assets/chain_mask.png" width="550"/>
</div>

3. **Propagation-aware surrogate.** For each anchor, RAPO maximizes a branching-room-weighted, chain-masked finite-window KL between the vision-conditioned distribution and the vision-reduced reference:

   `loss_veil = -gamma * w_br * sqrt(KL(p_v || p_nv))` on anchor windows, where `w_br = clamp(exp(H(p_v)) - 2, min=0)` is stop-gradient. The GRPO clipped surrogate itself is restricted to the anchor positions and normalized by the anchor length.

All other components of GRPO (rollouts, rewards, clipping, group normalization, KL penalty) remain unchanged, so RAPO is a drop-in replacement for the policy loss.

## 🏆 Main Results

RAPO establishes new state-of-the-art results across three experimental groups covering Qwen3-VL-2B/8B-Instruct, Qwen2.5-VL-7B-Instruct and Qwen2-VL-7B-Instruct (RAPO_G = GRPO-based, RAPO_D = DAPO-based; mean@8 accuracy %):

<div align="center">
<img src="./assets/results.png" width="900"/>
</div>

Highlights on Qwen3-VL-2B-Instruct (average over 6 benchmarks):

| Method | Avg. |
| --- | --- |
| Base | 37.16 |
| + GRPO | 40.79 |
| + PAPO_G | 40.44 |
| + VPPO_G | 40.90 |
| **+ RAPO_G (ours)** | **43.01** |

and on Qwen3-VL-8B-Instruct:

| Method | Avg. |
| --- | --- |
| Base | 49.56 |
| + GRPO | 53.38 |
| + PAPO_G | 53.50 |
| + VPPO_G | 53.85 |
| **+ RAPO_G (ours)** | **55.11** |

#### Faster convergence and superior stability

<div align="center">
<img src="./assets/training_dynamics.png" width="600"/>
</div>

#### Why it works: anchors are visually sensitive decision points, and RAPO propagates their influence

<div align="center">
<img src="./assets/anchor_analysis.png" width="900"/>
</div>

<div align="center">
<img src="./assets/propagation.png" width="900"/>
</div>

## 🚀 Getting Started

### 1. Recommended environment

- Python 3.10
- PyTorch 2.8.0
- CUDA 12.8
- 8 x NVIDIA GPUs (80GB+ recommended; tested on RTX PRO 6000 96GB)

### 2. Installation

```bash
# Create and activate a conda environment
conda create -n rapo python=3.10
conda activate rapo

# Clone the repository
git clone https://github.com/coder-gx/RAPO
cd RAPO

# Install dependencies
pip install -r requirements-cuda.txt   # torch 2.8.0 + cuda 12.8
pip install -e .
```

Alternatively, build the provided Docker image:

```bash
docker build -t rapo .
```

### 3. Data preparation

RAPO is trained on [ViRL39K](https://huggingface.co/datasets/TIGER-Lab/ViRL39K) (38,870 curated and verifiable multimodal QA pairs). Convert the raw JSON files to verl parquet format:

```bash
python examples/data_preprocess/virl.py \
    --train_data data/virl39k/virl39k_train.json \
    --test_data  data/virl39k/virl39k_test.json \
    --save_dir   data/virl39k
```

Each raw example is a JSON object with `question`, `answer` and `images` fields; the preprocessing script wraps them into the CoT prompt template used in the paper.

### 4. Training with RAPO

```bash
# RAPO on Qwen3-VL-2B-Instruct (Table 1, group (i))
bash examples/rapo/run_rapo_grpo_qwen3_vl_2b.sh

# RAPO on Qwen3-VL-8B-Instruct
bash examples/rapo/run_rapo_grpo_qwen3_vl_8b.sh

# GRPO baseline (same recipe, use_veil_loss=False)
bash examples/rapo/run_grpo_qwen3_vl_2b.sh

# RAPO on top of the DAPO recipe (RAPO_D)
bash examples/rapo/run_rapo_dapo_qwen3_vl_2b.sh
```

The key RAPO hyperparameters (exposed as actor config options) are:

| Option | Default | Description |
| --- | --- | --- |
| `actor_rollout_ref.actor.use_veil_loss` | `false` | Enable the RAPO loss on top of GRPO |
| `actor_rollout_ref.actor.veil_gamma` | `1.0` | Visual-dependence surrogate coefficient `gamma` (0.01 for 2B, 0.005 for 8B) |
| `actor_rollout_ref.actor.veil_window_size` | `1` | Finite-window length `w` (3 for 2B, 1 for 8B) |
| `actor_rollout_ref.actor.veil_anchor_ratio` | `0.2` | Anchor ratio `rho` (top 20% highest-entropy tokens) |

### 5. Merging checkpoints

verl saves FSDP-sharded checkpoints. Merge them into a single HuggingFace-format directory before evaluation:

```bash
bash scripts/merge_weights.sh \
    checkpoints/rapo_virl39k/rapo_qwen3_vl_2b/global_step_100/actor \
    checkpoints/rapo_qwen3_vl_2b_merged_step100
```

### 6. Evaluation

The `evaluation/` folder contains a self-contained vLLM inference pipeline (adapted from [EasyR1](https://github.com/hiyouga/EasyR1)) with the six benchmarks used in the paper. First edit `evaluation/utils/datasets/dataset_info.json` and point each `file_name` to your local benchmark JSON file, then run:

```bash
python evaluation/vllm_infer.py \
    --model_name_or_path checkpoints/rapo_qwen3_vl_2b_merged_step100 \
    --template qwen3_vl \
    --dataset mathvision_mini \
    --dataset_dir evaluation/utils/datasets \
    --save_name results/rapo_qwen3_vl_2b_mathvision_mini.jsonl \
    --cutoff_len 8192 \
    --max_new_tokens 8192 \
    --temperature 1.0 \
    --top_p 1.0 \
    --top_k -1 \
    --rollout_n 8 \
    --batch_size 512
```

See [the evaluation README](evaluation/README.md) for the full benchmark list. The main results report **mean accuracy @ 8** with sampling temperature 1.0. For Appendix H.2, the Base row is reused from the main experiments (temperature 1.0), while all four DAPO-based rows use temperature 0.6.

## 📚 Datasets and Benchmarks

| Split / Benchmark | Link |
| --- | --- |
| Training: ViRL39K | [`TIGER-Lab/ViRL39K`](https://huggingface.co/datasets/TIGER-Lab/ViRL39K) |
| MathVision | [`MathLLMs/MathVision`](https://huggingface.co/datasets/MathLLMs/MathVision) |
| MathVerse | [`AI4Math/MathVerse`](https://huggingface.co/datasets/AI4Math/MathVerse) |
| EMMA-mini | [`nandiniabh/EMMA-mini`](https://huggingface.co/datasets/nandiniabh/EMMA-mini) |
| LogicVista | [`lscpku/LogicVista`](https://huggingface.co/datasets/lscpku/LogicVista) |
| MMMU-Pro | [`MMMU/MMMU_Pro`](https://huggingface.co/datasets/MMMU/MMMU_Pro) |
| RealWorldQA | [`xai-org/RealworldQA`](https://huggingface.co/datasets/xai-org/RealworldQA) |

## 🌐 Project page

The project page is served from `docs/` via GitHub Pages and is available at
<https://coder-gx.github.io/RAPO/>. To preview it locally with the same
`/RAPO/` URL prefix as Pages:

```bash
python3 scripts/preview.py   # then open http://127.0.0.1:8000/RAPO/
```

The page is plain static HTML/CSS/JS with relative asset paths — edit
`docs/index.html`, `docs/assets/style.css`, `docs/assets/script.js` and
`docs/assets/images/`. In **Settings → Pages** choose *Deploy from a branch*,
branch `main`, folder `/docs`.

## 🧠 Implementation overview

RAPO is implemented on top of [veRL](https://github.com/volcengine/verl). The core changes are:

- `verl/workers/actor/rapo_anchors.py` — reflection-anchor selection (top-`rho` entropy) and window expansion.
- `verl/workers/actor/rapo_loss.py` — chain-masked visual-contrastive KL surrogate.
- `verl/workers/actor/dp_actor.py` — wires the RAPO loss into the GRPO update; runs the extra chain-masked forward pass when `use_veil_loss=True`.
- `verl/models/transformers/qwen3_vl.py` / `qwen2_vl.py` / `gemma3.py` — chain-mask construction and the second (stop-gradient) masked forward pass for each supported backbone.
- `verl/trainer/config/actor/actor.yaml` — exposes `use_veil_loss`, `veil_gamma`, `veil_window_size` and `veil_anchor_ratio`.

Setting `use_veil_loss=False` recovers exactly the GRPO baseline.

## 📜 Citation

If you find RAPO useful in your research, please cite:

```bibtex
@article{gong2026reflection,
  title={Reflection Anchors for Propagation-Aware Visual Retention in Long-Chain Multimodal Reasoning},
  author={Gong, Xuan and Huang, Hanbo and Zheng, Hao and Zhang, Yiran and Dai, Wenbin and Zhao, Weishu and Liang, Shiyu},
  journal={arXiv preprint arXiv:2605.09614},
  year={2026}
}
```

---

<div align="center">

[🌐 Project Page](https://coder-gx.github.io/RAPO) | [📄 Paper](https://arxiv.org/abs/2605.09614) | [💻 GitHub](https://github.com/coder-gx/RAPO) | [🔍 OpenReview](https://openreview.net/forum?id=ntMmMXGVwZ)

</div>

## 🙏 Acknowledgements

Our codebase is built upon the excellent [veRL](https://github.com/volcengine/verl) framework, and the evaluation pipeline is adapted from [EasyR1](https://github.com/hiyouga/EasyR1). We thank the authors for their valuable contributions.

## 📄 License

This project is released under the MIT License — see [LICENSE](LICENSE). The bundled veRL-derived sources under `verl/` and `recipe/` remain licensed under Apache 2.0 by Bytedance Ltd. (see [Notice.txt](Notice.txt) and the per-file license headers).
