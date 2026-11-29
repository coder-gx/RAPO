# Evaluation utilities for RAPO.

This folder contains a self-contained evaluation pipeline (adapted from
[EasyR1](https://github.com/hiyouga/EasyR1)) for the benchmarks used in the
paper:

- `vllm_infer.py` — batched vLLM generation with the same prompt template as
  training.
- `utils/` — dataset loading / prompt templating helpers.
- [`utils/datasets/dataset_info.json`](utils/datasets/dataset_info.json) — benchmark registry. Set each benchmark's `file_name` to the absolute path of its local JSON file, or to a path relative to `--dataset_dir`.

## Supported benchmarks

| Key in `dataset_info.json` | Benchmark | Subset |
| --- | --- | --- |
| `mathvision_mini` | MathVision | test-mini |
| `mathverse_vd` | MathVerse | visual-dominant |
| `emma_mini` | EMMA-mini | full |
| `logicvista` | LogicVista | full |
| `mmmu_pro_vision` | MMMU-Pro | vision |
| `realworldqa` | RealWorldQA | full |

The main results report **mean accuracy @ 8** with sampling temperature
**1.0**, `top_p = 1.0`, `top_k = -1`, and at most 8192 new tokens.
For Appendix H.2, the Base row is reused from the main experiments (temperature 1.0), while all four DAPO-based rows use temperature 0.6.

## Usage

Run from the repository root after updating the benchmark registry.

```bash
python evaluation/vllm_infer.py \
    --model_name_or_path <checkpoint_dir> \
    --template qwen3_vl \
    --dataset mathvision_mini \
    --dataset_dir evaluation/utils/datasets \
    --save_name results/mathvision_mini.jsonl \
    --cutoff_len 8192 \
    --max_new_tokens 8192 \
    --temperature 1.0 \
    --top_p 1.0 \
    --top_k -1 \
    --rollout_n 8 \
    --batch_size 512
```

For Qwen2-VL / Qwen2.5-VL checkpoints use `--template qwen2_vl`, and for
Gemma3 use `--template gemma3`.
