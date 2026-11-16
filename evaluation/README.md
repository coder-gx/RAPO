# Evaluation utilities for RAPO.

This folder contains a self-contained evaluation pipeline (adapted from
[EasyR1](https://github.com/hiyouga/EasyR1)) for the benchmarks used in the
paper:

- `vllm_infer.py` — batched vLLM generation with the same prompt template as
  training.
- `utils/` — dataset loading / prompt templating helpers.
- `datasets/dataset_info.json` — benchmark registry; edit the `file_name`
  fields to point to your local copies of the benchmark JSON files.

## Supported benchmarks

| Key in `dataset_info.json` | Benchmark | Subset |
| --- | --- | --- |
| `mathvision_mini` | MathVision | test-mini |
| `mathverse_vd` | MathVerse | visual-dominant |
| `emma_mini` | EMMA-mini | full |
| `logicvista` | LogicVista | full |
| `mmmu_pro_vision` | MMMU-Pro | vision |
| `realworldqa` | RealWorldQA | full |

All results in the paper are **mean accuracy @ 8** with sampling temperature
**1.0**, `top_p = 1.0`, `top_k = -1` and at most 8192 new tokens, following
prior work.

## Usage

```bash
python evaluation/vllm_infer.py \
    --model_name_or_path <checkpoint_dir> \
    --template qwen3_vl \
    --dataset mathvision_mini \
    --dataset_dir evaluation/datasets \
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
