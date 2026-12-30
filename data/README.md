# Data log

Nothing in this folder is committed except this file. Each dataset is downloaded into its own subfolder here. Before using one, confirm the licence on its source page and fill in the "checked" date.

| Dataset | Used in | Local folder | Source | Size | Licence | Checked |
|---|---|---|---|---|---|---|
| Psych-101 (Lefebvre 2017 subset) | Project 2 | `psych-101/` | https://huggingface.co/datasets/marcelbinz/Psych-101 | 859 MB as JSONL, ~132 MB as Parquet; the Lefebvre experiment 1 subset is 44 participants, 96 trials each | Apache-2.0, not gated | 2026-12-30 |
| Tuckute 2024 sentences | Project 3a | `brain/tuckute2024/` (code), `brain/tuckute2024-data/` (data) | https://github.com/gretatuckute/drive_suppress_brains, data at https://osf.io/ru38b | Code 24 MB; core `data` folder ~28 MB | Code MIT; data: **none stated** on OSF | 2026-12-30 |
| Xiao 2026 deductive reasoning | Project 3b | `brain/xiao2026/` | https://github.com/pkuxmq/Brain-guided_LLM | 47 MB; 10 participants, 72 problems each, three region sets | MIT | 2026-12-30 |
| Persistence trials | Project 4 | `persistence-trials/repo/` | https://github.com/graliuce/ai_assistance_experiments | 7 MB; three experiments with 352, 666 and 201 participants | **none stated** | 2026-12-30 |
| HAIID | Project 4 (optional) | not downloaded | https://github.com/kailas-v/human-ai-interactions | ~9 MB | MIT (as listed) | to confirm |

**No stated licence** means: use it locally for learning, do not copy any of it into this repository (no files, extracts or quoted text), and ask the authors before redistributing anything derived from it. Aggregate statistics and figures you compute yourself are fine.

## Logs we generate

`llm-logs/02-bandit/` holds one raw record per language-model call from project 2 (about 24 MB). The compact choice tables used by the analysis are committed in the project folder, so the logs are only needed to audit individual replies.

## Model weights and activations (project 3)

Only needed to recompute project 3's scores; its figures draw from small tables committed in the project folder.

| What | Local folder | Size |
|---|---|---|
| `openai-community/gpt2-xl` weights | `hf-cache/` | 6.4 GB |
| `Qwen/Qwen2-1.5B-Instruct` weights | `hf-cache/` | 3.1 GB |
| Activations extracted from both models | `brain/activations/` | 0.8 GB |

Deleting `hf-cache/` frees the space; the extraction script downloads the weights again if it is ever rerun.

## Getting the data

```sh
# Project 2: downloaded automatically by the project's loader on first run

# Project 3
git clone --depth 1 https://github.com/pkuxmq/Brain-guided_LLM data/brain/xiao2026
git clone --depth 1 https://github.com/gretatuckute/drive_suppress_brains data/brain/tuckute2024
# then download the `data` folder from https://osf.io/ru38b and unzip it to data/brain/tuckute2024-data/data/

# Project 4
git clone --depth 1 https://github.com/graliuce/ai_assistance_experiments data/persistence-trials/repo
```
