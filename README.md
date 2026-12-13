# Diffusion Speech Recognition

Offline (non-streaming) speech translation using Discrete Diffusion Models.

## Project Goal

Train an **offline (non-streaming)** speech translation model for two directions:

- **English audio → Vietnamese text** (`en -> vi`)
- **Vietnamese audio → English text** (`vi -> en`)

### Out of Scope

- Streaming speech translation / live real-time inference
- Legacy DiffusPeak technical report targets and competition decks
- Other language pairs (such as Chinese `zh`/`cn` or Korean `ko`)
- Edge / Qualcomm Snapdragon NPU deployment targets

> [!NOTE]
> The current Python source code, datasets, and config files still contain legacy defaults (for example, VietSpeech multi-task `<vi_en>`, `<vi_zh>`, `<vi_ko>` loaders, Hugging Face dataset-streaming configs, and `scripts/qualcomm-job/`). This documentation reflects the simplified project goal; migrating or removing legacy code/configs is tracked separately.

---

## Repository Layout

- `src/` — Model (`src/model/`), data loaders (`src/data/`), trainer (`src/trainer/`), generator (`src/dd_generator.py`), and training entry point (`src/train.py`).
- `configs/` — JSON experiment configurations (e.g., `configs/vi_en_deep_fusion.json`, `configs/vi_multitask_config.json`, `configs/vi_multitask_precomputed_config.json`).
- `scripts/training/` — Shell wrappers for running `src/train.py` with config files.
- `scripts/data-preprocess/` — Scripts for downloading, precomputing, and preparing datasets ([README](scripts/data-preprocess/README.md)).
- `scripts/model-manager/` — Scripts for pushing/loading models and checkpoints on Hugging Face Hub and running validation evaluation ([README](scripts/model-manager/README.md)).
- `scripts/qualcomm-job/` — Legacy Qualcomm AI Hub compilation/benchmarking scripts, out of scope for the current goal ([README](scripts/qualcomm-job/README.md)).
- `test/` — Unit and smoke tests.
- `.agents/` — Repository engineering rules and skills (see [`AGENTS.md`](AGENTS.md)).

---

## Environment Setup

We use [uv](https://github.com/astral-sh/uv) to manage the Python virtual environment and dependencies (`.python-version` is `3.12`).

```bash
# Install dependencies from pyproject.toml / uv.lock
uv sync

# Run repository entry points inside the managed environment
uv run python main.py
```

If you need to use standard Python `venv` instead of `uv`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> [!IMPORTANT]
> `pyproject.toml` configures PyTorch wheels from the CUDA 12.8 index (`pytorch-cu128`) for Linux/Windows GPU environments. Set `HF_TOKEN` (and `WANDB_TOKEN` if using Weights & Biases) in `.env` when accessing private Hugging Face datasets or logging runs.

---

## Training & Evaluation

> [!NOTE]
> The existing commands below run the current training/evaluation entry points as implemented in the repository. Support for `en -> vi` data loading and task tokens has not yet been added to `src/data/`.

### Launch Training With a Config File

```bash
# Generic launcher (defaults to configs/speech_recognition_config.json)
bash scripts/training/speech_recognition_train.sh configs/vi_en_deep_fusion.json

# Or invoke src/train.py directly with uv
uv run python src/train.py configs/vi_multitask_precomputed_config.json
```

For the local precomputed dataset pipeline (downloads shards via `scripts/data-preprocess/download_precomputed_data.py` if `precomputed_data/` is missing):

```bash
# Full local precomputed run
CUDA_VISIBLE_DEVICES=0 bash scripts/training/run_pipeline_end2end.sh

# Dry-run test (downloads 1 shard, runs 10 steps)
bash scripts/training/run_pipeline_end2end.sh --test
```

### Evaluate a Checkpoint

```bash
# Quick evaluation on 100 samples for English translation
uv run python scripts/model-manager/eval_val.py --limit 100 --batch-size 16 --tasks english
```

See [`scripts/model-manager/README.md`](scripts/model-manager/README.md) for all evaluation, model loading, and Hub push/pull scripts.

---

## Current Architecture & Data Notes

- **Backbone**: Discrete Diffusion Language Model (`FacebookAI/xlm-roberta-base` tokenizer/backbone by default in existing configs; see `src/model/dd_model.py` and `src/model/modeling_dlm.py`).
- **Audio Encoder (existing configs)**: `UsefulSensors/moonshine-streaming-medium` (used as an offline audio encoder in current configs despite the upstream model name).
- **Existing Dataset (vi → en)**: [NhutP/VietSpeech](https://huggingface.co/datasets/NhutP/VietSpeech) paired with [aiai-laboratory/vietspeech-train-translated](https://huggingface.co/datasets/aiai-laboratory/vietspeech-train-translated) and validation set [aiai-laboratory/vietspeech-validation-translated](https://huggingface.co/datasets/aiai-laboratory/vietspeech-validation-translated).
- **Existing Task Token**: `<vi_en>` is implemented for Vietnamese audio → English text; `<en_vi>` is planned for the English audio → Vietnamese text direction.

---

## Git Guidelines

When pushing changes to Git, keep these environment files in sync and committed:

- `requirements.txt`
- `pyproject.toml`
- `uv.lock`
- `.python-version`

Never commit `.venv/`, `.log/`, datasets, checkpoints, or secrets.
