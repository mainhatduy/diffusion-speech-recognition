# Agent Guidelines

Follow these project rules, skills, and workflow documents whenever working in `diffusion-speech-recognition`.

## Project Goal

Train an **offline (non-streaming)** speech translation model for:

- English audio → Vietnamese text (`en -> vi`)
- Vietnamese audio → English text (`vi -> en`)

Streaming speech translation, legacy DiffusPeak reports/decks, other language pairs (e.g., `zh`/`cn`, `ko`), and edge/Qualcomm NPU deployment are out of scope.

## Rules (`.agents/rules/`)

- [`.agents/rules/uv-env.md`](.agents/rules/uv-env.md): Use `uv` to manage the Python virtual environment and dependencies (`.python-version` is `3.12`).
- [`.agents/rules/docstring.md`](.agents/rules/docstring.md): Document new and modified functions, methods, classes, and modules (Google-style docstrings for Python).
- [`.agents/rules/terminal-logging.md`](.agents/rules/terminal-logging.md): Save output from agent-executed terminal commands into `.log/` and never commit `.log/`.

## Skills (`.agents/skills/`)

- [`.agents/skills/dev-flow/SKILL.md`](.agents/skills/dev-flow/SKILL.md): Follow GitHub Flow — branch from `main`, run repository checks (`ruff`, `deptry`, relevant tests), push, and open a Pull Request into `main`.
- [`.agents/skills/commit-and-pr/SKILL.md`](.agents/skills/commit-and-pr/SKILL.md): Write Conventional Commits and structure Pull Request descriptions clearly.
- [`.agents/skills/modal/SKILL.md`](.agents/skills/modal/SKILL.md): Run, deploy, and debug workloads on Modal (`modal` is not declared in `pyproject.toml`; use `uvx --from 'modal==1.6.4' modal` for CLI tasks).
- [`.agents/skills/check-modal-credits/SKILL.md`](.agents/skills/check-modal-credits/SKILL.md): Check Modal workspace billing, usage, and estimated remaining compute credits.
- [`.agents/skills/modal-jobs/SKILL.md`](.agents/skills/modal-jobs/SKILL.md): Create, configure logging for, and monitor training or evaluation jobs on Modal.

## Project Documentation

- [`README.md`](README.md): Project goal (offline `en -> vi` and `vi -> en` speech translation), repository layout, environment setup with `uv`, training/evaluation commands, and Git guidelines.
- [`scripts/data-preprocess/README.md`](scripts/data-preprocess/README.md): Data download, precomputation, and preparation scripts.
- [`scripts/model-manager/README.md`](scripts/model-manager/README.md): Model/checkpoint Hub management and validation evaluation scripts.
- [`scripts/qualcomm-job/README.md`](scripts/qualcomm-job/README.md): Legacy Qualcomm AI Hub compilation, patching, and NPU benchmarking scripts (out of scope for the current goal).

## Core Working Principles

1. Never commit or push directly to `main`; create a short-lived feature, fix, or chore branch first.
2. Use `uv run` for Python tools and tests, and run configured checks (`uv run ruff check .`, `uv run ruff format --check .`, `uv run deptry .`, and relevant tests under `test/`) before committing or pushing.
3. Log terminal verification runs into `.log/` and never commit `.log/`, `.venv/`, datasets, checkpoints, or secrets.
4. Keep changes focused, preserve existing repository conventions, and keep documentation in sync with code changes.
