---
name: dev-flow
description: "Follow GitHub Flow when implementing changes or preparing code for review, including repository checks, pushing, and opening a pull request."
---

# Development Flow Skill (GitHub Flow)

Follow this end-to-end workflow for every code or documentation change.

## 1. Branch From `main`

Never commit or push directly to `main`.

1. Verify your current branch and working tree:
   ```bash
   git status
   git branch --show-current
   ```
2. Sync `main` and cut a new short-lived branch:
   ```bash
   git checkout main
   git pull --ff-only origin main
   git checkout -b <type>/<short-kebab-description>
   ```
   Recommended branch prefixes: `feat/`, `fix/`, `refactor/`, `docs/`, `test/`, `chore/`.

## 2. Implement and Document

1. Keep edits scoped to the task.
2. Follow `.agents/rules/docstring.md` for docstrings and comments.
3. Add or update tests under `test/` covering the new behavior and edge cases.
4. Log terminal verification runs into `.log/` per `.agents/rules/terminal-logging.md`.

## 3. Run Repository Checks

This repository uses `uv` (`.agents/rules/uv-env.md`) and currently has no `.pre-commit-config.yaml` or `.github/workflows/`. Run the checks configured in `pyproject.toml` before committing and pushing:

```bash
set -o pipefail
uv run ruff check . 2>&1 | tee ".log/$(date +%Y%m%d-%H%M%S)-ruff-check.log"
uv run ruff format --check . 2>&1 | tee ".log/$(date +%Y%m%d-%H%M%S)-ruff-format.log"
uv run deptry . 2>&1 | tee ".log/$(date +%Y%m%d-%H%M%S)-deptry.log"
```

Note that `deptry` is in the `dev` dependency group (`pyproject.toml`). Run relevant tests under `test/` as well (for example, `uv run python -m unittest discover -s test -p "test_hf_push_callback.py"` or the relevant test script). Fix any failures before committing; do not bypass checks.

## 4. Commit and Push

1. Commit staged changes using Conventional Commits (see `.agents/skills/commit-and-pr/SKILL.md`).
2. Rebase onto the latest `origin/main` if needed to keep history clean.
3. Push your branch to the remote:
   ```bash
   git push -u origin "$(git branch --show-current)"
   ```

## 5. Open a Pull Request Into `main`

1. Open a Pull Request from your branch targeting **`main`**.
2. Populate the PR description with the required sections (`Summary`, `Type of Change`, `Testing`, and `Checklist`) per `.agents/skills/commit-and-pr/SKILL.md`.
3. Address any review feedback before merging.
