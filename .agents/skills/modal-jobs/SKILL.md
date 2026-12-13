---
name: modal-jobs
description: >-
  Create, configure logging for, and monitor training or evaluation jobs
  on Modal. Use when writing a new Modal runner script, formatting Modal job
  logs, or checking progress of running/detached Modal jobs.
---

# Modal Jobs Runbook

Read [modal](../modal/SKILL.md) for base CLI setup and follow
[terminal-logging.md](../../rules/terminal-logging.md) for local log capture.

## 1. CLI & Sandbox Execution

- `diffusion-speech-recognition` does not declare `modal` in `pyproject.toml` by default; invoke it via:
  `uvx --from 'modal==1.6.4' modal ...`
- Modal commands need outbound network, `~/.modal.toml`, and writable
  `~/.local/share/uv/tools`. Follow the active environment’s access rules.

## 2. Job Creation Flow (`scripts/run_*_modal.py`)

Use existing project runners as references when available.

### Image & Runtime Environment
Build a pinned `modal.Image.debian_slim(python_version="3.12")` (matching `.python-version`) with explicit
package versions and deterministic, log-friendly env vars:
- `"PYTHONPATH"`: paths matching the mounted project source and scripts (e.g. `src` and `scripts`)
- `"HF_HUB_OFFLINE": "1"` (stage local HF snapshot into Volume; avoid hub downloads)
- `"PYTHONUNBUFFERED": "1"` (stream stdout immediately)
- `"TQDM_DISABLE": "1"` (prevent `\r` progress-bar noise in logs)
- Mount code with `.add_local_dir(ROOT / "src", ..., ignore=["**/__pycache__/**", "**/*.pyc"])`,
  `.add_local_dir(ROOT / "configs", ...)`, and `.add_local_dir(ROOT / "scripts", ...)`
  (or `.add_local_file(...)` for targeted runners).

### Immutable Input Staging & Volume Hygiene
1. Validate `run_id` (`[a-zA-Z0-9][a-zA-Z0-9-]{0,79}`).
2. Hash all input files (and source files for strict confirmation runs) with
   SHA-256 to form an `input_id`.
3. Upload inputs once to `/inputs/<input_id>/...` via `with volume.batch_upload(force=True):`.
4. Inside every remote function:
   - Call `volume.reload()` before reading shared artifacts.
   - Write JSON atomically (`*.tmp` then `.replace(...)`) and call `volume.commit()`
     after milestones/checkpoints.

### Coordinator Pattern for Multi-Job / Long Runs
- Running `modal run --detach` only keeps the **last** triggered remote
  function alive if the local client disconnects.
- For multi-job workflows, spawn **one** coordinator `@app.function` (long
  `timeout`, e.g. `57600`) that:
  1. Runs a fast smoke gate (`smoke_only` / `smoke`) before full jobs.
  2. Fans out worker `@app.function`s via `ThreadPoolExecutor` + `.spawn()` with
     bounded `max_containers` (e.g. `3`) and isolated retry-once logic.
  3. Checks `complete.json` + SHA-256 verification so interrupted runs resume
     idempotently without recomputing verified jobs.
  4. Persists a final summary JSON on the Volume and downloads it to `outputs/`.

## 3. Logging Conventions (Readable & Auditable)

### Inside Modal Containers
- Print lifecycle events with `flush=True`:
  - `run_id`, `attempt`, and spawned `FunctionCall` ID (`call.object_id`).
  - Training data stats and model parameter counts (total vs. trainable).
  - One-line step/epoch metrics (e.g. `[name] step=N loss=... bleu=... wer=...`).
  - Artifact write confirmations (`Wrote /artifacts/.../selection.json`).
- Always persist machine-readable progress on the Volume (`schedule.yaml`,
  `resolved_config.yaml`, `train_history.json`, `selection.json`, `complete.json`)
  so status remains inspectable even if stdout streaming disconnects.

### Local Client Capture
Run jobs without a TTY and tee output to `.log/` per `terminal-logging.md`:
```bash
set -o pipefail
uvx --from 'modal==1.6.4' modal run --detach scripts/<runner>.py --run-id <run-id> \
  2>&1 | tee ".log/$(date +%Y%m%d-%H%M%S)-<short-task>.log"
```
Note: If the local client disconnects or times out, the `.log/` file stops
updating while the Modal coordinator keeps running in the cloud.

## 4. Checking Running or Completed Jobs

Follow this non-blocking order (do **not** run bare `modal app logs` in an
agent turn unless specifically streaming, as it blocks indefinitely):

1. **Local log check (fastest)**:
   ```bash
   ls -lt .log/ | head -n 10
   tail -n 40 .log/<latest-modal-run>.log
   ```
   Extract the App URL/ID (`ap-...`), Coordinator ID (`fc-...`), worker `fc-...`
   IDs, and latest printed epoch.

2. **Modal App & task count**:
   ```bash
   uvx --from 'modal==1.6.4' modal app list
   ```
   Verify `State` (e.g. `ephemeral (detached)`) and active `Tasks` count.

3. **Modal Volume progress & ETA**:
   - Quick directory check (always pass `--json` because table mode truncates names):
     ```bash
     uvx --from 'modal==1.6.4' modal volume ls --json <volume-name> /<run-id>
     ```
   - Full recursive checkpoint & completion summary using [check_modal_run.py](./scripts/check_modal_run.py):
     ```bash
     uvx --from 'modal==1.6.4' python .agents/skills/modal-jobs/scripts/check_modal_run.py \
       --volume <volume-name> --run-id <run-id> [--call-id <fc-id>]
     ```
   Compare checkpoint timestamps (`step-*.pt`, `epoch-*.pt`) against
   `complete.json` / `selection.json` to verify active progress and estimate ETA.

### Known Pitfalls When Checking Jobs
- **`FunctionCall.get()` deserialization error**: Local `uvx --from 'modal==1.6.4'`
  has no `torch`. Calling `fc.get(timeout=0)` on calls whose payloads reference
  `torch` raises `DeserializationError: No module named 'torch'`. Inspect
  Volume JSON files (`complete.json`, `selection.json`, `train_history.json`) and
  `fc.get_call_graph()` instead.
- **`vol.listdir()` path format**: `vol.listdir(..., recursive=True)` returns
  `entry.path` without a leading `/` (e.g. `run-id/seed-42/...`), whereas
  `vol.read_file("/run-id/...")` requires a leading `/`.

## 5. GPU training observation and optimization

- Before a paid run, record the budget, GPU price and expected runtime. Include
  setup, storage and retries in the estimate; stop before the approved budget
  would be exceeded. Do not infer that account credits remain available.
- Run a short representative warm-up, then observe GPU utilization, allocated
  and peak VRAM, examples per second, data loading time, and loss. Record the
  GPU type, batch size, worker count and measurements with the run ID.
- Compare a small number of safe settings when measurements indicate a
  bottleneck. Increase batch size only within memory limits; tune data loading
  workers or select a more suitable GPU based on measured throughput per cost.
- If sustained measurements show an avoidable bottleneck, save and commit a
  checkpoint when possible, stop the job, record why, and restart with the
  improved configuration. Avoid stopping during initialization or validation
  merely because utilization is briefly low. Report the outcome and tradeoffs.
