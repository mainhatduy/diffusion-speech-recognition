"""Modal app for building the vi2en mmBERT dataset and training on 1x L40S or H100.

Usage:
    # Build missing dataset shards (2..151) on CPU workers + verify stats
    uv run modal run modal_app/train_app.py::build_all_data

    # Stage full dataset onto the Modal Volume (/vol/data/full) for fast local I/O
    uv run modal run modal_app/train_app.py::stage_data

    # Run fast GPU optimization sweep on H100 (or L40S)
    uv run modal run modal_app/train_app.py --action benchmark --gpu h100

    # Run 500-step smoke training with final eval
    uv run modal run modal_app/train_app.py --action train --gpu l40s --config configs/vi2en_mmbert_prefix.json --smoke

    # Run 10k pilot training on 1x H100
    uv run modal run --detach modal_app/train_app.py --action train --gpu h100 --config configs/vi2en_mmbert_pilot_10k.json

    # Run raw-audio evaluation on 1x H100
    uv run modal run modal_app/train_app.py --action eval --gpu h100 --repo-id /vol/checkpoints/vi2en_mmbert_pilot_10k/checkpoint-10000 --limit 100
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import modal

logger = logging.getLogger(__name__)

APP_NAME = "diffspeech-vi2en"
VOLUME_NAME = "diffspeech-vi2en"
HF_SECRET_NAME = "diffspeech-hf"
WANDB_SECRET_NAME = "diffspeech-wandb"
WANDB_PROJECT_NAME = "diffusion-speech-recognition"
DEFAULT_DATASET_REPO_ID = "aiai-laboratory/vietspeech-vi2en-mmbert"
DEFAULT_HUB_MODEL_ID = "aiai-laboratory/diffusion-vi2en-mmbert"
VOLUME_MOUNT_PATH = "/vol"
SMOKE_DATA_DIR = f"{VOLUME_MOUNT_PATH}/data/smoke"
FULL_DATA_DIR = f"{VOLUME_MOUNT_PATH}/data/full"
MULTIDOMAIN_DATA_DIR = f"{VOLUME_MOUNT_PATH}/data/multidomain_envit5"
FLEURS_CACHE_DIR = f"{VOLUME_MOUNT_PATH}/data/fleurs_vi2en"
FLEURS_EVAL_DIR = f"{VOLUME_MOUNT_PATH}/eval/fleurs_decoding"
PHASE1_EVAL_DIR = f"{VOLUME_MOUNT_PATH}/eval/v2_phase1"
REMOTE_APP_DIR = "/app"
L40S_HOURLY_USD = 1.99
H100_HOURLY_USD = 4.29
GPU_SPECS: dict[str, tuple[str, float]] = {
    "l40s": ("L40S", L40S_HOURLY_USD),
    "h100": ("H100", H100_HOURLY_USD),
}


def resolve_gpu_spec(gpu: str) -> tuple[str, float]:
    """Resolve user GPU selector (``l40s`` or ``h100``) to ``(modal_gpu, hourly_usd)``."""
    key = gpu.strip().lower()
    if key not in GPU_SPECS:
        raise ValueError(
            f"Unsupported gpu='{gpu}'. Expected one of {sorted(GPU_SPECS)}."
        )
    return GPU_SPECS[key]


def _detect_runtime_gpu_and_rate() -> tuple[str, float]:
    """Detect active CUDA device name and hourly Modal USD rate."""
    import torch

    if not torch.cuda.is_available():
        return "CPU", 0.0
    name = torch.cuda.get_device_name(0)
    upper = name.upper()
    if "H100" in upper:
        return name, H100_HOURLY_USD
    if "L40S" in upper:
        return name, L40S_HOURLY_USD
    return name, L40S_HOURLY_USD


PROJECT_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name(HF_SECRET_NAME)


def _resolve_training_secrets() -> list[modal.Secret]:
    """Attach optional W&B secret only when explicitly enabled or present on Modal."""
    secrets: list[modal.Secret] = [hf_secret]
    if "pytest" in sys.modules or os.getenv("DIFFSPEECH_DISABLE_WANDB", "0") == "1":
        return secrets
    if os.getenv("DIFFSPEECH_ENABLE_WANDB", "0") == "1":
        secrets.append(modal.Secret.from_name(WANDB_SECRET_NAME))
        return secrets
    try:
        wandb_secret = modal.Secret.from_name(WANDB_SECRET_NAME)
        wandb_secret.hydrate()
        secrets.append(wandb_secret)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Optional W&B secret '%s' unavailable: %s", WANDB_SECRET_NAME, exc)
    return secrets


def build_image(project_root: Path = PROJECT_ROOT) -> modal.Image:
    """Build the Modal container image from ``pyproject.toml`` and ``uv.lock``.

    Uses NVIDIA's CUDA 12.8.1 devel image (matching ``torch==2.11.0+cu128`` in
    ``uv.lock`` so ``CUDA_HOME`` and ``nvcc`` are available for DeepSpeed/Inductor),
    installs system dependencies needed for audio decoding and compilation,
    syncs locked Python dependencies via ``uv_sync``, optionally installs a
    prebuilt ``flash-attn`` wheel if ``FLASH_ATTN_WHEEL_URL`` is configured, and
    mounts ``src/``, ``configs/``, and ``scripts/``.
    """
    base_image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
        )
        .entrypoint([])
        .apt_install("git", "libsndfile1", "build-essential")
        .uv_sync(uv_project_dir=str(project_root), frozen=True)
    )

    flash_attn_url = os.getenv("FLASH_ATTN_WHEEL_URL", "").strip()
    if flash_attn_url:
        base_image = base_image.run_commands(
            f"uv pip install --python /.uv/.venv/bin/python '{flash_attn_url}'"
        )

    return (
        base_image.env(
            {
                "CUDA_HOME": "/usr/local/cuda",
                "PYTHONPATH": f"{REMOTE_APP_DIR}/src:{REMOTE_APP_DIR}/scripts:{REMOTE_APP_DIR}",
                "HF_HOME": f"{VOLUME_MOUNT_PATH}/hf_cache",
                "HF_DATASETS_CACHE": f"{VOLUME_MOUNT_PATH}/dataset_cache",
                "HF_XET_CACHE": "/tmp/hf_xet",
                "PYTHONUNBUFFERED": "1",
                "TQDM_DISABLE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        .add_local_dir(
            str(project_root / "src"),
            remote_path=f"{REMOTE_APP_DIR}/src",
            ignore=["**/__pycache__/**", "**/*.pyc", "**/.DS_Store"],
        )
        .add_local_dir(
            str(project_root / "configs"),
            remote_path=f"{REMOTE_APP_DIR}/configs",
            ignore=["**/.DS_Store"],
        )
        .add_local_dir(
            str(project_root / "scripts"),
            remote_path=f"{REMOTE_APP_DIR}/scripts",
            ignore=["**/__pycache__/**", "**/*.pyc", "**/.DS_Store"],
        )
    )


image = build_image()


def compute_shard_ranges(
    shard_start: int = 2,
    shard_end: int = 151,
    chunk_size: int = 10,
) -> list[tuple[int, int]]:
    """Partition ``[shard_start, shard_end)`` into contiguous ``(start, end)`` slices.

    Args:
        shard_start: Inclusive starting shard index.
        shard_end: Exclusive ending shard index.
        chunk_size: Maximum number of shards per worker slice.

    Returns:
        List of ``(start, end)`` tuples covering ``[shard_start, shard_end)``.

    Raises:
        ValueError: If ``shard_start < 0``, ``shard_end < shard_start``, or
            ``chunk_size <= 0``.
    """
    if shard_start < 0:
        raise ValueError(f"shard_start must be >= 0, got {shard_start}")
    if shard_end < shard_start:
        raise ValueError(
            f"shard_end ({shard_end}) must be >= shard_start ({shard_start})"
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    return [
        (start, min(start + chunk_size, shard_end))
        for start in range(shard_start, shard_end, chunk_size)
    ]


def _load_script_module(rel_path: str, module_name: str):
    """Dynamically load a module from ``/app/<rel_path>`` or local project root."""
    candidate = Path(REMOTE_APP_DIR) / rel_path
    if not candidate.exists():
        candidate = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, str(candidate))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module '{module_name}' from {candidate}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ensure_remote_sys_path() -> None:
    """Ensure ``/app/src`` and ``/app`` are importable inside remote containers."""
    for path in (f"{REMOTE_APP_DIR}/src", REMOTE_APP_DIR):
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def _resolve_config_path(config: str) -> str:
    """Resolve config path relative to ``/app`` or current working directory."""
    if os.path.isabs(config) and os.path.exists(config):
        return config
    remote_candidate = Path(REMOTE_APP_DIR) / config
    if remote_candidate.exists():
        return str(remote_candidate)
    local_candidate = PROJECT_ROOT / config
    if local_candidate.exists():
        return str(local_candidate)
    raise FileNotFoundError(f"Config file not found: {config}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON payload to ``path`` via temporary file rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON record as a line to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _configure_cuda_math(enable_tf32: bool = True) -> None:
    """Configure TF32 matmul/cuDNN precision on CUDA GPUs."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = enable_tf32
        torch.backends.cudnn.allow_tf32 = enable_tf32
        torch.set_float32_matmul_precision("high" if enable_tf32 else "highest")


def _resolve_wandb_setting(requested_report_to: Any, run_name: str) -> str:
    """Enable W&B only when ``WANDB_API_KEY``/``WANDB_TOKEN`` is present."""
    if os.getenv("WANDB_TOKEN") and not os.getenv("WANDB_API_KEY"):
        os.environ["WANDB_API_KEY"] = os.environ["WANDB_TOKEN"]
    has_wandb_key = bool(os.getenv("WANDB_API_KEY"))
    wants_wandb = (
        "wandb" in requested_report_to
        if isinstance(requested_report_to, (list, tuple))
        else str(requested_report_to).lower() == "wandb"
    )
    if wants_wandb and has_wandb_key:
        os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT_NAME)
        os.environ.setdefault("WANDB_RUN_NAME", run_name)
        return "wandb"
    return "none"


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=3600,
    max_containers=5,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def build_data(
    shard_start: int,
    shard_end: int,
    shards_per_commit: int = 5,
    resume: bool = True,
) -> dict[str, Any]:
    """Build a shard slice ``[shard_start, shard_end)`` on a CPU-only container.

    Args:
        shard_start: Inclusive source shard index.
        shard_end: Exclusive source shard index.
        shards_per_commit: Number of shards bundled per HF Hub commit.
        resume: Skip shards already present in the destination HF dataset repo.

    Returns:
        Build summary dictionary for this shard slice.
    """
    _ensure_remote_sys_path()
    dataset_builder = _load_script_module(
        "scripts/data-preprocess/build_vi2en_mmbert_dataset.py",
        "build_vi2en_mmbert_dataset",
    )
    summary = dataset_builder.build_dataset(
        shard_start=shard_start,
        shard_end=shard_end,
        shards_per_commit=shards_per_commit,
        resume=resume,
        update_metadata=False,
        cache_dir="/tmp/dataset_cache",
    )
    out_path = Path(
        f"{VOLUME_MOUNT_PATH}/logs/data_build/slice_{shard_start:03d}_{shard_end:03d}.json"
    )
    _write_json_atomic(out_path, summary)
    volume.commit()
    return summary


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def verify_data(upload_metadata: bool = True) -> dict[str, Any]:
    """Verify shard counts and full-corpus statistics on Hugging Face Hub.

    Args:
        upload_metadata: Whether to upload aggregated ``metadata.json`` to HF Hub.

    Returns:
        Full-corpus verification summary dictionary.
    """
    _ensure_remote_sys_path()
    volume.reload()
    dataset_builder = _load_script_module(
        "scripts/data-preprocess/build_vi2en_mmbert_dataset.py",
        "build_vi2en_mmbert_dataset",
    )
    summary = dataset_builder.verify_dataset_stats(upload_metadata=upload_metadata)
    report_path = Path(f"{VOLUME_MOUNT_PATH}/logs/dataset_verification.json")
    _write_json_atomic(report_path, summary)
    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=7200,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def build_all_data(
    shard_start: int = 2,
    shard_end: int = 151,
    chunk_size: int = 10,
    shards_per_commit: int = 5,
    resume: bool = True,
) -> dict[str, Any]:
    """Fan out CPU dataset-build workers via ``.map()`` and verify the full corpus.

    Args:
        shard_start: Inclusive starting shard index.
        shard_end: Exclusive ending shard index.
        chunk_size: Number of shards assigned to each Modal worker.
        shards_per_commit: Shards bundled per HF commit (keeps rate well below 128/hr).
        resume: Skip shards already uploaded to HF Hub.

    Returns:
        Full-corpus verification report after all slices complete.
    """
    ranges = compute_shard_ranges(shard_start, shard_end, chunk_size)
    starts = [s for s, _ in ranges]
    ends = [e for _, e in ranges]
    print(
        f"[build_all_data] Dispatching {len(ranges)} worker(s) over "
        f"[{shard_start}, {shard_end}) with chunk_size={chunk_size}, "
        f"shards_per_commit={shards_per_commit}, resume={resume}",
        flush=True,
    )
    slice_results = list(
        build_data.map(
            starts,
            ends,
            kwargs={"shards_per_commit": shards_per_commit, "resume": resume},
        )
    )
    total_processed = sum(r.get("shards_processed_this_run", 0) for r in slice_results)
    print(
        f"[build_all_data] Completed {len(slice_results)} slice(s); "
        f"shards processed this run: {total_processed}",
        flush=True,
    )
    verification = verify_data.remote(upload_metadata=True)
    return {
        "slices": len(slice_results),
        "shards_processed_this_run": total_processed,
        "verification": verification,
    }


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=3600,
    max_containers=5,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def clean_train_slice(
    shard_start: int,
    shard_end: int,
    apply_cleaning: bool = True,
    mismatched_vs_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Audit and optionally clean colliding/overlapping rows in ``data/train/``."""
    _ensure_remote_sys_path()
    dataset_builder = _load_script_module(
        "scripts/data-preprocess/build_vi2en_mmbert_dataset.py",
        "build_vi2en_mmbert_dataset",
    )
    return dataset_builder.audit_and_clean_train_shards(
        shard_start=shard_start,
        shard_end=shard_end,
        apply_cleaning=apply_cleaning,
        cache_dir="/tmp/dataset_cache",
        mismatched_vs_ids=mismatched_vs_ids,
    )


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def audit_vs_order() -> dict[str, Any]:
    """Check ``NhutP/VietSpeech`` row alignment with ``train-translated`` once."""
    _ensure_remote_sys_path()
    dataset_builder = _load_script_module(
        "scripts/data-preprocess/build_vi2en_mmbert_dataset.py",
        "build_vi2en_mmbert_dataset",
    )
    res = dataset_builder.compute_vs_mismatched_ids(cache_dir="/tmp/dataset_cache")
    print(
        f"[audit_vs_order] row_order_confirmed={res['row_order_confirmed']} "
        f"mismatched_rows={res['mismatch_row_count']} "
        f"mismatched_ids={len(res['mismatched_ids'])}",
        flush=True,
    )
    return res


@app.function(
    image=image,
    gpu="L40S",
    timeout=1800,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def build_validation_split() -> dict[str, Any]:
    """Migrate legacy ``data/validation/shard_*.parquet`` to ``data/dev/`` and encode full validation."""
    _ensure_remote_sys_path()
    volume.reload()
    dataset_builder = _load_script_module(
        "scripts/data-preprocess/build_vi2en_mmbert_dataset.py",
        "build_vi2en_mmbert_dataset",
    )
    migrated = dataset_builder.migrate_validation_to_dev()
    print(f"[build_validation_split] Migrated to data/dev/: {migrated}", flush=True)
    val_summary = dataset_builder.build_validation_from_translated(
        cache_dir=f"{VOLUME_MOUNT_PATH}/hf_cache"
    )
    print(
        f"[build_validation_split] Built full validation split: {json.dumps(val_summary, indent=2)}",
        flush=True,
    )
    return {"migrated": migrated, "validation": val_summary}


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=7200,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def fix_dataset_splits(
    apply_cleaning: bool = True,
    chunk_size: int = 15,
    rebuild_validation: bool = False,
) -> dict[str, Any]:
    """Build dev/validation splits, audit/clean train shards, and verify final dataset."""
    val_res: dict[str, Any] = {"skipped": True}
    if rebuild_validation:
        val_res = build_validation_split.remote()

    vs_audit = audit_vs_order.remote()
    mismatched_ids = vs_audit["mismatched_ids"]

    ranges = compute_shard_ranges(0, 151, chunk_size)
    starts = [s for s, _ in ranges]
    ends = [e for _, e in ranges]
    slice_stats = list(
        clean_train_slice.map(
            starts,
            ends,
            kwargs={
                "apply_cleaning": apply_cleaning,
                "mismatched_vs_ids": mismatched_ids,
            },
        )
    )

    agg = {
        "vs_row_order_audit": {
            "row_order_confirmed": vs_audit["row_order_confirmed"],
            "mismatch_row_count": vs_audit["mismatch_row_count"],
            "mismatched_id_count": len(mismatched_ids),
            "spot_checks": vs_audit.get("spot_checks", []),
        },
        "train_rows_before": sum(s["train_rows_before"] for s in slice_stats),
        "train_rows_kept": sum(s["train_rows_kept"] for s in slice_stats),
        "train_rows_colliding_id_kept": sum(
            s["train_rows_colliding_id_kept"] for s in slice_stats
        ),
        "train_rows_removed_collision": sum(
            s["train_rows_removed_collision"] for s in slice_stats
        ),
        "train_rows_removed_val_overlap": sum(
            s["train_rows_removed_val_overlap"] for s in slice_stats
        ),
        "shards_rewritten": sum(s["shards_rewritten"] for s in slice_stats),
        "sample_colliding_checked": slice_stats[0].get("sample_colliding_checked", [])
        if slice_stats
        else [],
    }
    verification = verify_data.remote(upload_metadata=True)
    report = {
        "validation_migration_and_build": val_res,
        "train_audit_and_cleaning": agg,
        "verification": verification,
    }
    _write_json_atomic(Path(f"{VOLUME_MOUNT_PATH}/logs/dataset_cleanup.json"), report)
    volume.commit()
    print(json.dumps(report, indent=2), flush=True)
    return report


def partition_files(files: list[str], chunk_size: int = 20) -> list[list[str]]:
    """Partition ``files`` into contiguous chunks of at most ``chunk_size`` items.

    Args:
        files: Ordered list of file paths.
        chunk_size: Maximum number of files per slice.

    Returns:
        List of non-empty file path slices.

    Raises:
        ValueError: If ``chunk_size <= 0``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    return [files[i : i + chunk_size] for i in range(0, len(files), chunk_size)]


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    max_containers=10,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def stage_shard_slice(
    repo_id: str,
    dest_dir_str: str,
    files: list[str],
    force: bool = False,
) -> dict[str, Any]:
    """Download a disjoint slice of dataset files and commit them to the Volume.

    Downloads into container-local ``/tmp`` first to avoid ``.cache`` lock contention
    across parallel workers, then atomically copies each file into ``dest_dir_str``.
    """
    from huggingface_hub import snapshot_download

    volume.reload()
    dest_dir = Path(dest_dir_str)
    resolved_token = os.getenv("HF_TOKEN")

    missing_files: list[str] = []
    skipped = 0
    for rel_path in files:
        target = dest_dir / rel_path
        if not force and target.is_file() and target.stat().st_size > 0:
            skipped += 1
        else:
            missing_files.append(rel_path)

    if not missing_files:
        return {"slice_files": len(files), "skipped": skipped, "downloaded": 0}

    tmp_dir = Path(f"/tmp/stage_slice_{os.getpid()}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(tmp_dir),
            allow_patterns=missing_files,
            token=resolved_token,
            max_workers=4,
        )
        for rel_path in missing_files:
            src = tmp_dir / rel_path
            if not src.is_file():
                raise FileNotFoundError(f"Downloaded file missing from temp dir: {src}")
            dst = dest_dir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_suffix(f"{dst.suffix}.tmp")
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    volume.commit()
    print(
        f"[stage_shard_slice] Committed {len(missing_files)} file(s) "
        f"(skipped {skipped}) into {dest_dir}",
        flush=True,
    )
    return {
        "slice_files": len(files),
        "skipped": skipped,
        "downloaded": len(missing_files),
    }


def _stage_full_dataset_parallel(
    *,
    repo_id: str,
    dest_dir: Path,
    chunk_size: int = 20,
    force: bool = False,
) -> dict[str, Any]:
    """Fan out parallel shard downloads across CPU workers with per-slice commits."""
    from huggingface_hub import list_repo_files

    resolved_token = os.getenv("HF_TOKEN")
    dest_dir.mkdir(parents=True, exist_ok=True)
    repo_files = sorted(
        f
        for f in list_repo_files(
            repo_id=repo_id, repo_type="dataset", token=resolved_token
        )
        if f == "metadata.json"
        or (
            f.endswith(".parquet")
            and f.startswith(("data/train/", "data/dev/", "data/validation/"))
        )
    )
    if not repo_files:
        raise RuntimeError(f"No dataset files found in repo '{repo_id}'.")

    to_download: list[str] = []
    for rel_path in repo_files:
        target = dest_dir / rel_path
        if force or not (target.is_file() and target.stat().st_size > 0):
            to_download.append(rel_path)

    if to_download:
        slices = partition_files(to_download, chunk_size=chunk_size)
        print(
            f"[stage_data] Fanning out {len(to_download)} missing file(s) across "
            f"{len(slices)} worker slice(s) (chunk_size={chunk_size})...",
            flush=True,
        )
        slice_results = list(
            stage_shard_slice.map(
                [repo_id] * len(slices),
                [str(dest_dir)] * len(slices),
                slices,
                kwargs={"force": force},
            )
        )
        downloaded = sum(r.get("downloaded", 0) for r in slice_results)
        volume.reload()
    else:
        downloaded = 0

    train_dir = dest_dir / "data" / "train"
    val_dir = dest_dir / "data" / "validation"
    dev_dir = dest_dir / "data" / "dev"
    staged_train = sorted(train_dir.glob("*.parquet")) if train_dir.exists() else []
    staged_val = sorted(val_dir.glob("*.parquet")) if val_dir.exists() else []
    staged_dev = sorted(dev_dir.glob("*.parquet")) if dev_dir.exists() else []
    if (
        not (dest_dir / "metadata.json").is_file()
        or len(staged_train) < 151
        or len(staged_val) < 2
        or len(staged_dev) < 151
    ):
        raise RuntimeError(
            f"Incomplete parallel staging in {dest_dir}: "
            f"train={len(staged_train)}, val={len(staged_val)}, dev={len(staged_dev)}"
        )
    return {
        "repo_id": repo_id,
        "dest_dir": str(dest_dir),
        "train_shards": len(staged_train),
        "val_shards": len(staged_val),
        "dev_shards": len(staged_dev),
        "downloaded_this_run": downloaded,
        "cached": downloaded == 0,
    }


def _stage_dataset_dir(
    *,
    repo_id: str,
    dest_dir: Path,
    train_shard_limit: int | None = None,
    include_dev: bool = False,
    hf_token: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download dataset Parquet shards and ``metadata.json`` onto the Modal Volume."""
    from huggingface_hub import list_repo_files, snapshot_download

    resolved_token = hf_token or os.getenv("HF_TOKEN")
    dest_dir.mkdir(parents=True, exist_ok=True)
    meta_path = dest_dir / "metadata.json"
    train_dir = dest_dir / "data" / "train"
    val_dir = dest_dir / "data" / "validation"
    dev_dir = dest_dir / "data" / "dev"

    existing_train = sorted(train_dir.glob("*.parquet")) if train_dir.exists() else []
    existing_val = sorted(val_dir.glob("*.parquet")) if val_dir.exists() else []
    existing_dev = sorted(dev_dir.glob("*.parquet")) if dev_dir.exists() else []

    expected_train = train_shard_limit if train_shard_limit is not None else 151
    already_staged = (
        not force
        and meta_path.is_file()
        and len(existing_train) >= expected_train
        and len(existing_val) >= 2
        and (not include_dev or len(existing_dev) >= 151)
    )
    if already_staged:
        return {
            "repo_id": repo_id,
            "dest_dir": str(dest_dir),
            "train_shards": len(existing_train),
            "val_shards": len(existing_val),
            "dev_shards": len(existing_dev),
            "cached": True,
        }

    patterns = ["metadata.json", "data/validation/*.parquet"]
    if train_shard_limit is not None:
        repo_train = sorted(
            f
            for f in list_repo_files(
                repo_id=repo_id, repo_type="dataset", token=resolved_token
            )
            if f.startswith("data/train/") and f.endswith(".parquet")
        )
        patterns.extend(repo_train[:train_shard_limit])
    else:
        patterns.append("data/train/*.parquet")
    if include_dev:
        patterns.append("data/dev/*.parquet")

    print(
        f"[stage_data] Staging {repo_id} -> {dest_dir} "
        f"(train_shard_limit={train_shard_limit}, include_dev={include_dev})...",
        flush=True,
    )
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest_dir),
        allow_patterns=patterns,
        token=resolved_token,
        max_workers=8,
    )
    # Remove snapshot_download internal metadata cache inside dest_dir if present.
    shutil.rmtree(dest_dir / ".cache", ignore_errors=True)

    staged_train = sorted(train_dir.glob("*.parquet")) if train_dir.exists() else []
    staged_val = sorted(val_dir.glob("*.parquet")) if val_dir.exists() else []
    staged_dev = sorted(dev_dir.glob("*.parquet")) if dev_dir.exists() else []
    if len(staged_train) < expected_train or not staged_val:
        raise RuntimeError(
            f"Incomplete staging in {dest_dir}: train_shards={len(staged_train)} "
            f"(expected >= {expected_train}), val_shards={len(staged_val)}"
        )
    volume.commit()
    return {
        "repo_id": repo_id,
        "dest_dir": str(dest_dir),
        "train_shards": len(staged_train),
        "val_shards": len(staged_val),
        "dev_shards": len(staged_dev),
        "cached": False,
    }


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def stage_data(
    repo_id: str = DEFAULT_DATASET_REPO_ID,
    subset: str = "full",
    smoke_train_shards: int = 4,
    chunk_size: int = 20,
    force: bool = False,
) -> dict[str, Any]:
    """Stage dataset Parquet shards onto the Modal Volume for zero-stall training.

    Args:
        repo_id: Source Hugging Face dataset repository ID.
        subset: Which subset(s) to stage: ``"smoke"``, ``"full"``, or ``"all"``.
        smoke_train_shards: Number of train shards to stage into ``/vol/data/smoke``.
        chunk_size: Number of files downloaded per parallel worker for ``full``.
        force: Re-download even if shards are already present on the Volume.
    """
    volume.reload()
    results: dict[str, Any] = {}
    if subset in {"smoke", "all"}:
        results["smoke"] = _stage_dataset_dir(
            repo_id=repo_id,
            dest_dir=Path(SMOKE_DATA_DIR),
            train_shard_limit=smoke_train_shards,
            include_dev=False,
            force=force,
        )
    if subset in {"full", "all"}:
        results["full"] = _stage_full_dataset_parallel(
            repo_id=repo_id,
            dest_dir=Path(FULL_DATA_DIR),
            chunk_size=chunk_size,
            force=force,
        )
    if not results:
        raise ValueError(
            f"Unsupported subset '{subset}'; expected smoke, full, or all."
        )
    print(f"[stage_data] Complete: {json.dumps(results, indent=2)}", flush=True)
    return results


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=600,
    max_containers=10,
    volumes={VOLUME_MOUNT_PATH: volume},
)
def _audit_shard_slice(shard_paths: list[str]) -> dict[str, Any]:
    """Audit a slice of Parquet shards for NaN/Inf/extreme/empty embeddings."""
    import numpy as np
    import pyarrow.parquet as pq

    volume.reload()
    bad_rows: list[dict[str, Any]] = []
    max_abs_overall = 0.0
    min_audio_len = 10**9
    max_audio_len = 0
    total_rows = 0

    for p_str in shard_paths:
        path = Path(p_str)
        table = pq.read_table(
            path, columns=["id", "embedding_bytes", "shape", "en_input_ids"]
        )
        embs = table["embedding_bytes"].to_pylist()
        shapes = table["shape"].to_pylist()
        en_ids_col = table["en_input_ids"].to_pylist()
        ids_col = table["id"].to_pylist()
        total_rows += len(embs)

        # Fast whole-shard scan in C before inspecting individual rows.
        joined = b"".join(embs)
        flat = np.frombuffer(joined, dtype=np.float16)
        shard_has_nan = bool(np.isnan(flat).any()) if flat.size else False
        shard_has_inf = bool(np.isinf(flat).any()) if flat.size else False
        shard_max_abs = float(np.max(np.abs(flat))) if flat.size else 0.0
        max_abs_overall = max(max_abs_overall, shard_max_abs)

        for shp in shapes:
            t_len = int(shp[0]) if shp else 0
            min_audio_len = min(min_audio_len, t_len)
            max_audio_len = max(max_audio_len, t_len)

        if shard_has_nan or shard_has_inf or shard_max_abs > 500.0:
            for idx, (eb, shp, en_ids, row_id) in enumerate(
                zip(embs, shapes, en_ids_col, ids_col)
            ):
                arr = np.frombuffer(eb, dtype=np.float16)
                if arr.size == 0 or not en_ids:
                    bad_rows.append(
                        {"shard": path.name, "idx": idx, "id": row_id, "issue": "empty"}
                    )
                    continue
                h_nan = bool(np.isnan(arr).any())
                h_inf = bool(np.isinf(arr).any())
                m_abs = float(np.max(np.abs(arr)))
                if h_nan or h_inf or m_abs > 500.0:
                    bad_rows.append(
                        {
                            "shard": path.name,
                            "idx": idx,
                            "id": row_id,
                            "has_nan": h_nan,
                            "has_inf": h_inf,
                            "max_abs": m_abs,
                            "audio_len": int(shp[0]) if shp else 0,
                        }
                    )
    return {
        "shards": len(shard_paths),
        "total_rows": total_rows,
        "min_audio_len": min_audio_len,
        "max_audio_len": max_audio_len,
        "max_abs_overall": max_abs_overall,
        "bad_rows": bad_rows,
    }


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={VOLUME_MOUNT_PATH: volume},
)
def audit_staged_data(data_dir: str = FULL_DATA_DIR) -> dict[str, Any]:
    """Scan staged Parquet shards on Modal Volume in parallel for NaN/Inf/extreme/empty rows."""
    volume.reload()
    root = Path(data_dir)
    shard_paths = [
        str(p)
        for p in (
            sorted((root / "data" / "train").glob("*.parquet"))
            + sorted((root / "data" / "validation").glob("*.parquet"))
        )
    ]
    slices = partition_files(shard_paths, chunk_size=16)
    results = list(_audit_shard_slice.map(slices))
    bad_rows = [r for res in results for r in res["bad_rows"]]
    report = {
        "data_dir": data_dir,
        "shards_scanned": sum(r["shards"] for r in results),
        "total_rows": sum(r["total_rows"] for r in results),
        "min_audio_len": min((r["min_audio_len"] for r in results), default=0),
        "max_audio_len": max((r["max_audio_len"] for r in results), default=0),
        "max_abs_overall": max((r["max_abs_overall"] for r in results), default=0.0),
        "bad_row_count": len(bad_rows),
        "bad_rows_sample": bad_rows[:50],
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


def _sample_gpu_utilization(handle) -> float | None:
    """Query current GPU compute utilization percentage via NVML."""
    if handle is None:
        return None
    try:
        import pynvml

        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return float(util.gpu)
    except Exception:  # noqa: BLE001
        return None


def _run_benchmark_setting(
    *,
    name: str,
    model_args,
    data_args,
    batch_size: int,
    grad_accum: int = 1,
    audio_pad_multiple: int = 1,
    text_pad_multiple: int = 1,
    use_bf16: bool,
    use_tf32: bool,
    use_fused_adamw: bool,
    group_by_length: bool,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int | None,
    persistent_workers: bool,
    use_compile: bool,
    gradient_checkpointing: bool = False,
    normalize_diffusion_loss: bool = True,
    warmup_steps: int = 8,
    measure_steps: int = 16,
) -> dict[str, Any]:
    """Benchmark one training optimization setting on the active GPU and return metrics."""
    import copy

    import torch
    from torch.utils.data import DataLoader

    from data.dd_data import load_data
    from trainer.dd_trainer import (
        DiscreteDiffusionTrainer,
        DiscreteDiffusionTrainingArguments,
    )
    from utils import load_model_tokenizer

    try:
        import pynvml

        pynvml.nvmlInit()
        nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:  # noqa: BLE001
        nvml_handle = None

    _, hourly_usd = _detect_runtime_gpu_and_rate()
    _configure_cuda_math(enable_tf32=use_tf32)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    local_data_args = copy.deepcopy(data_args)
    local_data_args.streaming_length_grouping = group_by_length
    local_data_args.length_group_batch_size = batch_size
    local_data_args.length_group_pool_batches = 16
    local_data_args.audio_pad_multiple = int(audio_pad_multiple)
    local_data_args.text_pad_multiple = int(text_pad_multiple)
    local_data_args.max_dataset_samples = (
        (warmup_steps + measure_steps + 4) * batch_size * max(1, grad_accum)
    )

    local_model_args = copy.deepcopy(model_args)
    local_model_args.dataset_type = local_data_args.dataset_type
    local_model_args.audio_encoder_name = local_data_args.audio_encoder_name
    local_model_args.train_length = False

    model, tokenizer = load_model_tokenizer(local_model_args, do_train=True)
    device = torch.device("cuda")
    model = model.to(device)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()

    attn_backend = getattr(
        model.backbone_adapter.model.config, "_attn_implementation", "unknown"
    )

    if use_compile:
        torch._dynamo.reset()
        torch._dynamo.config.capture_scalar_outputs = True
        model.backbone_adapter.compile_backbone(dynamic=True)

    (train_set, _, _), collator = load_data(
        local_data_args,
        local_model_args,
        tokenizer,
        train=True,
        valid=False,
        test=False,
    )

    dl_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "collate_fn": collator,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        if prefetch_factor is not None:
            dl_kwargs["prefetch_factor"] = prefetch_factor
        dl_kwargs["persistent_workers"] = persistent_workers
    dataloader = DataLoader(train_set, **dl_kwargs)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=2e-4,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=use_fused_adamw,
    )

    train_args = DiscreteDiffusionTrainingArguments(
        output_dir="/tmp/bench_out",
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        normalize_diffusion_loss=normalize_diffusion_loss,
        bf16=use_bf16,
        report_to="none",
        max_steps=warmup_steps + measure_steps,
        logging_steps=1000,
    )
    trainer = DiscreteDiffusionTrainer(
        model=model,
        args=train_args,
        data_collator=collator,
    )
    # Attach generator pad_id lookup expected by compute_loss.
    from dd_generator import (
        DiscreteDiffusionGenerator,
        DiscreteDiffusionGeneratorArguments,
    )

    trainer.generator = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(), tokenizer=tokenizer
    )

    # Guard to assert Moonshine encoder forward is never invoked during training.
    if hasattr(model, "audio_encoder") and model.audio_encoder is not None:

        def _fail_moonshine(*_a, **_kw):
            raise RuntimeError("Moonshine audio_encoder forward was called!")

        hook = model.audio_encoder.register_forward_pre_hook(_fail_moonshine)
    else:
        hook = None

    model.train()
    step_times: list[float] = []
    total_samples = 0
    total_target_tokens = 0
    total_combined_tokens = 0
    gpu_utils: list[float] = []

    iterator = iter(dataloader)

    def _next_prepared(dl):
        nonlocal iterator
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dl)
            batch = next(iterator)

        prepared = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                prepared[k] = v.to(device, non_blocking=pin_memory)
            elif isinstance(v, dict):
                prepared[k] = {
                    sk: (
                        sv.to(device, non_blocking=pin_memory)
                        if isinstance(sv, torch.Tensor)
                        else sv
                    )
                    for sk, sv in v.items()
                }
            else:
                prepared[k] = v
        return prepared

    for step_idx in range(warmup_steps + measure_steps):
        prepared_micros = [
            _next_prepared(dataloader) for _ in range(max(1, grad_accum))
        ]
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        step_nsent = 0
        step_ntok = 0
        step_naudio = 0
        for prepared in prepared_micros:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = trainer.compute_loss(model, prepared)
                if grad_accum > 1:
                    loss = loss / float(grad_accum)
            loss.backward()
            step_nsent += int(prepared["nsentences"])
            step_ntok += int(prepared["ntokens"])
            step_naudio += (
                int(prepared["net_input"]["precomputed_audio_mask"].sum().item())
                if "precomputed_audio_mask" in prepared["net_input"]
                else 0
            )
        optimizer.step()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        if step_idx >= warmup_steps:
            step_times.append(dt)
            total_samples += step_nsent
            total_target_tokens += step_ntok
            total_combined_tokens += step_ntok + step_naudio
            util = _sample_gpu_utilization(nvml_handle)
            if util is not None:
                gpu_utils.append(util)

    if hook is not None:
        hook.remove()

    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
    mean_step_s = sum(step_times) / max(1, len(step_times))
    total_measure_s = sum(step_times)
    recompiles = (
        int(sum(torch._dynamo.utils.counters.get("frames", {}).values()))
        if use_compile
        else 0
    )
    est_10k_usd = (mean_step_s * 10000.0 / 3600.0) * hourly_usd
    est_100k_usd = est_10k_usd * 10.0

    result = {
        "name": name,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch": batch_size * grad_accum,
        "audio_pad_multiple": audio_pad_multiple,
        "text_pad_multiple": text_pad_multiple,
        "attn_backend": attn_backend,
        "bf16": use_bf16,
        "tf32": use_tf32,
        "fused_adamw": use_fused_adamw,
        "group_by_length": group_by_length,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "prefetch_factor": prefetch_factor,
        "persistent_workers": persistent_workers,
        "torch_compile": use_compile,
        "gradient_checkpointing": gradient_checkpointing,
        "step_time_ms": round(mean_step_s * 1000.0, 2),
        "step_time_s": round(mean_step_s, 4),
        "samples_per_sec": round(total_samples / max(1e-6, total_measure_s), 2),
        "target_tokens_per_sec": round(
            total_target_tokens / max(1e-6, total_measure_s), 1
        ),
        "combined_tokens_per_sec": round(
            total_combined_tokens / max(1e-6, total_measure_s), 1
        ),
        "peak_vram_gb": round(peak_mem_gb, 2),
        "gpu_util_pct": (
            round(sum(gpu_utils) / len(gpu_utils), 1) if gpu_utils else None
        ),
        "dynamo_frames": recompiles,
        "est_10k_usd": round(est_10k_usd, 2),
        "est_100k_usd": round(est_100k_usd, 2),
    }
    del model, optimizer, trainer, dataloader
    torch.cuda.empty_cache()
    return result


def _run_eval_benchmark(
    *,
    model_args,
    data_args,
    eval_batch_size: int,
    val_samples: int = 200,
    use_compile: bool = True,
) -> dict[str, Any]:
    """Benchmark validation evaluation throughput at ``eval_batch_size`` on active GPU."""
    import copy

    import torch

    from data.dd_data import load_data
    from dd_generator import (
        DiscreteDiffusionGenerator,
        DiscreteDiffusionGeneratorArguments,
        MergeBLEU,
    )
    from trainer.dd_trainer import (
        DiscreteDiffusionTrainer,
        DiscreteDiffusionTrainingArguments,
    )
    from utils import load_model_tokenizer

    _configure_cuda_math(enable_tf32=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    local_data_args = copy.deepcopy(data_args)
    local_data_args.val_streaming_size = val_samples
    local_model_args = copy.deepcopy(model_args)
    local_model_args.dataset_type = local_data_args.dataset_type
    local_model_args.audio_encoder_name = local_data_args.audio_encoder_name
    local_model_args.train_length = False

    model, tokenizer = load_model_tokenizer(local_model_args, do_train=False)
    model = model.to(torch.device("cuda")).to(torch.bfloat16)
    if use_compile and getattr(model, "backbone_adapter", None) is not None:
        torch._dynamo.reset()
        torch._dynamo.config.capture_scalar_outputs = True
        model.backbone_adapter.compile_backbone(dynamic=True)

    (_, valid_set, _), collator = load_data(
        local_data_args,
        local_model_args,
        tokenizer,
        train=False,
        valid=True,
        test=False,
    )
    train_args = DiscreteDiffusionTrainingArguments(
        output_dir="/tmp/bench_eval_out",
        per_device_eval_batch_size=eval_batch_size,
        bf16=True,
        bf16_full_eval=True,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        eval_metric="bleu",
        eval_metrics=["bleu"],
        report_to="none",
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tokenizer
    )
    trainer = DiscreteDiffusionTrainer(
        model=model,
        args=train_args,
        eval_dataset=valid_set,
        generator=gen,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=MergeBLEU(),
    )
    t0 = time.perf_counter()
    metrics = trainer.evaluate()
    dt = time.perf_counter() - t0
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
    del model, trainer
    torch.cuda.empty_cache()
    return {
        "eval_batch_size": eval_batch_size,
        "val_samples": val_samples,
        "use_compile": use_compile,
        "eval_runtime_s": round(dt, 2),
        "samples_per_sec": round(val_samples / max(1e-6, dt), 2),
        "peak_vram_gb": round(peak_mem_gb, 2),
        "metrics": metrics,
    }


@app.function(
    image=image,
    gpu="L40S",
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def benchmark(
    config: str = "configs/vi2en_mmbert_prefix.json",
    mode: str = "sweep",
    warmup_steps: int = 16,
    measure_steps: int = 16,
    effective_batch_size: int = 256,
) -> dict[str, Any]:
    """Run GPU optimization sweep (batch size, padding multiples, eval batch size) on ``/vol/data/smoke``."""
    _ensure_remote_sys_path()
    volume.reload()

    import torch
    import transformers

    from data.dd_data import DiscreteDiffusionDataArguments
    from model.dd_model import DiscreteDiffusionModelArguments

    config_path = _resolve_config_path(config)
    parser = transformers.HfArgumentParser(
        (DiscreteDiffusionDataArguments, DiscreteDiffusionModelArguments)
    )
    data_args, model_args = parser.parse_json_file(
        json_file=config_path, allow_extra_keys=True
    )
    data_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"
    model_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"

    repo_id = getattr(data_args, "streaming_repo_id", None) or DEFAULT_DATASET_REPO_ID
    smoke_stage = _stage_dataset_dir(
        repo_id=repo_id,
        dest_dir=Path(SMOKE_DATA_DIR),
        train_shard_limit=4,
        include_dev=False,
    )
    data_args.precomputed_data_dir = SMOKE_DATA_DIR

    gpu_name, hourly_usd = _detect_runtime_gpu_and_rate()
    gpu_slug = "h100" if "H100" in gpu_name.upper() else "l40s"
    print(
        f"[benchmark] GPU={gpu_name} (${hourly_usd:.2f}/hr), "
        f"VRAM={torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB, "
        f"mode={mode}, smoke={json.dumps(smoke_stage)}",
        flush=True,
    )

    if mode == "ablation":
        return benchmark_l40s.local(
            config=config, warmup_steps=warmup_steps, measure_steps=measure_steps
        )

    batch_sweep: list[dict[str, Any]] = []
    for bs in (64, 128, 256):
        grad_accum = max(1, effective_batch_size // bs)
        name = f"bs_{bs}_ga_{grad_accum}_pad_32_16"
        print(f"[benchmark] Running {name}...", flush=True)
        try:
            res = _run_benchmark_setting(
                name=name,
                model_args=model_args,
                data_args=data_args,
                batch_size=bs,
                grad_accum=grad_accum,
                audio_pad_multiple=32,
                text_pad_multiple=16,
                use_bf16=True,
                use_tf32=True,
                use_fused_adamw=True,
                group_by_length=True,
                num_workers=4,
                pin_memory=True,
                prefetch_factor=4,
                persistent_workers=True,
                use_compile=True,
                warmup_steps=warmup_steps,
                measure_steps=measure_steps,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            res = {
                "name": name,
                "batch_size": bs,
                "grad_accum": grad_accum,
                "oom": True,
            }
        except Exception as exc:  # noqa: BLE001
            res = {
                "name": name,
                "batch_size": bs,
                "grad_accum": grad_accum,
                "error": repr(exc),
            }
        batch_sweep.append(res)
        print(f"[benchmark] {name}: {json.dumps(res)}", flush=True)

    valid_bs = [r for r in batch_sweep if "step_time_ms" in r]
    if not valid_bs:
        raise RuntimeError(f"All batch sizes failed in benchmark: {batch_sweep}")
    fastest_bs_run = min(valid_bs, key=lambda r: r["step_time_ms"])
    best_bs = int(fastest_bs_run["batch_size"])
    best_ga = int(fastest_bs_run["grad_accum"])

    pad_sweep: list[dict[str, Any]] = [
        {**fastest_bs_run, "name": f"pad_32_16_bs_{best_bs}_compile"}
    ]
    for audio_pad, text_pad, use_compile in (
        (8, 8, True),
        (1, 1, True),
        (1, 1, False),
    ):
        tag = "compile" if use_compile else "nocompile"
        name = f"pad_{audio_pad}_{text_pad}_bs_{best_bs}_{tag}"
        print(f"[benchmark] Running {name}...", flush=True)
        try:
            res = _run_benchmark_setting(
                name=name,
                model_args=model_args,
                data_args=data_args,
                batch_size=best_bs,
                grad_accum=best_ga,
                audio_pad_multiple=audio_pad,
                text_pad_multiple=text_pad,
                use_bf16=True,
                use_tf32=True,
                use_fused_adamw=True,
                group_by_length=True,
                num_workers=4,
                pin_memory=True,
                prefetch_factor=4,
                persistent_workers=True,
                use_compile=use_compile,
                warmup_steps=warmup_steps,
                measure_steps=measure_steps,
            )
        except Exception as exc:  # noqa: BLE001
            res = {
                "name": name,
                "batch_size": best_bs,
                "audio_pad_multiple": audio_pad,
                "text_pad_multiple": text_pad,
                "use_compile": use_compile,
                "error": repr(exc),
            }
        pad_sweep.append(res)
        print(f"[benchmark] {name}: {json.dumps(res)}", flush=True)

    valid_pad = [r for r in pad_sweep if "step_time_ms" in r]
    winning_train = min(valid_pad, key=lambda r: r["step_time_ms"])

    eval_sweep: list[dict[str, Any]] = []
    for eval_bs in (64, 128):
        print(f"[benchmark] Running eval_bs={eval_bs}...", flush=True)
        try:
            eres = _run_eval_benchmark(
                model_args=model_args,
                data_args=data_args,
                eval_batch_size=eval_bs,
                val_samples=200,
                use_compile=True,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            eres = {"eval_batch_size": eval_bs, "oom": True}
        except Exception as exc:  # noqa: BLE001
            eres = {"eval_batch_size": eval_bs, "error": repr(exc)}
        eval_sweep.append(eres)
        print(f"[benchmark] eval_bs={eval_bs}: {json.dumps(eres)}", flush=True)

    payload = {
        "gpu": gpu_name,
        "hourly_usd": hourly_usd,
        "effective_batch_size": effective_batch_size,
        "batch_size_sweep": batch_sweep,
        "pad_multiple_sweep": pad_sweep,
        "eval_batch_sweep": eval_sweep,
        "winning_setting": {
            "batch_size": int(winning_train["batch_size"]),
            "grad_accum": int(winning_train["grad_accum"]),
            "audio_pad_multiple": int(winning_train["audio_pad_multiple"]),
            "text_pad_multiple": int(winning_train["text_pad_multiple"]),
            "step_time_ms": winning_train["step_time_ms"],
            "samples_per_sec": winning_train["samples_per_sec"],
            "combined_tokens_per_sec": winning_train["combined_tokens_per_sec"],
            "peak_vram_gb": winning_train["peak_vram_gb"],
            "est_10k_usd": winning_train["est_10k_usd"],
        },
    }
    out_path = Path(f"{VOLUME_MOUNT_PATH}/logs/gpu_sweep_{gpu_slug}.json")
    _write_json_atomic(out_path, payload)
    volume.commit()
    print(f"[benchmark] Saved {out_path}:\n{json.dumps(payload, indent=2)}", flush=True)
    return payload


@app.function(
    image=image,
    gpu="L40S",
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def benchmark_l40s(
    config: str = "configs/vi2en_mmbert_prefix.json",
    warmup_steps: int = 8,
    measure_steps: int = 16,
) -> dict[str, Any]:
    """Run L40S optimization ablation and batch-size sweep on real data."""
    _ensure_remote_sys_path()
    volume.reload()

    import torch
    import transformers

    from data.dd_data import DiscreteDiffusionDataArguments
    from model.dd_model import DiscreteDiffusionModelArguments

    config_path = _resolve_config_path(config)
    parser = transformers.HfArgumentParser(
        (DiscreteDiffusionDataArguments, DiscreteDiffusionModelArguments)
    )
    data_args, model_args = parser.parse_json_file(
        json_file=config_path, allow_extra_keys=True
    )
    data_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"
    model_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"

    print(
        f"[benchmark_l40s] GPU={torch.cuda.get_device_name(0)}, "
        f"VRAM={torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB",
        flush=True,
    )

    ablations = [
        (
            "1_baseline_fp32",
            {
                "batch_size": 32,
                "use_bf16": False,
                "use_tf32": False,
                "use_fused_adamw": False,
                "group_by_length": False,
                "num_workers": 2,
                "pin_memory": False,
                "prefetch_factor": 2,
                "persistent_workers": False,
                "use_compile": False,
            },
        ),
        (
            "2_bf16_tf32",
            {
                "batch_size": 32,
                "use_bf16": True,
                "use_tf32": True,
                "use_fused_adamw": False,
                "group_by_length": False,
                "num_workers": 2,
                "pin_memory": False,
                "prefetch_factor": 2,
                "persistent_workers": False,
                "use_compile": False,
            },
        ),
        (
            "3_fused_adamw",
            {
                "batch_size": 32,
                "use_bf16": True,
                "use_tf32": True,
                "use_fused_adamw": True,
                "group_by_length": False,
                "num_workers": 2,
                "pin_memory": False,
                "prefetch_factor": 2,
                "persistent_workers": False,
                "use_compile": False,
            },
        ),
        (
            "4_length_grouped",
            {
                "batch_size": 32,
                "use_bf16": True,
                "use_tf32": True,
                "use_fused_adamw": True,
                "group_by_length": True,
                "num_workers": 2,
                "pin_memory": False,
                "prefetch_factor": 2,
                "persistent_workers": False,
                "use_compile": False,
            },
        ),
        (
            "5_dataloader_tuned",
            {
                "batch_size": 32,
                "use_bf16": True,
                "use_tf32": True,
                "use_fused_adamw": True,
                "group_by_length": True,
                "num_workers": 4,
                "pin_memory": True,
                "prefetch_factor": 4,
                "persistent_workers": True,
                "use_compile": False,
            },
        ),
        (
            "6_torch_compile",
            {
                "batch_size": 32,
                "use_bf16": True,
                "use_tf32": True,
                "use_fused_adamw": True,
                "group_by_length": True,
                "num_workers": 4,
                "pin_memory": True,
                "prefetch_factor": 4,
                "persistent_workers": True,
                "use_compile": True,
            },
        ),
    ]

    ablation_results: list[dict[str, Any]] = []
    for name, kwargs in ablations:
        print(f"[benchmark_l40s] Running {name}...", flush=True)
        try:
            res = _run_benchmark_setting(
                name=name,
                model_args=model_args,
                data_args=data_args,
                warmup_steps=warmup_steps,
                measure_steps=measure_steps,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            res = {"name": name, "error": repr(exc)}
        ablation_results.append(res)
        print(f"[benchmark_l40s] {name}: {json.dumps(res)}", flush=True)

    no_compile_ms = next(
        (
            r["step_time_ms"]
            for r in ablation_results
            if r["name"] == "5_dataloader_tuned" and "step_time_ms" in r
        ),
        None,
    )
    compile_ms = next(
        (
            r["step_time_ms"]
            for r in ablation_results
            if r["name"] == "6_torch_compile" and "step_time_ms" in r
        ),
        None,
    )
    keep_compile = bool(
        no_compile_ms
        and compile_ms
        and (no_compile_ms - compile_ms) / no_compile_ms >= 0.10
    )

    sweep_results: list[dict[str, Any]] = []
    for bs in (32, 64, 128, 256):
        name = f"sweep_bs_{bs}"
        print(
            f"[benchmark_l40s] Running {name} (compile={keep_compile})...", flush=True
        )
        try:
            res = _run_benchmark_setting(
                name=name,
                model_args=model_args,
                data_args=data_args,
                batch_size=bs,
                use_bf16=True,
                use_tf32=True,
                use_fused_adamw=True,
                group_by_length=True,
                num_workers=4,
                pin_memory=True,
                prefetch_factor=4,
                persistent_workers=True,
                use_compile=keep_compile,
                warmup_steps=warmup_steps,
                measure_steps=measure_steps,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            res = {"name": name, "batch_size": bs, "oom": True}
        except Exception as exc:  # noqa: BLE001
            res = {"name": name, "batch_size": bs, "error": repr(exc)}
        sweep_results.append(res)
        print(f"[benchmark_l40s] {name}: {json.dumps(res)}", flush=True)

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "keep_torch_compile": keep_compile,
        "ablations": ablation_results,
        "batch_size_sweep": sweep_results,
    }
    _write_json_atomic(Path(f"{VOLUME_MOUNT_PATH}/logs/l40s_benchmark.json"), payload)
    volume.commit()
    return payload


@app.function(
    image=image,
    gpu="L40S",
    timeout=57600,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=_resolve_training_secrets(),
)
def train(
    config: str = "configs/vi2en_mmbert_prefix.json",
    smoke: bool = False,
    resume: bool = True,
    max_steps: int | None = None,
    stop_after_steps: int | None = None,
    resume_from_checkpoint: str | None = None,
    finetune_from_model: str | None = None,
    per_device_train_batch_size: int | None = None,
    per_device_eval_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    learning_rate: float | None = None,
    audio_lr_multiplier: float | None = None,
    audio_pad_multiple: int | None = None,
    text_pad_multiple: int | None = None,
    eval_steps: int | None = None,
    save_steps: int | None = None,
    val_samples: int | None = None,
    run_name: str | None = None,
    use_torch_compile: bool = True,
    push_best: bool | None = None,
    max_runtime_hours: float | None = None,
    min_bleu_at_4k: float | None = None,
) -> dict[str, Any]:
    """Train or smoke-test the vi2en mmBERT diffusion model on 1x GPU (L40S or H100).

    Args:
        config: Path to the training JSON config file.
        smoke: Run a 500-step smoke run on a small subset with final BLEU eval.
        resume: Resume from the latest checkpoint in the Modal Volume if found.
        max_steps: Optional override for total optimizer steps.
        stop_after_steps: Optional early-stop step count (keeps full LR schedule
            for testing checkpoint save and resume).
        resume_from_checkpoint: Explicit checkpoint path to resume from.
        finetune_from_model: Optional checkpoint path for warm-start weight loading.
        per_device_train_batch_size: Optional train batch size override.
        per_device_eval_batch_size: Optional eval batch size override.
        gradient_accumulation_steps: Optional gradient accumulation override.
        learning_rate: Optional base learning rate override.
        audio_lr_multiplier: Optional audio-bridge LR multiplier override.
        audio_pad_multiple: Optional collator audio frame padding multiple override.
        text_pad_multiple: Optional collator text sequence padding multiple override.
        eval_steps: Optional override for evaluation interval in steps.
        save_steps: Optional override for checkpoint save interval in steps.
        val_samples: Optional override for ``val_streaming_size``.
        run_name: Optional override for run base name (checkpoint/log directory).
        use_torch_compile: Whether to apply ``torch.compile`` to the ModernBERT
            backbone (enable only when verified >=10% faster without recompile storms).
        push_best: Whether to push the best checkpoint to HF Hub after training.
            Defaults to True for full runs and False for smoke runs.
        max_runtime_hours: Optional runtime guardrail in hours before stopping early.
        min_bleu_at_4k: Optional minimum ``eval_bleu`` guardrail at step >= 4000.

    Returns:
        Summary dictionary with loss history, evaluation metrics, Volume log
        paths, and L40S runtime/cost estimate.
    """
    _ensure_remote_sys_path()
    volume.reload()
    t_start = time.monotonic()

    import torch
    import transformers
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint

    from data.dd_data import DiscreteDiffusionDataArguments, load_data
    from dd_generator import (
        DiscreteDiffusionGenerator,
        DiscreteDiffusionGeneratorArguments,
        MergeBLEU,
        MergeRouge,
        MergeWER,
        MultiMetric,
    )
    from model.dd_model import DiscreteDiffusionModelArguments
    from trainer.dd_trainer import (
        DiscreteDiffusionTrainer,
        DiscreteDiffusionTrainingArguments,
    )
    from utils import argument_filter, load_ckpt, load_model_tokenizer

    _configure_cuda_math(enable_tf32=True)

    config_path = _resolve_config_path(config)
    parser = transformers.HfArgumentParser(
        (
            DiscreteDiffusionDataArguments,
            DiscreteDiffusionModelArguments,
            DiscreteDiffusionTrainingArguments,
            DiscreteDiffusionGeneratorArguments,
        )
    )
    data_args, model_args, train_args, gen_args = parser.parse_json_file(
        json_file=config_path, allow_extra_keys=True
    )

    run_base_name = (
        run_name or getattr(train_args, "run_name", None) or Path(config_path).stem
    )
    run_suffix = "_smoke" if smoke and not run_base_name.endswith("_smoke") else ""
    run_id = f"{run_base_name}{run_suffix}"
    train_args.run_name = run_id

    ckpt_root = Path(f"{VOLUME_MOUNT_PATH}/checkpoints/{run_id}")
    log_root = Path(f"{VOLUME_MOUNT_PATH}/logs/{run_id}")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = log_root / "metrics.jsonl"

    train_args.output_dir = str(ckpt_root)
    train_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"
    model_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"
    data_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"

    # L40S defaults & overrides
    train_args.bf16 = True
    train_args.bf16_full_eval = True
    train_args.optim = "adamw_torch_fused"
    train_args.dataloader_num_workers = max(4, int(train_args.dataloader_num_workers))
    train_args.dataloader_pin_memory = True
    train_args.dataloader_prefetch_factor = 4
    train_args.dataloader_persistent_workers = True
    train_args.push_to_hub = (
        False  # Best checkpoint is pushed explicitly after training.
    )

    if per_device_train_batch_size is not None:
        train_args.per_device_train_batch_size = int(per_device_train_batch_size)
    if per_device_eval_batch_size is not None:
        train_args.per_device_eval_batch_size = int(per_device_eval_batch_size)
    if gradient_accumulation_steps is not None:
        train_args.gradient_accumulation_steps = int(gradient_accumulation_steps)
    if learning_rate is not None:
        train_args.learning_rate = float(learning_rate)
    if audio_lr_multiplier is not None:
        train_args.audio_lr_multiplier = float(audio_lr_multiplier)
    if audio_pad_multiple is not None:
        data_args.audio_pad_multiple = int(audio_pad_multiple)
    if text_pad_multiple is not None:
        data_args.text_pad_multiple = int(text_pad_multiple)
    if finetune_from_model is not None:
        train_args.finetune_from_model = finetune_from_model

    repo_id = getattr(data_args, "streaming_repo_id", None) or DEFAULT_DATASET_REPO_ID
    if smoke:
        train_args.max_steps = int(max_steps) if max_steps is not None else 500
        train_args.save_strategy = "steps"
        train_args.save_steps = 250
        train_args.logging_steps = 25
        if eval_steps is not None:
            train_args.eval_strategy = "steps"
            train_args.eval_steps = int(eval_steps)
        else:
            train_args.eval_strategy = "no"
        train_args.do_eval = True
        train_args.load_best_model_at_end = False
        smoke_stage = _stage_dataset_dir(
            repo_id=repo_id,
            dest_dir=Path(SMOKE_DATA_DIR),
            train_shard_limit=4,
            include_dev=False,
        )
        print(f"[{run_id}] Smoke data staged: {json.dumps(smoke_stage)}", flush=True)
        data_args.precomputed_data_dir = SMOKE_DATA_DIR
        data_args.max_dataset_samples = None
        data_args.val_streaming_size = (
            int(val_samples) if val_samples is not None else 200
        )
        gen_args.oracle_length = True
    else:
        if max_steps is not None:
            train_args.max_steps = int(max_steps)
        if eval_steps is not None:
            train_args.eval_steps = int(eval_steps)
        if save_steps is not None:
            train_args.save_steps = int(save_steps)
        if val_samples is not None:
            data_args.val_streaming_size = int(val_samples)
        configured_dir = getattr(data_args, "precomputed_data_dir", "")
        if not configured_dir or (
            configured_dir == FULL_DATA_DIR
            and not (Path(FULL_DATA_DIR) / "metadata.json").is_file()
        ):
            full_stage = _stage_full_dataset_parallel(
                repo_id=repo_id,
                dest_dir=Path(FULL_DATA_DIR),
            )
            print(f"[{run_id}] Full data staged: {json.dumps(full_stage)}", flush=True)
            data_args.precomputed_data_dir = FULL_DATA_DIR

    report_to = _resolve_wandb_setting(train_args.report_to, run_id)
    train_args.report_to = [report_to] if report_to != "none" else []

    # Length-grouped batching by (audio_len + target_len)
    data_args.streaming_length_grouping = True
    data_args.length_group_batch_size = train_args.per_device_train_batch_size
    data_args.length_group_pool_batches = 16

    model_args.dataset_type = data_args.dataset_type
    model_args.audio_encoder_name = data_args.audio_encoder_name
    model_args.train_length = bool(getattr(train_args, "train_length", False))
    model, tokenizer = load_model_tokenizer(model_args, do_train=True)

    resume_ckpt = None
    if resume_from_checkpoint:
        resume_ckpt = resume_from_checkpoint
        print(
            f"[{run_id}] Resuming from explicit checkpoint: {resume_ckpt}", flush=True
        )
    elif resume and ckpt_root.exists():
        resume_ckpt = get_last_checkpoint(str(ckpt_root))
        if resume_ckpt:
            print(f"[{run_id}] Resuming from checkpoint: {resume_ckpt}", flush=True)

    if resume_ckpt is None and getattr(train_args, "finetune_from_model", None):
        print(
            f"[{run_id}] Warm-starting weights from {train_args.finetune_from_model}...",
            flush=True,
        )
        model = load_ckpt(model, train_args.finetune_from_model, do_train=True)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    audio_encoder_loaded = getattr(model, "audio_encoder", None) is not None
    print(
        f"[{run_id}] Model ready: total_params={total_params:,}, "
        f"trainable_params={trainable_params:,}, "
        f"audio_encoder_loaded={audio_encoder_loaded}, "
        f"load_audio_encoder={getattr(model_args, 'load_audio_encoder', True)}, "
        f"skip_legacy_length_head={getattr(model_args, 'skip_legacy_length_head', False)}",
        flush=True,
    )

    if use_torch_compile and getattr(model, "backbone_adapter", None) is not None:
        torch._dynamo.config.capture_scalar_outputs = True
        model.backbone_adapter.compile_backbone(dynamic=True)

    (train_set, valid_set, _), collator = load_data(
        data_args, model_args, tokenizer, train=True, valid=True, test=False
    )
    generator = DiscreteDiffusionGenerator(gen_args, tokenizer=tokenizer)

    if getattr(train_args, "eval_metrics", None):
        metric = MultiMetric(train_args.eval_metrics)
    elif train_args.eval_metric == "bleu":
        metric = MergeBLEU()
    elif train_args.eval_metric == "rouge":
        metric = MergeRouge()
    elif train_args.eval_metric == "wer":
        metric = MergeWER()
    else:
        metric = None

    loss_history: list[dict[str, Any]] = []

    class _VolumePersistenceCallback(TrainerCallback):
        """Log metrics to Volume JSONL, commit checkpoints, and support stop step."""

        def on_log(self, args, state, control, logs=None, **_kwargs):
            if logs is None:
                return
            entry = {
                "step": int(state.global_step),
                "elapsed_s": round(time.monotonic() - t_start, 2),
                **logs,
            }
            loss_history.append(entry)
            _append_jsonl(metrics_jsonl, entry)
            print(f"[{run_id}] {json.dumps(entry)}", flush=True)
            import math

            for key in ("loss", "grad_norm", "eval_loss"):
                if key in logs and not math.isfinite(float(logs[key])):
                    raise RuntimeError(
                        f"Non-finite {key}={logs[key]} detected at step {state.global_step}"
                    )

        def on_step_end(self, args, state, control, **_kwargs):
            if stop_after_steps is not None and state.global_step >= stop_after_steps:
                control.should_save = True
                control.should_training_stop = True
            if max_runtime_hours is not None:
                elapsed_hours = (time.monotonic() - t_start) / 3600.0
                if elapsed_hours >= float(max_runtime_hours):
                    print(
                        f"[{run_id}] Runtime guardrail reached ({elapsed_hours:.2f}h >= {max_runtime_hours:.2f}h) at step {state.global_step}; saving and stopping.",
                        flush=True,
                    )
                    control.should_save = True
                    control.should_training_stop = True

        def on_save(self, args, state, control, **_kwargs):
            print(
                f"[{run_id}] Checkpoint saved at step {state.global_step}; committing Volume.",
                flush=True,
            )
            volume.commit()

        def on_evaluate(self, args, state, control, metrics=None, **_kwargs):
            if metrics is not None:
                _append_jsonl(
                    metrics_jsonl, {"step": int(state.global_step), **metrics}
                )
                if (
                    min_bleu_at_4k is not None
                    and int(state.global_step) >= 4000
                    and float(metrics.get("eval_bleu", 0.0)) < float(min_bleu_at_4k)
                ):
                    print(
                        f"[{run_id}] Quality guardrail triggered at step {state.global_step}: eval_bleu={metrics.get('eval_bleu')} < {min_bleu_at_4k}; stopping.",
                        flush=True,
                    )
                    control.should_save = True
                    control.should_training_stop = True
            volume.commit()

    trainer = DiscreteDiffusionTrainer(
        model=model,
        args=train_args,
        train_dataset=train_set,
        eval_dataset=valid_set,
        generator=generator,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=metric,
        callbacks=[_VolumePersistenceCallback()],
    )

    tokenizer.save_pretrained(train_args.output_dir)
    _write_json_atomic(
        ckpt_root / "args.json",
        {
            "data": argument_filter(data_args.__dict__),
            "generator": argument_filter(gen_args.__dict__),
            "model": argument_filter(model_args.__dict__),
            "train": argument_filter(train_args.__dict__),
        },
    )

    # Assert precomputed path does not invoke Moonshine encoder during training/eval.
    moonshine_hook = None
    if hasattr(model, "audio_encoder") and model.audio_encoder is not None:

        def _guard_moonshine(*_a, **_kw):
            raise RuntimeError(
                "Moonshine audio_encoder forward invoked despite precomputed embeddings."
            )

        moonshine_hook = model.audio_encoder.register_forward_pre_hook(_guard_moonshine)

    try:
        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
        final_step = int(trainer.state.global_step)
        eval_metrics: dict[str, Any] = {}
        run_final_eval = train_args.do_eval and (
            stop_after_steps is None or final_step >= train_args.max_steps
        )
        if run_final_eval and valid_set is not None:
            existing_eval = next(
                (
                    entry
                    for entry in reversed(loss_history)
                    if entry.get("step") == final_step and "eval_bleu" in entry
                ),
                None,
            )
            if smoke and existing_eval is not None:
                eval_metrics = {
                    k: v
                    for k, v in existing_eval.items()
                    if k not in ("step", "elapsed_s")
                }
                _write_json_atomic(log_root / "eval_results.json", eval_metrics)
            else:
                print(
                    f"[{run_id}] Running final evaluation at step {final_step} "
                    f"(oracle_length={gen_args.oracle_length})...",
                    flush=True,
                )
                eval_metrics = trainer.evaluate()
                _write_json_atomic(log_root / "eval_results.json", eval_metrics)
    finally:
        if moonshine_hook is not None:
            moonshine_hook.remove()

    best_ckpt = trainer.state.best_model_checkpoint or get_last_checkpoint(
        str(ckpt_root)
    )
    should_push = (not smoke) if push_best is None else bool(push_best)
    pushed_repo = None
    hub_model_id = getattr(train_args, "hub_model_id", None) or DEFAULT_HUB_MODEL_ID
    if should_push and best_ckpt and os.getenv("HF_TOKEN"):
        push_mod = _load_script_module(
            "scripts/model-manager/push_checkpoint.py", "push_checkpoint"
        )
        push_mod.push_checkpoint_to_hub(
            repo_id=hub_model_id,
            checkpoint_dir=os.path.normpath(best_ckpt),
            repo_type="model",
            token=os.getenv("HF_TOKEN"),
        )
        from huggingface_hub import HfApi

        api = HfApi(token=os.getenv("HF_TOKEN"))
        for root_file in ("config.json", "pytorch_model.bin", "model.safetensors"):
            candidate = Path(best_ckpt) / root_file
            if candidate.is_file():
                api.upload_file(
                    path_or_fileobj=str(candidate),
                    path_in_repo=root_file,
                    repo_id=hub_model_id,
                    repo_type="model",
                    commit_message=f"Upload best {root_file} to repository root",
                )
        pushed_repo = hub_model_id

    gpu_name, hourly_usd = _detect_runtime_gpu_and_rate()
    elapsed_sec = time.monotonic() - t_start
    est_cost_usd = (elapsed_sec / 3600.0) * hourly_usd
    summary = {
        "run_id": run_id,
        "gpu": gpu_name,
        "hourly_usd": hourly_usd,
        "smoke": smoke,
        "report_to": report_to,
        "resumed_from": resume_ckpt,
        "finetune_from_model": getattr(train_args, "finetune_from_model", None),
        "nan_skip_count": int(getattr(trainer, "_total_nonfinite_skipped_steps", 0)),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "audio_encoder_loaded": audio_encoder_loaded,
        "final_step": int(trainer.state.global_step),
        "train_loss": float(train_result.training_loss),
        "loss_history": loss_history,
        "eval_metrics": eval_metrics,
        "best_checkpoint": best_ckpt,
        "pushed_repo": pushed_repo,
        "metrics_log_path": f"{VOLUME_NAME}:{metrics_jsonl}",
        "eval_log_path": f"{VOLUME_NAME}:{log_root / 'eval_results.json'}",
        "elapsed_seconds": round(elapsed_sec, 2),
        "estimated_cost_usd": round(est_cost_usd, 4),
    }
    _write_json_atomic(log_root / "run_summary.json", summary)
    volume.commit()
    print(f"[{run_id}] Run summary:\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.function(
    image=image,
    timeout=1800,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def stage_fleurs_vi2en(
    splits: tuple[str, ...] = ("validation", "test"),
    cache_dir: str = FLEURS_CACHE_DIR,
    output_dir: str = FLEURS_EVAL_DIR,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Download, align, verify, and cache ``google/fleurs`` vi-to-en splits on Volume."""
    _ensure_remote_sys_path()
    volume.reload()
    t_start = time.monotonic()

    eval_mod = _load_script_module("scripts/model-manager/eval_vi2en.py", "eval_vi2en")
    all_stats: dict[str, Any] = {}
    for split in splits:
        rows, stats = eval_mod.load_fleurs_vi2en_split(
            split, cache_dir=cache_dir, force_rebuild=force_rebuild
        )
        all_stats[split] = stats
        print(
            f"[stage_fleurs_vi2en] split={split} retained={len(rows)} "
            f"unique_ids={stats.get('retained_unique_ids')} "
            f"dur_mean={stats.get('audio_duration_mean_sec', 0.0):.2f}s",
            flush=True,
        )

    payload = {
        "cache_dir": cache_dir,
        "splits": all_stats,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
    }
    _write_json_atomic(Path(output_dir) / "fleurs_dataset_stats.json", payload)
    volume.commit()
    return payload


@app.function(
    image=image,
    gpu="L40S",
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def eval_checkpoint(
    repo_id: str,
    output_json: str = f"{VOLUME_MOUNT_PATH}/logs/eval_vi2en.json",
    dataset_id: str = "aiai-laboratory/vietspeech-validation-translated",
    split: str = "validation",
    limit: int = 100,
    batch_size: int = 64,
    iterations: int = 10,
    strategy: str = "reparam-uncond-deterministic-cosine",
    length_mode: str = "oracle",
    length_beam: int = 1,
    max_length: int = 64,
    seed: int = 42,
    warmup_batches: int = 1,
    fleurs_cache_dir: str = FLEURS_CACHE_DIR,
    cache_audio_embeds: bool = False,
    decoding_kwargs_json: str = "",
) -> dict[str, Any]:
    """Run ``scripts/model-manager/eval_vi2en.py`` on 1x L40S and persist JSON to Volume."""
    _ensure_remote_sys_path()
    volume.reload()
    t_start = time.monotonic()

    from transformers import Wav2Vec2FeatureExtractor

    eval_mod = _load_script_module("scripts/model-manager/eval_vi2en.py", "eval_vi2en")
    eval_mod.set_seed(seed)

    extra_kwargs = json.loads(decoding_kwargs_json) if decoding_kwargs_json else {}

    model, tokenizer, config, is_pruned = eval_mod.load_model_and_tokenizer(
        repo_id, "cuda"
    )
    fmt_label = "pruned/mmBERT" if is_pruned else "legacy/v1"
    audio_encoder_name = getattr(
        config, "audio_encoder_name", "UsefulSensors/moonshine-streaming-medium"
    )
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(audio_encoder_name)

    rows, dataset_stats = eval_mod.load_eval_rows(
        dataset_id,
        split,
        limit=limit,
        fleurs_cache_dir=fleurs_cache_dir,
    )
    print(
        f"[eval_checkpoint] Evaluating {repo_id} ({fmt_label}) on {len(rows)} samples "
        f"(dataset={dataset_id}, split={split}, bs={batch_size}, iter={iterations}, "
        f"length_mode={length_mode}, extra={extra_kwargs})...",
        flush=True,
    )

    summary, details = eval_mod.run_evaluation(
        model=model,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        rows=rows,
        device="cuda",
        batch_size=batch_size,
        iterations=iterations,
        strategy=strategy,
        length_mode=length_mode,
        length_beam=length_beam,
        max_length=max_length,
        warmup_batches=warmup_batches,
        show_progress=False,
        cache_audio_embeds=cache_audio_embeds,
        **extra_kwargs,
    )
    length_predictor_stats = eval_mod.evaluate_syllable_length_on_rows(
        model=model,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        rows=rows,
        device="cuda",
        batch_size=max(1, min(64, batch_size)),
        infer_buffer_ratio=extra_kwargs.get("infer_buffer_ratio"),
        infer_buffer_min=extra_kwargs.get("infer_buffer_min"),
    )
    duration_buckets = eval_mod.compute_duration_bucket_metrics(
        details["hyps"],
        details["refs"],
        details["audio_durations"],
        moonshine_frames=details.get("moonshine_frames"),
        pred_lengths=details["lengths"],
        ref_lengths=details["ref_lengths"],
        cut_flags=details["cut_flags"],
    )

    gpu_name, hourly_usd = _detect_runtime_gpu_and_rate()
    elapsed_sec = time.monotonic() - t_start
    est_cost_usd = (elapsed_sec / 3600.0) * hourly_usd
    payload = {
        "config": {
            "repo_id": repo_id,
            "dataset_id": dataset_id,
            "split": split,
            "limit": limit,
            "batch_size": batch_size,
            "iterations": iterations,
            "strategy": strategy,
            "length_mode": length_mode,
            "length_beam": length_beam,
            "max_length": max_length,
            "seed": seed,
            "warmup_batches": warmup_batches,
            "cache_audio_embeds": cache_audio_embeds,
            **extra_kwargs,
            "resolved_device": "cuda",
            "gpu": gpu_name,
            "checkpoint_format": fmt_label,
            "model_length_mode": getattr(config, "length_mode", "legacy"),
            "infer_buffer_ratio": extra_kwargs.get(
                "infer_buffer_ratio", getattr(config, "infer_buffer_ratio", None)
            ),
            "infer_buffer_min": extra_kwargs.get(
                "infer_buffer_min", getattr(config, "infer_buffer_min", None)
            ),
            "num_samples": len(details["refs"]),
        },
        "dataset_stats": dataset_stats,
        "length_predictor": length_predictor_stats,
        "duration_buckets": duration_buckets,
        "summary": {"english": summary},
        "details": {"english": details},
        "elapsed_seconds": round(elapsed_sec, 2),
        "hourly_usd": hourly_usd,
        "estimated_cost_usd": round(est_cost_usd, 4),
    }
    _write_json_atomic(Path(output_json), payload)
    volume.commit()
    print(
        f"[eval_checkpoint] Done on {gpu_name} in {elapsed_sec:.2f}s (${est_cost_usd:.4f}): {json.dumps(summary, indent=2)}",
        flush=True,
    )
    return {
        "output_json": output_json,
        "gpu": gpu_name,
        "hourly_usd": hourly_usd,
        "model_length_mode": getattr(config, "length_mode", "legacy"),
        "infer_buffer_ratio": payload["config"]["infer_buffer_ratio"],
        "infer_buffer_min": payload["config"]["infer_buffer_min"],
        "length_predictor": length_predictor_stats,
        "summary": summary,
        "elapsed_seconds": round(elapsed_sec, 2),
        "estimated_cost_usd": round(est_cost_usd, 4),
    }


def select_best_sweep_entry(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the highest-scoring sweep entry by FLEURS BLEU-4 and chrF++.

    Args:
        entries: Non-empty list of sweep result dictionaries containing
            ``summary`` metrics (``bleu-4``, ``bleu-4-raw``, ``chrf++``).

    Returns:
        The winning sweep entry dictionary.

    Raises:
        ValueError: If ``entries`` is empty.
    """
    if not entries:
        raise ValueError("entries must be non-empty when selecting a sweep winner.")
    return max(
        entries,
        key=lambda entry: (
            float(entry.get("summary", {}).get("bleu-4", 0.0)),
            float(entry.get("summary", {}).get("bleu-4-raw", 0.0)),
            float(entry.get("summary", {}).get("chrf++", 0.0)),
        ),
    )


@app.function(
    image=image,
    gpu="L40S",
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def fleurs_decoding_sweep(
    repo_id: str,
    configs_json: str,
    dataset_id: str = "google/fleurs",
    split: str = "validation",
    limit: int = -1,
    batch_size: int = 64,
    cache_dir: str = FLEURS_CACHE_DIR,
    output_dir: str = FLEURS_EVAL_DIR,
    sweep_name: str = "fleurs_val_sweep",
    seed: int = 42,
    warmup_batches: int = 1,
    skip_existing: bool = True,
    measure_bs1_latency: bool = False,
    bs1_limit: int = 50,
    bs1_warmup: int = 5,
    compile_bs1_name: str = "",
    compile_mode: str = "default",
) -> dict[str, Any]:
    """Run multiple decoding configurations (and optional checkpoints) in one warm container."""
    _ensure_remote_sys_path()
    volume.reload()
    t_sweep_start = time.monotonic()

    from transformers import Wav2Vec2FeatureExtractor

    eval_mod = _load_script_module("scripts/model-manager/eval_vi2en.py", "eval_vi2en")
    configs: list[dict[str, Any]] = json.loads(configs_json)

    rows, dataset_stats = eval_mod.load_eval_rows(
        dataset_id,
        split,
        limit=limit,
        fleurs_cache_dir=cache_dir,
    )
    print(
        f"[fleurs_decoding_sweep] Loaded {len(rows)} rows (dataset={dataset_id}, split={split})",
        flush=True,
    )

    active_repo_id = repo_id
    model, tokenizer, config, is_pruned = eval_mod.load_model_and_tokenizer(
        active_repo_id, "cuda"
    )
    fmt_label = "pruned/mmBERT" if is_pruned else "legacy/v1"
    audio_encoder_name = getattr(
        config, "audio_encoder_name", "UsefulSensors/moonshine-streaming-medium"
    )
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(audio_encoder_name)
    gpu_name, hourly_usd = _detect_runtime_gpu_and_rate()

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    length_stats = eval_mod.evaluate_syllable_length_on_rows(
        model=model,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        rows=rows,
        device="cuda",
        batch_size=min(64, batch_size),
    )
    if length_stats is not None:
        _write_json_atomic(
            out_root / f"length_predictor_{split}.json",
            {
                "repo_id": active_repo_id,
                "split": split,
                "dataset_stats": dataset_stats,
                "length_predictor": length_stats,
            },
        )
        volume.commit()
        print(
            f"[fleurs_decoding_sweep] Length predictor ({split}): {json.dumps(length_stats)}",
            flush=True,
        )

    results_list: list[dict[str, Any]] = []
    results_by_name: dict[str, dict[str, Any]] = {}
    backbone_compiled = False

    def _switch_model(target_repo_id: str) -> None:
        """Reload model weights only when ``target_repo_id`` differs from active."""
        nonlocal \
            active_repo_id, \
            model, \
            tokenizer, \
            config, \
            is_pruned, \
            fmt_label, \
            backbone_compiled
        if target_repo_id == active_repo_id:
            return
        import gc

        import torch

        model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        loaded = eval_mod.load_model_and_tokenizer(target_repo_id, "cuda")
        model, tokenizer, config, is_pruned = loaded
        fmt_label = "pruned/mmBERT" if is_pruned else "legacy/v1"
        active_repo_id = target_repo_id
        backbone_compiled = False
        print(
            f"[fleurs_decoding_sweep] Switched checkpoint to {target_repo_id}",
            flush=True,
        )

    for idx, cfg_item in enumerate(configs):
        cfg = dict(cfg_item)
        name = str(cfg.pop("name"))
        use_best_from = cfg.pop("use_best_repo_from", None)
        item_repo_id = cfg.pop("repo_id", None)
        if use_best_from:
            candidates = [
                results_by_name[c_name]
                for c_name in use_best_from
                if c_name in results_by_name
            ]
            best_ckpt_entry = select_best_sweep_entry(candidates)
            target_repo_id = str(best_ckpt_entry["config"]["repo_id"])
            print(
                f"[fleurs_decoding_sweep] {name}: resolved winner checkpoint "
                f"{target_repo_id} from '{best_ckpt_entry['name']}'",
                flush=True,
            )
        else:
            target_repo_id = str(item_repo_id) if item_repo_id else repo_id

        compile_this = bool(cfg.pop("compile_inference", False))
        cfg_compile_mode = str(cfg.pop("compile_mode", compile_mode))
        run_path = out_root / f"{name}.json"
        bs1_path = out_root / f"{name}_bs1.json"

        eval_mod.set_seed(int(cfg.pop("seed", seed)))
        run_bs = int(cfg.pop("batch_size", batch_size))
        run_limit = int(cfg.pop("limit", -1))
        run_warmup = int(cfg.pop("warmup_batches", warmup_batches))
        run_rows = rows[:run_limit] if run_limit > 0 else rows
        if skip_existing and run_path.is_file():
            existing = json.loads(run_path.read_text(encoding="utf-8"))
            existing_cfg = existing.get("config", {})
            if (
                existing_cfg.get("num_samples") == len(run_rows)
                and existing_cfg.get("repo_id") == target_repo_id
            ):
                entry = {
                    "name": name,
                    "output_json": str(run_path),
                    "config": existing_cfg,
                    "summary": existing.get("summary", {}).get("english", {}),
                    "duration_buckets": existing.get("duration_buckets", []),
                    "elapsed_seconds": existing.get("elapsed_seconds", 0.0),
                    "estimated_cost_usd": existing.get("estimated_cost_usd", 0.0),
                    "cached": True,
                }
                if measure_bs1_latency and bs1_path.is_file():
                    bs1_data = json.loads(bs1_path.read_text(encoding="utf-8"))
                    entry["bs1_latency"] = bs1_data.get("summary", {})
                results_list.append(entry)
                results_by_name[name] = entry
                print(
                    f"[{idx + 1}/{len(configs)}] {name} (cached): "
                    f"B4={entry['summary'].get('bleu-4', 0.0):.2f} "
                    f"chrF++={entry['summary'].get('chrf++', 0.0):.2f}",
                    flush=True,
                )
                continue

        _switch_model(target_repo_id)

        if compile_this and not backbone_compiled:
            backbone_compiled = eval_mod.compile_model_backbone(
                model, compile_mode=cfg_compile_mode
            )
            print(
                f"[fleurs_decoding_sweep] Compiled backbone (mode={cfg_compile_mode}): {backbone_compiled}",
                flush=True,
            )

        t_run = time.monotonic()
        summary, details = eval_mod.run_evaluation(
            model=model,
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
            rows=run_rows,
            device="cuda",
            batch_size=run_bs,
            warmup_batches=run_warmup,
            show_progress=False,
            **cfg,
        )
        duration_buckets = eval_mod.compute_duration_bucket_metrics(
            details["hyps"],
            details["refs"],
            details["audio_durations"],
            moonshine_frames=details.get("moonshine_frames"),
            pred_lengths=details["lengths"],
            ref_lengths=details["ref_lengths"],
            cut_flags=details["cut_flags"],
        )
        run_elapsed = time.monotonic() - t_run
        run_cost = (run_elapsed / 3600.0) * hourly_usd

        payload = {
            "name": name,
            "config": {
                "repo_id": active_repo_id,
                "dataset_id": dataset_id,
                "split": split,
                "batch_size": run_bs,
                "warmup_batches": run_warmup,
                "compile_inference": compile_this or backbone_compiled,
                **cfg,
                "resolved_device": "cuda",
                "gpu": gpu_name,
                "checkpoint_format": fmt_label,
                "model_length_mode": getattr(config, "length_mode", "legacy"),
                "infer_buffer_ratio": cfg.get(
                    "infer_buffer_ratio", getattr(config, "infer_buffer_ratio", None)
                ),
                "infer_buffer_min": cfg.get(
                    "infer_buffer_min", getattr(config, "infer_buffer_min", None)
                ),
                "num_samples": len(details["refs"]),
            },
            "duration_buckets": duration_buckets,
            "summary": {"english": summary},
            "details": {"english": details},
            "elapsed_seconds": round(run_elapsed, 2),
            "hourly_usd": hourly_usd,
            "estimated_cost_usd": round(run_cost, 4),
        }
        _write_json_atomic(run_path, payload)

        bs1_summary = None
        if measure_bs1_latency and cfg.get("length_mode") != "oracle":
            bs1_rows = run_rows[: min(len(run_rows), int(bs1_limit))]
            bs1_cfg = dict(cfg)
            bs1_cfg["cache_audio_embeds"] = True
            eval_mod.set_seed(seed)
            t_bs1 = time.monotonic()
            bs1_sum, bs1_det = eval_mod.run_evaluation(
                model=model,
                tokenizer=tokenizer,
                feature_extractor=feature_extractor,
                rows=bs1_rows,
                device="cuda",
                batch_size=1,
                warmup_batches=int(bs1_warmup),
                show_progress=False,
                **bs1_cfg,
            )
            bs1_elapsed = time.monotonic() - t_bs1
            bs1_summary = {
                "num_samples": len(bs1_rows),
                "warmup_samples": int(bs1_warmup),
                "avg_ms": round(bs1_sum["avg_time_per_sample_sec"] * 1000.0, 2),
                "p50_ms": round(bs1_sum["latency_p50_ms"], 2),
                "p95_ms": round(bs1_sum["latency_p95_ms"], 2),
                "rtf": round(bs1_sum["rtf"], 4),
                "elapsed_seconds": round(bs1_elapsed, 2),
                "compiled": bool(compile_this or backbone_compiled),
            }
            _write_json_atomic(
                bs1_path,
                {
                    "name": f"{name}_bs1",
                    "config": payload["config"],
                    "summary": bs1_summary,
                    "times_sec": bs1_det["times"],
                },
            )

        volume.commit()
        entry = {
            "name": name,
            "output_json": str(run_path),
            "config": payload["config"],
            "summary": summary,
            "duration_buckets": duration_buckets,
            "bs1_latency": bs1_summary,
            "elapsed_seconds": round(run_elapsed, 2),
            "estimated_cost_usd": round(run_cost, 4),
            "cached": False,
        }
        results_list.append(entry)
        results_by_name[name] = entry
        print(
            f"[{idx + 1}/{len(configs)}] {name}: "
            f"B4={summary['bleu-4']:.2f} (raw={summary['bleu-4-raw']:.2f}) "
            f"chrF++={summary['chrf++']:.2f} "
            f"adj1={summary['repeat_1gram_adj_rate']:.3f} "
            f"2g={summary['repeat_2gram_rate']:.3f} "
            f"3g={summary['repeat_3gram_rate']:.3f} "
            f"cut={summary['cut_rate']:.3f} "
            f"tok/s={summary['tokens_per_sec']:.1f} "
            f"({run_elapsed:.1f}s, ${run_cost:.4f})"
            + (
                f" | bs1 p50={bs1_summary['p50_ms']:.1f}ms p95={bs1_summary['p95_ms']:.1f}ms"
                if bs1_summary
                else ""
            ),
            flush=True,
        )

    compiled_bs1_summary = None
    if compile_bs1_name:
        resolved_bs1_name = compile_bs1_name
        if compile_bs1_name == "__best__" and results_list:
            best_overall = select_best_sweep_entry(results_list)
            resolved_bs1_name = str(best_overall["name"])
        target_cfg = next(
            (dict(c) for c in configs if str(c.get("name")) == resolved_bs1_name),
            None,
        )
        if target_cfg is not None:
            resolved_entry = results_by_name.get(resolved_bs1_name, {})
            target_repo_id = str(
                resolved_entry.get("config", {}).get("repo_id")
                or target_cfg.get("repo_id")
                or repo_id
            )
            _switch_model(target_repo_id)
            for meta_key in (
                "name",
                "repo_id",
                "use_best_repo_from",
                "compile_inference",
                "compile_mode",
                "batch_size",
                "limit",
                "warmup_batches",
            ):
                target_cfg.pop(meta_key, None)
            target_seed = int(target_cfg.pop("seed", seed))
            target_cfg["cache_audio_embeds"] = True
            if not backbone_compiled:
                backbone_compiled = eval_mod.compile_model_backbone(
                    model, compile_mode=compile_mode
                )
                print(
                    f"[fleurs_decoding_sweep] Compiled backbone for bs=1 benchmark "
                    f"(mode={compile_mode}): {backbone_compiled}",
                    flush=True,
                )
            bs1_rows = rows[: min(len(rows), int(bs1_limit))]
            eval_mod.set_seed(target_seed)
            t_c_bs1 = time.monotonic()
            c_bs1_sum, c_bs1_det = eval_mod.run_evaluation(
                model=model,
                tokenizer=tokenizer,
                feature_extractor=feature_extractor,
                rows=bs1_rows,
                device="cuda",
                batch_size=1,
                warmup_batches=int(bs1_warmup),
                show_progress=False,
                **target_cfg,
            )
            c_bs1_elapsed = time.monotonic() - t_c_bs1
            compiled_bs1_summary = {
                "config_name": resolved_bs1_name,
                "repo_id": active_repo_id,
                "compile_mode": compile_mode,
                "num_samples": len(bs1_rows),
                "warmup_samples": int(bs1_warmup),
                "avg_ms": round(c_bs1_sum["avg_time_per_sample_sec"] * 1000.0, 2),
                "p50_ms": round(c_bs1_sum["latency_p50_ms"], 2),
                "p95_ms": round(c_bs1_sum["latency_p95_ms"], 2),
                "rtf": round(c_bs1_sum["rtf"], 4),
                "elapsed_seconds": round(c_bs1_elapsed, 2),
                "compiled": bool(backbone_compiled),
            }
            _write_json_atomic(
                out_root / f"{resolved_bs1_name}_compiled_bs1.json",
                {
                    "name": f"{resolved_bs1_name}_compiled_bs1",
                    "summary": compiled_bs1_summary,
                    "times_sec": c_bs1_det["times"],
                },
            )
            print(
                f"[fleurs_decoding_sweep] Compiled bs=1 ({resolved_bs1_name}, mode={compile_mode}): "
                f"p50={compiled_bs1_summary['p50_ms']:.1f}ms p95={compiled_bs1_summary['p95_ms']:.1f}ms "
                f"(elapsed={c_bs1_elapsed:.1f}s)",
                flush=True,
            )

    total_elapsed = time.monotonic() - t_sweep_start
    total_cost = (total_elapsed / 3600.0) * hourly_usd
    sweep_summary = {
        "sweep_name": sweep_name,
        "repo_id": repo_id,
        "dataset_id": dataset_id,
        "split": split,
        "gpu": gpu_name,
        "hourly_usd": hourly_usd,
        "dataset_stats": dataset_stats,
        "length_predictor": length_stats,
        "compiled_bs1_latency": compiled_bs1_summary,
        "results": results_list,
        "total_elapsed_seconds": round(total_elapsed, 2),
        "total_estimated_cost_usd": round(total_cost, 4),
    }
    _write_json_atomic(out_root / f"{sweep_name}_summary.json", sweep_summary)
    volume.commit()
    print(
        f"[fleurs_decoding_sweep] Completed {len(results_list)} runs on {gpu_name} "
        f"in {total_elapsed:.2f}s (${total_cost:.4f}).",
        flush=True,
    )
    return sweep_summary


def strip_envit5_prefix(text: str) -> str:
    """Strip any leading ``en:`` language prefix emitted by ``VietAI/envit5-translation``."""
    import re

    return re.sub(r"^\s*en\s*:\s*", "", str(text or ""), flags=re.IGNORECASE).strip()


def _transcribe_whisper_batch(
    waveforms: list[Any],
    *,
    processor: Any,
    whisper_model: Any,
    device: str,
    dtype: Any,
    language: str = "vi",
) -> list[str]:
    """Run forced-language Whisper ASR on a batch of 16 kHz waveforms (supporting >30s clips)."""
    import torch

    max_short_samples = 30 * 16000
    long_indices = [i for i, w in enumerate(waveforms) if len(w) > max_short_samples]
    short_indices = [i for i, w in enumerate(waveforms) if len(w) <= max_short_samples]
    outputs = [""] * len(waveforms)

    with torch.no_grad():
        if short_indices:
            short_wavs = [waveforms[i] for i in short_indices]
            inputs = processor(
                short_wavs,
                sampling_rate=16000,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(device=device, dtype=dtype)
            gen_ids = whisper_model.generate(
                input_features,
                language=language,
                task="transcribe",
                max_new_tokens=256,
            )
            texts = processor.batch_decode(gen_ids, skip_special_tokens=True)
            for idx, txt in zip(short_indices, texts, strict=True):
                outputs[idx] = txt.strip()

        if long_indices:
            long_wavs = [waveforms[i] for i in long_indices]
            inputs = processor(
                long_wavs,
                sampling_rate=16000,
                return_tensors="pt",
                truncation=False,
                padding="longest",
                return_attention_mask=True,
            )
            gen_kwargs: dict[str, Any] = {
                "input_features": inputs.input_features.to(device=device, dtype=dtype),
                "language": language,
                "task": "transcribe",
                "return_timestamps": True,
                "max_new_tokens": 400,
            }
            if hasattr(inputs, "attention_mask") and inputs.attention_mask is not None:
                gen_kwargs["attention_mask"] = inputs.attention_mask.to(device=device)
            gen_ids = whisper_model.generate(**gen_kwargs)
            texts = processor.batch_decode(gen_ids, skip_special_tokens=True)
            for idx, txt in zip(long_indices, texts, strict=True):
                outputs[idx] = txt.strip()

    return outputs


@app.function(
    image=image,
    gpu="L40S",
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def eval_ref_baseline(
    cache_dir: str = FLEURS_CACHE_DIR,
    output_dir: str = PHASE1_EVAL_DIR,
    splits: tuple[str, ...] = ("validation", "test"),
    whisper_model_id: str = "openai/whisper-large-v3-turbo",
    envit5_model_id: str = "VietAI/envit5-translation",
    asr_batch_size: int = 16,
    mt_batch_size: int = 32,
    bs1_limit: int = 50,
    bs1_warmup: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Whisper-large-v3-turbo (vi ASR) -> EnviT5 (vi->en MT) on FLEURS."""
    _ensure_remote_sys_path()
    volume.reload()
    t_start = time.monotonic()

    import jiwer
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        PreTrainedTokenizerFast,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    eval_mod = _load_script_module("scripts/model-manager/eval_vi2en.py", "eval_vi2en")
    eval_mod.set_seed(seed)

    gpu_name, hourly_usd = _detect_runtime_gpu_and_rate()
    device = "cuda"
    dtype = torch.bfloat16

    print(
        f"[eval_ref_baseline] Loading {whisper_model_id} + {envit5_model_id} on {gpu_name}...",
        flush=True,
    )
    whisper_processor = WhisperProcessor.from_pretrained(whisper_model_id)
    whisper_model = (
        WhisperForConditionalGeneration.from_pretrained(
            whisper_model_id, torch_dtype=dtype
        )
        .to(device)
        .eval()
    )
    try:
        mt_tokenizer = AutoTokenizer.from_pretrained(envit5_model_id)
    except TypeError:
        mt_tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=hf_hub_download(envit5_model_id, "tokenizer.json"),
            eos_token="</s>",
            unk_token="<unk>",
            pad_token="<pad>",
        )
    mt_model = (
        AutoModelForSeq2SeqLM.from_pretrained(envit5_model_id, torch_dtype=dtype)
        .to(device)
        .eval()
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    split_results: dict[str, Any] = {}
    val_rows_cached: list[dict[str, Any]] = []

    for split in splits:
        rows, dataset_stats = eval_mod.load_eval_rows(
            cache_dir, split, limit=-1, fleurs_cache_dir=cache_dir
        )
        if split == "validation":
            val_rows_cached = rows

        waveforms: list[np.ndarray] = []
        durations: list[float] = []
        moonshine_frames: list[int] = []
        vi_refs: list[str] = []
        en_refs: list[str] = []
        sample_ids: list[int] = []
        for r in rows:
            wav = eval_mod._extract_waveform(r["audio"])
            waveforms.append(wav)
            durations.append(len(wav) / 16000.0)
            moonshine_frames.append(eval_mod.compute_moonshine_num_frames(len(wav)))
            vi_refs.append(str(r.get("vietnamese") or "").strip())
            en_refs.append(str(r.get("english") or "").strip())
            sample_ids.append(int(r.get("id", -1)))

        # 1. Batched Whisper ASR
        vi_hyps: list[str] = []
        asr_timed_times: list[float] = []
        asr_batch_starts = list(range(0, len(waveforms), asr_batch_size))
        asr_warmup = 1 if len(asr_batch_starts) > 1 else 0
        t_asr_total0 = time.monotonic()
        for b_idx, start in enumerate(asr_batch_starts):
            batch_wavs = waveforms[start : start + asr_batch_size]
            eval_mod._sync_device(device)
            t0 = time.perf_counter()
            batch_vi = _transcribe_whisper_batch(
                batch_wavs,
                processor=whisper_processor,
                whisper_model=whisper_model,
                device=device,
                dtype=dtype,
                language="vi",
            )
            eval_mod._sync_device(device)
            dt = time.perf_counter() - t0
            vi_hyps.extend(batch_vi)
            if b_idx >= asr_warmup:
                per_item = dt / len(batch_wavs)
                asr_timed_times.extend([per_item] * len(batch_wavs))
        asr_elapsed = time.monotonic() - t_asr_total0

        # 2. Batched EnviT5 translation
        en_hyps: list[str] = []
        en_pred_lens: list[int] = []
        en_ref_lens: list[int] = [
            len(mt_tokenizer.encode(ref, add_special_tokens=False)) for ref in en_refs
        ]
        mt_timed_times: list[float] = []
        mt_timed_tokens = 0
        mt_batch_starts = list(range(0, len(vi_hyps), mt_batch_size))
        mt_warmup = 1 if len(mt_batch_starts) > 1 else 0
        t_mt_total0 = time.monotonic()
        for b_idx, start in enumerate(mt_batch_starts):
            batch_src = [f"vi: {t}" for t in vi_hyps[start : start + mt_batch_size]]
            eval_mod._sync_device(device)
            t0 = time.perf_counter()
            tok_in = mt_tokenizer(
                batch_src,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)
            with torch.no_grad():
                mt_ids = mt_model.generate(**tok_in, max_new_tokens=256)
            decoded = mt_tokenizer.batch_decode(mt_ids, skip_special_tokens=True)
            cleaned = [strip_envit5_prefix(x) for x in decoded]
            eval_mod._sync_device(device)
            dt = time.perf_counter() - t0
            batch_lens = [
                len(mt_tokenizer.encode(c, add_special_tokens=False)) for c in cleaned
            ]
            en_hyps.extend(cleaned)
            en_pred_lens.extend(batch_lens)
            if b_idx >= mt_warmup:
                per_item = dt / len(batch_src)
                mt_timed_times.extend([per_item] * len(batch_src))
                mt_timed_tokens += sum(batch_lens)
        mt_elapsed = time.monotonic() - t_mt_total0

        # Combine post-warmup per-sample latencies on overlapping tail for batched tok/s.
        # Compute end-to-end batched throughput using total timed time across ASR + MT.
        timed_e2e_total_s = float(sum(asr_timed_times) + sum(mt_timed_times))
        # Scale by fraction of timed tokens vs total tokens when warmup sizes differ.
        total_tok = int(sum(en_pred_lens))
        e2e_batched_time = asr_elapsed + mt_elapsed
        batched_tok_s = (total_tok / e2e_batched_time) if e2e_batched_time > 0 else 0.0

        norm_vi_refs = [eval_mod.normalize_text(v) for v in vi_refs]
        norm_vi_hyps = [eval_mod.normalize_text(v) for v in vi_hyps]
        vi_wer_norm = float(jiwer.wer(norm_vi_refs, norm_vi_hyps))
        vi_wer_raw = float(jiwer.wer(vi_refs, vi_hyps))

        summary = eval_mod.compute_metrics(
            en_hyps,
            en_refs,
            pred_lengths=en_pred_lens,
            ref_lengths=en_ref_lens,
            cut_flags=[False] * len(en_hyps),
        )
        summary["tokens_per_sec"] = float(batched_tok_s)
        summary["asr_elapsed_sec"] = round(asr_elapsed, 2)
        summary["mt_elapsed_sec"] = round(mt_elapsed, 2)
        summary["e2e_elapsed_sec"] = round(e2e_batched_time, 2)
        summary["timed_e2e_post_warmup_sec"] = round(timed_e2e_total_s, 2)
        summary["vi_asr_wer_norm"] = vi_wer_norm
        summary["vi_asr_wer_raw"] = vi_wer_raw

        duration_buckets = eval_mod.compute_duration_bucket_metrics(
            en_hyps,
            en_refs,
            durations,
            moonshine_frames=moonshine_frames,
            pred_lengths=en_pred_lens,
            ref_lengths=en_ref_lens,
            cut_flags=[False] * len(en_hyps),
        )

        split_payload: dict[str, Any] = {
            "split": split,
            "num_samples": len(rows),
            "whisper_model_id": whisper_model_id,
            "envit5_model_id": envit5_model_id,
            "dataset_stats": dataset_stats,
            "summary": summary,
            "duration_buckets": duration_buckets,
            "details": {
                "ids": sample_ids,
                "audio_durations": durations,
                "moonshine_frames": moonshine_frames,
                "vi_refs": vi_refs,
                "vi_hyps": vi_hyps,
                "en_refs": en_refs,
                "en_hyps": en_hyps,
                "en_pred_lengths": en_pred_lens,
                "en_ref_lengths": en_ref_lens,
            },
        }
        if split == "validation":
            split_payload["first_20_samples"] = [
                {
                    "index": idx + 1,
                    "id": sample_ids[idx],
                    "duration_sec": round(durations[idx], 2),
                    "moonshine_frames": moonshine_frames[idx],
                    "vietnamese_ref": vi_refs[idx],
                    "vi_asr_hyp": vi_hyps[idx],
                    "english_ref": en_refs[idx],
                    "en_mt_hyp": en_hyps[idx],
                }
                for idx in range(min(20, len(rows)))
            ]
        _write_json_atomic(out_root / f"ref_baseline_{split}.json", split_payload)
        split_results[split] = {
            "num_samples": len(rows),
            "summary": summary,
            "duration_buckets": duration_buckets,
            **(
                {"first_20_samples": split_payload["first_20_samples"]}
                if split == "validation"
                else {}
            ),
        }
        print(
            f"[eval_ref_baseline] split={split} n={len(rows)}: "
            f"B4={summary['bleu-4']:.2f} (raw={summary['bleu-4-raw']:.2f}) "
            f"chrF++={summary['chrf++']:.2f} VI_WER(norm/raw)={vi_wer_norm:.3f}/{vi_wer_raw:.3f} "
            f"tok/s={batched_tok_s:.1f} ({e2e_batched_time:.1f}s)",
            flush=True,
        )

    # 3. Single-utterance (bs=1) warm 50-sample latency benchmark on validation
    bs1_rows = val_rows_cached[: min(len(val_rows_cached), int(bs1_limit))]
    bs1_total_times_ms: list[float] = []
    bs1_asr_times_ms: list[float] = []
    bs1_mt_times_ms: list[float] = []
    bs1_durs: list[float] = []
    for idx, r in enumerate(bs1_rows):
        wav = eval_mod._extract_waveform(r["audio"])
        dur = len(wav) / 16000.0
        eval_mod._sync_device(device)
        t0 = time.perf_counter()
        vi_txt = _transcribe_whisper_batch(
            [wav],
            processor=whisper_processor,
            whisper_model=whisper_model,
            device=device,
            dtype=dtype,
            language="vi",
        )[0]
        eval_mod._sync_device(device)
        t1 = time.perf_counter()
        tok_in = mt_tokenizer(
            [f"vi: {vi_txt}"],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)
        with torch.no_grad():
            mt_ids = mt_model.generate(**tok_in, max_new_tokens=256)
        _ = strip_envit5_prefix(
            mt_tokenizer.batch_decode(mt_ids, skip_special_tokens=True)[0]
        )
        eval_mod._sync_device(device)
        t2 = time.perf_counter()
        if idx >= int(bs1_warmup):
            bs1_asr_times_ms.append((t1 - t0) * 1000.0)
            bs1_mt_times_ms.append((t2 - t1) * 1000.0)
            bs1_total_times_ms.append((t2 - t0) * 1000.0)
            bs1_durs.append(dur)

    bs1_latency = {
        "num_samples": len(bs1_rows),
        "warmup_samples": int(bs1_warmup),
        "timed_samples": len(bs1_total_times_ms),
        "total_avg_ms": round(float(np.mean(bs1_total_times_ms)), 2),
        "total_p50_ms": round(float(np.percentile(bs1_total_times_ms, 50)), 2),
        "total_p95_ms": round(float(np.percentile(bs1_total_times_ms, 95)), 2),
        "asr_p50_ms": round(float(np.percentile(bs1_asr_times_ms, 50)), 2),
        "asr_p95_ms": round(float(np.percentile(bs1_asr_times_ms, 95)), 2),
        "mt_p50_ms": round(float(np.percentile(bs1_mt_times_ms, 50)), 2),
        "mt_p95_ms": round(float(np.percentile(bs1_mt_times_ms, 95)), 2),
        "rtf": round(
            float((sum(bs1_total_times_ms) / 1000.0) / max(1e-6, sum(bs1_durs))),
            4,
        ),
    }

    total_elapsed = time.monotonic() - t_start
    total_cost = (total_elapsed / 3600.0) * hourly_usd
    summary_payload = {
        "whisper_model_id": whisper_model_id,
        "envit5_model_id": envit5_model_id,
        "gpu": gpu_name,
        "hourly_usd": hourly_usd,
        "splits": split_results,
        "bs1_latency": bs1_latency,
        "elapsed_seconds": round(total_elapsed, 2),
        "estimated_cost_usd": round(total_cost, 4),
    }
    _write_json_atomic(out_root / "ref_baseline_whisper_envit5.json", summary_payload)
    volume.commit()
    print(
        f"[eval_ref_baseline] Done on {gpu_name} in {total_elapsed:.2f}s (${total_cost:.4f}) | "
        f"bs1 p50={bs1_latency['total_p50_ms']:.1f}ms p95={bs1_latency['total_p95_ms']:.1f}ms",
        flush=True,
    )
    return summary_payload


def _decode_waveform_16k(raw_audio: Any) -> Any:
    """Decode HF audio payload into a finite 16 kHz mono float32 waveform."""
    import io

    import miniaudio
    import numpy as np
    import soundfile as sf

    if isinstance(raw_audio, dict) and raw_audio.get("array") is not None:
        arr = np.asarray(raw_audio["array"], dtype=np.float32)
        sr = int(raw_audio.get("sampling_rate") or 16000)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
    elif isinstance(raw_audio, dict):
        raw_bytes = raw_audio.get("bytes")
        if (
            raw_bytes is None
            and raw_audio.get("path")
            and os.path.isfile(raw_audio["path"])
        ):
            with open(raw_audio["path"], "rb") as f:
                raw_bytes = f.read()
        if not raw_bytes:
            return None
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
        except Exception:  # noqa: BLE001
            decoded = miniaudio.decode(
                raw_bytes,
                output_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=1,
                sample_rate=16000,
            )
            arr = np.asarray(decoded.samples, dtype=np.float32)
            sr = 16000
    else:
        return None

    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    if sr != 16000:
        new_len = max(1, round(len(arr) * (16000.0 / float(sr))))
        indices = np.linspace(0, len(arr) - 1, new_len)
        arr = np.interp(indices, np.arange(len(arr)), arr).astype(np.float32)
    return arr.astype(np.float32, copy=False)


@app.function(
    image=image,
    gpu="L40S",
    timeout=2400,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def build_multidomain_data(
    output_dir: str = MULTIDOMAIN_DATA_DIR,
    fleurs_cache_dir: str = FLEURS_CACHE_DIR,
    target_rows: int = 60000,
    dev_rows_target: int = 1000,
    max_wall_minutes: float = 23.5,
    shard_size: int = 2048,
    moonshine_batch_size: int = 32,
    envit5_batch_size: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Probe Vietnamese ASR corpora and build a multi-domain EnviT5 SeqKD dataset on L40S.

    Args:
        output_dir: Destination directory on Modal Volume.
        fleurs_cache_dir: Directory containing FLEURS validation/test Parquet caches.
        target_rows: Maximum total accepted rows (dev + train).
        dev_rows_target: Stratified dev split size reserved from accepted rows.
        max_wall_minutes: Wall-clock guard before finalizing shards (keeps cost <= $0.95).
        shard_size: Maximum rows per train Parquet shard.
        moonshine_batch_size: Batch size for Moonshine 50 Hz embedding extraction.
        envit5_batch_size: Batch size for EnviT5 greedy bf16 translation.
        seed: Random seed for reproducible ordering.

    Returns:
        Summary dictionary matching ``stats.json`` saved on the Volume.
    """
    _ensure_remote_sys_path()
    volume.reload()
    t_start = time.monotonic()

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from datasets import (
        Audio,
        get_dataset_split_names,
        load_dataset,
        load_dataset_builder,
    )
    from huggingface_hub import hf_hub_download
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        MoonshineStreamingModel,
        PreTrainedTokenizerFast,
        Wav2Vec2FeatureExtractor,
    )

    from model.pruned_tokenizer import PrunedTokenizer

    eval_mod = _load_script_module("scripts/model-manager/eval_vi2en.py", "eval_vi2en")
    eval_mod.set_seed(seed)
    _configure_cuda_math(enable_tf32=True)

    hf_token = os.getenv("HF_TOKEN")
    out_root = Path(output_dir)
    train_dir = out_root / "train"
    dev_dir = out_root / "dev"
    if out_root.exists():
        shutil.rmtree(out_root)
    train_dir.mkdir(parents=True, exist_ok=True)
    dev_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build zero-leakage blocklist from FLEURS validation + test.
    fleurs_blocklist: set[str] = set()
    fleurs_counts: dict[str, int] = {}
    for split_name in ("validation", "test"):
        f_rows, _ = eval_mod.load_fleurs_vi2en_split(
            split_name, cache_dir=fleurs_cache_dir
        )
        fleurs_counts[split_name] = len(f_rows)
        for r in f_rows:
            norm_vi = eval_mod.normalize_text(str(r.get("vietnamese") or ""))
            if norm_vi:
                fleurs_blocklist.add(norm_vi)
    print(
        f"[build_multidomain_data] FLEURS blocklist ready: {len(fleurs_blocklist)} "
        f"unique normalized VI transcripts ({fleurs_counts}).",
        flush=True,
    )

    # 2. Probe HF candidate Vietnamese ASR corpora (never google/fleurs).
    candidate_repos = [
        "linhtran92/viet_bud500",
        "AILAB-VNUHCM/vivos",
        "doof-ferb/fpt_fosd",
        "doof-ferb/LSVSC",
        "thanhnew2001/VietSuperSpeech",
    ]
    probe_results: list[dict[str, Any]] = []
    active_sources: list[dict[str, Any]] = []
    text_col_candidates = (
        "transcription",
        "text",
        "sentence",
        "transcript",
        "normalized_text",
        "raw_transcription",
    )

    for repo_id in candidate_repos:
        info: dict[str, Any] = {
            "repo_id": repo_id,
            "available": False,
            "splits": [],
            "chosen_split": None,
            "num_rows_in_info": None,
            "audio_col": None,
            "text_col": None,
            "error": None,
        }
        try:
            splits = get_dataset_split_names(repo_id, token=hf_token)
            info["splits"] = list(splits)
            chosen_split = (
                "train"
                if "train" in splits
                else next(
                    (
                        s
                        for s in splits
                        if s.lower() not in ("test", "validation", "val", "dev")
                    ),
                    None,
                )
            )
            if chosen_split is None:
                raise RuntimeError(f"No suitable train split in {splits}")
            info["chosen_split"] = chosen_split

            try:
                builder = load_dataset_builder(repo_id, token=hf_token)
                split_info = builder.info.splits.get(chosen_split)
                if split_info is not None:
                    info["num_rows_in_info"] = int(split_info.num_examples)
            except Exception as exc:  # noqa: BLE001
                info["builder_warning"] = str(exc)

            ds = load_dataset(
                repo_id, split=chosen_split, streaming=True, token=hf_token
            )
            features = getattr(ds, "features", None) or {}
            audio_col = (
                "audio"
                if "audio" in features
                else next(
                    (k for k, v in features.items() if isinstance(v, Audio)), "audio"
                )
            )
            if audio_col in features:
                ds = ds.cast_column(audio_col, Audio(decode=False))
            ds = ds.shuffle(seed=seed, buffer_size=1000)

            ds_iter = iter(ds)
            first_row = next(ds_iter)
            text_col = next(
                (
                    c
                    for c in text_col_candidates
                    if c in first_row and isinstance(first_row[c], str)
                ),
                None,
            )
            if audio_col not in first_row or text_col is None:
                raise RuntimeError(
                    f"Missing audio/text col in keys={list(first_row.keys())}"
                )
            wav_test = _decode_waveform_16k(first_row[audio_col])
            if wav_test is None:
                raise RuntimeError("First sample audio decode returned None")

            info["available"] = True
            info["audio_col"] = audio_col
            info["text_col"] = text_col
            info["sample_keys"] = list(first_row.keys())

            def _chain_first(first_item, rest_iter):
                yield first_item
                yield from rest_iter

            active_sources.append(
                {
                    "repo_id": repo_id,
                    "split": chosen_split,
                    "audio_col": audio_col,
                    "text_col": text_col,
                    "iter": _chain_first(first_row, ds_iter),
                    "exhausted": False,
                    "raw_seen": 0,
                    "accepted": 0,
                    "dropped": {},
                }
            )
        except Exception as exc:  # noqa: BLE001
            info["error"] = f"{type(exc).__name__}: {exc}"
        probe_results.append(info)
        print(
            f"[build_multidomain_data] Probe {repo_id}: {json.dumps(info)}", flush=True
        )

    if not active_sources:
        raise RuntimeError(f"No Vietnamese ASR sources available: {probe_results}")

    # 3. Load Moonshine encoder, EnviT5 translator, and mmBERT PrunedTokenizer.
    device = "cuda"
    dtype = torch.bfloat16
    audio_model_id = "UsefulSensors/moonshine-streaming-medium"
    envit5_id = "VietAI/envit5-translation"
    tok_id = "aiai-laboratory/mmBERT-small-vien"

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(audio_model_id)
    moonshine_encoder = (
        MoonshineStreamingModel.from_pretrained(audio_model_id, torch_dtype=dtype)
        .encoder.to(device)
        .eval()
    )
    try:
        mt_tokenizer = AutoTokenizer.from_pretrained(envit5_id)
    except TypeError:
        mt_tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=hf_hub_download(envit5_id, "tokenizer.json"),
            eos_token="</s>",
            unk_token="<unk>",
            pad_token="<pad>",
        )
    mt_model = (
        AutoModelForSeq2SeqLM.from_pretrained(envit5_id, torch_dtype=dtype)
        .to(device)
        .eval()
    )
    pruned_tok = PrunedTokenizer.from_pretrained(tok_id)
    pruned_tok.padding_side = "right"

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("embedding_bytes", pa.binary()),
            ("shape", pa.list_(pa.int64())),
            ("audio_length", pa.int64()),
            ("en_input_ids", pa.list_(pa.int64())),
            ("en_token_count", pa.int64()),
            ("vi_text", pa.string()),
            ("vi_syllable_count", pa.int64()),
            ("en_text", pa.string()),
            ("source", pa.string()),
        ]
    )

    dev_rows: list[dict[str, Any]] = []
    train_buffer: list[dict[str, Any]] = []
    shard_idx = 0
    total_train_written = 0
    total_accepted = 0
    all_durations: list[float] = []
    all_vi_syls: list[int] = []
    all_en_toks: list[int] = []
    blocklist_hits = 0
    en_filter_drops: dict[str, int] = {}

    def _flush_train_shard() -> None:
        nonlocal shard_idx, total_train_written
        if not train_buffer:
            return
        shard_path = train_dir / f"shard_{shard_idx:05d}.parquet"
        table = pa.Table.from_pylist(train_buffer, schema=schema)
        pq.write_table(table, shard_path)
        total_train_written += len(train_buffer)
        print(
            f"[build_multidomain_data] Wrote {shard_path.name} ({len(train_buffer)} rows; "
            f"total_train={total_train_written}, total_dev={len(dev_rows)}, "
            f"elapsed={time.monotonic() - t_start:.1f}s)",
            flush=True,
        )
        train_buffer.clear()
        shard_idx += 1

    def _pull_source_batch(
        src_state: dict[str, Any], want: int
    ) -> list[dict[str, Any]]:
        nonlocal blocklist_hits
        collected: list[dict[str, Any]] = []
        max_raw_attempts = want * 8
        attempts = 0
        while len(collected) < want and attempts < max_raw_attempts:
            if (time.monotonic() - t_start) >= max_wall_minutes * 60.0:
                break
            try:
                raw_row = next(src_state["iter"])
            except StopIteration:
                src_state["exhausted"] = True
                break
            except Exception as exc:  # noqa: BLE001
                src_state["dropped"]["iter_error"] = (
                    src_state["dropped"].get("iter_error", 0) + 1
                )
                if src_state["dropped"]["iter_error"] > 200:
                    print(
                        f"[build_multidomain_data] Stopping {src_state['repo_id']} after iter errors: {exc}",
                        flush=True,
                    )
                    src_state["exhausted"] = True
                    break
                attempts += 1
                continue

            attempts += 1
            src_state["raw_seen"] += 1
            vi_text = str(raw_row.get(src_state["text_col"]) or "").strip()
            if not vi_text:
                src_state["dropped"]["empty_vi"] = (
                    src_state["dropped"].get("empty_vi", 0) + 1
                )
                continue
            norm_vi = eval_mod.normalize_text(vi_text)
            if len(norm_vi) < 3:
                src_state["dropped"]["short_vi"] = (
                    src_state["dropped"].get("short_vi", 0) + 1
                )
                continue
            if norm_vi in fleurs_blocklist:
                src_state["dropped"]["fleurs_blocklist"] = (
                    src_state["dropped"].get("fleurs_blocklist", 0) + 1
                )
                blocklist_hits += 1
                continue
            vi_syl = eval_mod.count_vi_syllables(vi_text)
            if vi_syl < 3 or vi_syl > 120:
                src_state["dropped"]["syllable_range"] = (
                    src_state["dropped"].get("syllable_range", 0) + 1
                )
                continue

            wav = _decode_waveform_16k(raw_row.get(src_state["audio_col"]))
            if wav is None:
                src_state["dropped"]["audio_decode"] = (
                    src_state["dropped"].get("audio_decode", 0) + 1
                )
                continue
            dur = float(len(wav) / 16000.0)
            if dur < 1.5 or dur > 16.0:
                src_state["dropped"]["duration_range"] = (
                    src_state["dropped"].get("duration_range", 0) + 1
                )
                continue

            collected.append(
                {
                    "source": src_state["repo_id"],
                    "src_state": src_state,
                    "wav": wav,
                    "duration": dur,
                    "vi_text": vi_text,
                    "vi_syl": vi_syl,
                }
            )
        return collected

    def _process_gpu_batch(batch: list[dict[str, Any]]) -> None:
        nonlocal total_accepted
        if not batch:
            return
        # Sort by waveform length to minimize Moonshine padding overhead.
        batch.sort(key=lambda item: len(item["wav"]))

        # A. Moonshine 50 Hz embeddings (bf16 -> float16 bytes).
        embeddings_bytes_list: list[bytes] = []
        audio_lengths: list[int] = []
        for s_idx in range(0, len(batch), moonshine_batch_size):
            sub = batch[s_idx : s_idx + moonshine_batch_size]
            max_wav_len = max(len(x["wav"]) for x in sub)
            padded_len = ((max_wav_len + 79) // 80) * 80
            audio_values = torch.zeros(
                len(sub), padded_len, device=device, dtype=torch.float32
            )
            audio_mask = torch.zeros(
                len(sub), padded_len, device=device, dtype=torch.long
            )
            for row_i, item in enumerate(sub):
                fe_out = feature_extractor(
                    item["wav"], sampling_rate=16000, return_tensors="pt"
                )
                raw_val = fe_out.input_values.to(device=device)[0]
                audio_values[row_i, : raw_val.size(0)] = raw_val
                audio_mask[row_i, : raw_val.size(0)] = 1

            with torch.no_grad():
                enc_out = moonshine_encoder(
                    audio_values.to(dtype=dtype), attention_mask=audio_mask
                ).last_hidden_state

            for row_i, item in enumerate(sub):
                n_frames = eval_mod.compute_moonshine_num_frames(len(item["wav"]))
                n_frames = min(n_frames, int(enc_out.size(1)))
                emb_np = (
                    enc_out[row_i, :n_frames]
                    .detach()
                    .to(dtype=torch.float16)
                    .cpu()
                    .numpy()
                )
                embeddings_bytes_list.append(emb_np.tobytes())
                audio_lengths.append(int(emb_np.shape[0]))

        # B. EnviT5 batched greedy translation.
        en_texts: list[str] = []
        for s_idx in range(0, len(batch), envit5_batch_size):
            sub = batch[s_idx : s_idx + envit5_batch_size]
            prompts = [
                f"vi: {item['vi_text'].lower() if item['vi_text'].isupper() else item['vi_text']}"
                for item in sub
            ]
            enc = mt_tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                gen_ids = mt_model.generate(
                    **enc, num_beams=1, do_sample=False, max_new_tokens=96
                )
            decoded = mt_tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            en_texts.extend(strip_envit5_prefix(t) for t in decoded)

        # C. Quality filter, PrunedTokenizer encoding, and stratified dev/train split.
        for item, emb_bytes, n_frames, en_txt in zip(
            batch, embeddings_bytes_list, audio_lengths, en_texts, strict=True
        ):
            if n_frames <= 0 or not en_txt:
                en_filter_drops["empty_en"] = en_filter_drops.get("empty_en", 0) + 1
                continue
            if eval_mod.has_non_latin_char(en_txt):
                en_filter_drops["non_latin"] = en_filter_drops.get("non_latin", 0) + 1
                continue
            if eval_mod.has_repeated_ngram(en_txt, n=4):
                en_filter_drops["repeat_4gram"] = (
                    en_filter_drops.get("repeat_4gram", 0) + 1
                )
                continue

            en_ids = [
                int(x) for x in pruned_tok.encode(en_txt, add_special_tokens=False)
            ]
            n_toks = len(en_ids)
            vi_syl = int(item["vi_syl"])
            if (
                n_toks == 0
                or n_toks > 189
                or n_toks < max(1, int(0.15 * vi_syl))
                or n_toks > max(180, int(4.0 * vi_syl))
            ):
                en_filter_drops["len_ratio_or_empty"] = (
                    en_filter_drops.get("len_ratio_or_empty", 0) + 1
                )
                continue

            src_state = item["src_state"]
            src_idx = src_state["accepted"]
            src_state["accepted"] += 1
            total_accepted += 1
            all_durations.append(float(item["duration"]))
            all_vi_syls.append(vi_syl)
            all_en_toks.append(n_toks)

            row_dict = {
                "id": f"{item['source']}#{src_idx}",
                "embedding_bytes": emb_bytes,
                "shape": [int(n_frames), 768],
                "audio_length": int(n_frames),
                "en_input_ids": en_ids,
                "en_token_count": int(n_toks),
                "vi_text": item["vi_text"],
                "vi_syllable_count": vi_syl,
                "en_text": en_txt,
                "source": item["source"],
            }
            if len(dev_rows) < dev_rows_target and (total_accepted % 55 == 0):
                dev_rows.append(row_dict)
            else:
                train_buffer.append(row_dict)
                if len(train_buffer) >= shard_size:
                    _flush_train_shard()

    # 4. Round-robin pull & process until target_rows or time budget reached.
    per_source_pull = 128
    while total_accepted < target_rows:
        if (time.monotonic() - t_start) >= max_wall_minutes * 60.0:
            print(
                f"[build_multidomain_data] Reached wall-clock guard ({max_wall_minutes} min); "
                f"finalizing {total_accepted} accepted rows.",
                flush=True,
            )
            break
        live = [s for s in active_sources if not s["exhausted"]]
        if not live:
            break
        gpu_batch: list[dict[str, Any]] = []
        for src_state in live:
            if total_accepted + len(gpu_batch) >= target_rows:
                break
            want = min(per_source_pull, target_rows - total_accepted - len(gpu_batch))
            if want <= 0:
                break
            gpu_batch.extend(_pull_source_batch(src_state, want))
        if not gpu_batch:
            if all(s["exhausted"] for s in active_sources):
                break
            continue
        _process_gpu_batch(gpu_batch)

    # Top up dev_rows cleanly if modulo sampling ended slightly under dev_rows_target.
    while len(dev_rows) < dev_rows_target and train_buffer:
        dev_rows.append(train_buffer.pop())
    _flush_train_shard()

    if dev_rows:
        dev_table = pa.Table.from_pylist(dev_rows, schema=schema)
        pq.write_table(dev_table, dev_dir / "shard_00000.parquet")

    # 5. Double-check zero FLEURS overlap across all written shards.
    overlap_count = 0
    for pq_file in list(train_dir.glob("*.parquet")) + list(dev_dir.glob("*.parquet")):
        vi_col = pq.read_table(pq_file, columns=["vi_text"])["vi_text"].to_pylist()
        for txt in vi_col:
            if eval_mod.normalize_text(str(txt)) in fleurs_blocklist:
                overlap_count += 1
    if overlap_count != 0:
        raise RuntimeError(
            f"FLEURS leakage verification failed: overlap_count={overlap_count}"
        )

    gpu_name, hourly_usd = _detect_runtime_gpu_and_rate()
    elapsed_sec = time.monotonic() - t_start
    est_cost_usd = (elapsed_sec / 3600.0) * hourly_usd

    dur_arr = (
        np.asarray(all_durations, dtype=np.float64) if all_durations else np.zeros(1)
    )
    vi_arr = np.asarray(all_vi_syls, dtype=np.float64) if all_vi_syls else np.zeros(1)
    en_arr = np.asarray(all_en_toks, dtype=np.float64) if all_en_toks else np.zeros(1)

    metadata_payload = {
        "save_dtype": "float16",
        "audio_encoder": audio_model_id,
        "translator": envit5_id,
        "tokenizer": tok_id,
        "total_rows": total_accepted,
        "train_rows": total_train_written,
        "dev_rows": len(dev_rows),
        "num_train_shards": shard_idx,
    }
    _write_json_atomic(out_root / "metadata.json", metadata_payload)

    stats_payload = {
        "output_dir": output_dir,
        "gpu": gpu_name,
        "hourly_usd": hourly_usd,
        "elapsed_seconds": round(elapsed_sec, 2),
        "estimated_cost_usd": round(est_cost_usd, 4),
        "fleurs_blocklist_size": len(fleurs_blocklist),
        "fleurs_blocklist_hits_dropped": blocklist_hits,
        "fleurs_verified_overlap": overlap_count,
        "probe_results": probe_results,
        "sources": [
            {
                "repo_id": s["repo_id"],
                "split": s["split"],
                "raw_seen": s["raw_seen"],
                "accepted": s["accepted"],
                "exhausted": s["exhausted"],
                "dropped": s["dropped"],
            }
            for s in active_sources
        ],
        "en_filter_drops": en_filter_drops,
        "total_accepted": total_accepted,
        "train_rows": total_train_written,
        "dev_rows": len(dev_rows),
        "num_train_shards": shard_idx,
        "duration_sec": {
            "min": round(float(np.min(dur_arr)), 3),
            "mean": round(float(np.mean(dur_arr)), 3),
            "p50": round(float(np.percentile(dur_arr, 50)), 3),
            "p95": round(float(np.percentile(dur_arr, 95)), 3),
            "max": round(float(np.max(dur_arr)), 3),
        },
        "vi_syllable_count": {
            "mean": round(float(np.mean(vi_arr)), 2),
            "p50": round(float(np.percentile(vi_arr, 50)), 2),
            "p95": round(float(np.percentile(vi_arr, 95)), 2),
            "max": int(np.max(vi_arr)),
        },
        "en_token_count": {
            "mean": round(float(np.mean(en_arr)), 2),
            "p50": round(float(np.percentile(en_arr, 50)), 2),
            "p95": round(float(np.percentile(en_arr, 95)), 2),
            "max": int(np.max(en_arr)),
        },
    }
    _write_json_atomic(out_root / "stats.json", stats_payload)
    volume.commit()
    print(
        f"[build_multidomain_data] Done:\n{json.dumps(stats_payload, indent=2)}",
        flush=True,
    )
    return stats_payload


def _load_raw_state_dict(ckpt_dir: str | Path) -> dict[str, Any]:
    """Load raw ``pytorch_model.bin`` or ``model.safetensors`` from a local checkpoint."""
    import torch

    ckpt_path = Path(ckpt_dir)
    st_path = ckpt_path / "model.safetensors"
    if st_path.is_file():
        from safetensors.torch import load_file

        return load_file(str(st_path), device="cpu")
    bin_path = ckpt_path / "pytorch_model.bin"
    if bin_path.is_file():
        return torch.load(str(bin_path), map_location="cpu", weights_only=True)
    raise FileNotFoundError(
        f"No model.safetensors or pytorch_model.bin found in '{ckpt_dir}'."
    )


def _verify_saved_checkpoint_generator_matches(
    saved_ckpt_dir: str | Path,
    base_ckpt_dir: str | Path,
) -> dict[str, Any]:
    """Verify saved combined checkpoint retains byte-identical generator weights."""
    import hashlib

    import torch

    base_sd = _load_raw_state_dict(base_ckpt_dir)
    saved_sd = _load_raw_state_dict(saved_ckpt_dir)

    def _sig(t: torch.Tensor) -> str:
        raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    checked = 0
    for key, base_val in base_sd.items():
        if key not in saved_sd:
            raise RuntimeError(f"Saved checkpoint missing generator key '{key}'.")
        if _sig(base_val) != _sig(saved_sd[key]):
            raise RuntimeError(
                f"Saved checkpoint modified frozen generator tensor '{key}'."
            )
        checked += 1

    extra_gen = [
        k
        for k in saved_sd
        if k not in base_sd and not k.startswith("syllable_length_predictor.")
    ]
    if extra_gen:
        raise RuntimeError(
            f"Saved checkpoint contains unexpected non-predictor keys: {extra_gen[:5]}"
        )
    return {"verified": True, "generator_keys_checked": checked}


def _push_length_checkpoint_to_hub(
    *,
    best_ckpt: str,
    hub_model_id: str,
    ckpt_root: Path,
) -> str | None:
    """Push calibrated length-stage checkpoint and root artifacts to HF Hub."""
    token = os.getenv("HF_TOKEN")
    if not token:
        return None
    push_mod = _load_script_module(
        "scripts/model-manager/push_checkpoint.py", "push_checkpoint"
    )
    push_mod.push_checkpoint_to_hub(
        repo_id=hub_model_id,
        checkpoint_dir=os.path.normpath(best_ckpt),
        repo_type="model",
        token=token,
    )
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    for root_file in (
        "config.json",
        "model_args.json",
        "length_calibration.json",
        "pytorch_model.bin",
        "model.safetensors",
        "vocab_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        for candidate_dir in (Path(best_ckpt), ckpt_root):
            candidate = candidate_dir / root_file
            if candidate.is_file():
                api.upload_file(
                    path_or_fileobj=str(candidate),
                    path_in_repo=root_file,
                    repo_id=hub_model_id,
                    repo_type="model",
                    commit_message=f"Upload {root_file} to repository root",
                )
                break
    return hub_model_id


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=_resolve_training_secrets(),
)
def train_length(
    config: str = "configs/vi2en_mmbert_length.json",
    smoke: bool = False,
    resume: bool = False,
    finetune_from_model: str | None = None,
    max_steps: int | None = None,
    eval_steps: int | None = None,
    save_steps: int | None = None,
    per_device_train_batch_size: int | None = None,
    per_device_eval_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    learning_rate: float | None = None,
    warmup_steps: float | None = None,
    lr_scheduler_type: str | None = None,
    dev_eval_samples: int | None = None,
    audio_pad_multiple: int | None = None,
    text_pad_multiple: int | None = None,
    run_name: str | None = None,
    calibrate: bool | None = None,
    coverage_target: float = 0.97,
    push_best: bool | None = None,
    hub_model_id: str | None = None,
) -> dict[str, Any]:
    """Train ``SyllableLengthPredictor`` on frozen generator weights on 1x GPU."""
    _ensure_remote_sys_path()
    volume.reload()
    t_start = time.monotonic()

    import torch
    import transformers
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint

    from data.dd_data import (
        DiscreteDiffusionDataArguments,
        DiscreteDiffusionDataCollator,
    )
    from data.vi2en_mmbert import StreamingVi2EnMmBertDataset
    from dd_generator import (
        DiscreteDiffusionGenerator,
        DiscreteDiffusionGeneratorArguments,
    )
    from model.dd_model import DiscreteDiffusionModelArguments
    from model.syllable_length_predictor import (
        snapshot_generator_checksums,
        verify_generator_unchanged,
        verify_length_stage_wiring,
    )
    from trainer.dd_trainer import (
        DiscreteDiffusionTrainingArguments,
        SyllableLengthTrainer,
        compute_length_metrics,
    )
    from utils import argument_filter, load_model_tokenizer

    _configure_cuda_math(enable_tf32=True)
    torch.cuda.reset_peak_memory_stats()

    full_root = Path(FULL_DATA_DIR)
    if (
        not (full_root / "metadata.json").is_file()
        or not (full_root / "data" / "dev").is_dir()
    ):
        raise FileNotFoundError(
            f"Staged dataset missing at '{FULL_DATA_DIR}'. Expected pre-staged train/dev/validation splits."
        )

    config_path = _resolve_config_path(config)
    parser = transformers.HfArgumentParser(
        (
            DiscreteDiffusionDataArguments,
            DiscreteDiffusionModelArguments,
            DiscreteDiffusionTrainingArguments,
            DiscreteDiffusionGeneratorArguments,
        )
    )
    data_args, model_args, train_args, gen_args = parser.parse_json_file(
        json_file=config_path, allow_extra_keys=True
    )

    run_base_name = (
        run_name
        or getattr(train_args, "run_name", None)
        or "vi2en_mmbert_pilot_10k_length"
    )
    run_suffix = "_smoke" if smoke and not run_base_name.endswith("_smoke") else ""
    run_id = f"{run_base_name}{run_suffix}"
    train_args.run_name = run_id

    ckpt_root = Path(f"{VOLUME_MOUNT_PATH}/checkpoints/{run_id}")
    log_root = Path(f"{VOLUME_MOUNT_PATH}/logs/{run_id}")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = log_root / "metrics.jsonl"

    if not resume:
        # Ensure stale config.json/checkpoints do not interfere on fresh runs.
        for old_file in ("config.json", "length_calibration.json", "pytorch_model.bin"):
            stale = ckpt_root / old_file
            if stale.is_file():
                stale.unlink()

    train_args.output_dir = str(ckpt_root)
    train_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"
    model_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"
    data_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"
    data_args.precomputed_data_dir = FULL_DATA_DIR

    train_args.length_training_stage = True
    train_args.length_coverage_target = float(coverage_target)
    train_args.bf16 = True
    train_args.bf16_full_eval = True
    train_args.optim = "adamw_torch_fused"
    train_args.dataloader_num_workers = max(4, int(train_args.dataloader_num_workers))
    train_args.dataloader_pin_memory = True
    train_args.dataloader_prefetch_factor = 4
    train_args.dataloader_persistent_workers = True
    train_args.remove_unused_columns = False
    train_args.push_to_hub = False

    if per_device_train_batch_size is not None:
        train_args.per_device_train_batch_size = int(per_device_train_batch_size)
    if per_device_eval_batch_size is not None:
        train_args.per_device_eval_batch_size = int(per_device_eval_batch_size)
    if gradient_accumulation_steps is not None:
        train_args.gradient_accumulation_steps = int(gradient_accumulation_steps)
    if learning_rate is not None:
        train_args.learning_rate = float(learning_rate)
    if warmup_steps is not None:
        train_args.warmup_steps = (
            float(warmup_steps) if warmup_steps < 1.0 else int(warmup_steps)
        )
    if lr_scheduler_type is not None:
        train_args.lr_scheduler_type = lr_scheduler_type
    if audio_pad_multiple is not None:
        data_args.audio_pad_multiple = int(audio_pad_multiple)
    if text_pad_multiple is not None:
        data_args.text_pad_multiple = int(text_pad_multiple)

    if smoke:
        train_args.max_steps = int(max_steps) if max_steps is not None else 500
        train_args.eval_strategy = "steps"
        train_args.eval_steps = int(eval_steps) if eval_steps is not None else 100
        train_args.save_strategy = "steps"
        train_args.save_steps = int(save_steps) if save_steps is not None else 250
        train_args.logging_steps = 25
        train_args.load_best_model_at_end = False
        periodic_dev_cap = (
            int(dev_eval_samples) if dev_eval_samples is not None else 500
        )
    else:
        if max_steps is not None:
            train_args.max_steps = int(max_steps)
        if eval_steps is not None:
            train_args.eval_steps = int(eval_steps)
        if save_steps is not None:
            train_args.save_steps = int(save_steps)
        periodic_dev_cap = (
            int(dev_eval_samples) if dev_eval_samples is not None else 1000
        )

    data_args.streaming_length_grouping = True
    data_args.length_group_batch_size = train_args.per_device_train_batch_size
    data_args.length_group_pool_batches = 16
    data_args.dev_streaming_size = periodic_dev_cap

    base_generator_ckpt = (
        finetune_from_model
        or getattr(train_args, "finetune_from_model", None)
        or f"{VOLUME_MOUNT_PATH}/checkpoints/vi2en_mmbert_pilot_10k/checkpoint-8000"
    )
    train_args.finetune_from_model = base_generator_ckpt

    model_args.dataset_type = data_args.dataset_type
    model_args.audio_encoder_name = data_args.audio_encoder_name
    model_args.train_length = False
    model_args.load_audio_encoder = False
    model_args.audio_hidden_size = int(
        getattr(model_args, "audio_hidden_size", 768) or 768
    )
    model_args.skip_legacy_length_head = True
    model_args.length_mode = "syllable"
    model_args.infer_buffer_ratio = getattr(gen_args, "infer_buffer_ratio", 0.1)
    model_args.infer_buffer_min = getattr(gen_args, "infer_buffer_min", 2)

    model, tokenizer = load_model_tokenizer(model_args, do_train=True)
    base_state_dict = _load_raw_state_dict(base_generator_ckpt)
    if hasattr(model, "backbone_adapter") and model.backbone_adapter is not None:
        model.backbone_adapter.fix_tied_weights_in_state_dict(
            base_state_dict, prefix="model."
        )
    incompatible = model.load_state_dict(base_state_dict, strict=False)
    if hasattr(model, "backbone_adapter") and model.backbone_adapter is not None:
        model.backbone_adapter.tie_weights()

    model.configure_length_training(True)
    wiring = verify_length_stage_wiring(model, incompatible_keys=incompatible)
    gen_checksums = snapshot_generator_checksums(model)
    print(
        f"[{run_id}] Length-stage wiring verified against '{base_generator_ckpt}': "
        f"{json.dumps(wiring)}",
        flush=True,
    )

    report_to = _resolve_wandb_setting(train_args.report_to, run_id)
    train_args.report_to = [report_to] if report_to != "none" else []

    train_set, _, _ = StreamingVi2EnMmBertDataset.load_data(
        data_args,
        tokenizer,
        train=True,
        valid=False,
        test=False,
        model_args=model_args,
    )
    dev_eval_set = StreamingVi2EnMmBertDataset.load_dev_data(
        data_args, tokenizer, model_args=model_args
    )
    if dev_eval_set is None:
        raise RuntimeError(f"Failed to load data/dev from '{FULL_DATA_DIR}'.")

    collator = DiscreteDiffusionDataCollator(
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
        pad_id=tokenizer.pad_token_id,
        audio_pad_multiple=int(getattr(data_args, "audio_pad_multiple", 1)),
        text_pad_multiple=int(getattr(data_args, "text_pad_multiple", 1)),
    )
    generator = DiscreteDiffusionGenerator(gen_args, tokenizer=tokenizer)

    loss_history: list[dict[str, Any]] = []
    eff_batch = int(train_args.per_device_train_batch_size) * int(
        train_args.gradient_accumulation_steps
    )
    perf_state = {
        "step_t0": None,
        "interval_train_s": 0.0,
        "interval_steps": 0,
        "total_train_s": 0.0,
        "total_steps": 0,
    }

    class _LengthPersistenceCallback(TrainerCallback):
        """Log step metrics, throughput, and commit checkpoints to Volume."""

        def on_step_begin(self, args, state, control, **_kwargs):
            perf_state["step_t0"] = time.perf_counter()

        def on_step_end(self, args, state, control, **_kwargs):
            if perf_state["step_t0"] is not None:
                dt = time.perf_counter() - perf_state["step_t0"]
                perf_state["interval_train_s"] += dt
                perf_state["interval_steps"] += 1
                perf_state["total_train_s"] += dt
                perf_state["total_steps"] += 1
                perf_state["step_t0"] = None

        def on_log(self, args, state, state_logs=None, logs=None, **_kwargs):
            payload_logs = logs if logs is not None else state_logs
            if payload_logs is None:
                return
            entry: dict[str, Any] = {
                "step": int(state.global_step),
                "elapsed_s": round(time.monotonic() - t_start, 2),
                **payload_logs,
            }
            if perf_state["interval_steps"] > 0 and "loss" in payload_logs:
                mean_step_s = (
                    perf_state["interval_train_s"] / perf_state["interval_steps"]
                )
                entry["ms_per_step"] = round(mean_step_s * 1000.0, 2)
                entry["samples_per_sec"] = round(eff_batch / max(1e-6, mean_step_s), 2)
                perf_state["interval_train_s"] = 0.0
                perf_state["interval_steps"] = 0
            loss_history.append(entry)
            _append_jsonl(metrics_jsonl, entry)
            print(f"[{run_id}] {json.dumps(entry)}", flush=True)
            import math

            for key in ("loss", "grad_norm", "eval_loss"):
                if key in payload_logs and not math.isfinite(float(payload_logs[key])):
                    raise RuntimeError(
                        f"Non-finite {key}={payload_logs[key]} detected at step {state.global_step}"
                    )

        def on_save(self, args, state, control, **_kwargs):
            volume.commit()

        def on_evaluate(self, args, state, control, metrics=None, **_kwargs):
            if metrics is not None:
                _append_jsonl(
                    metrics_jsonl, {"step": int(state.global_step), **metrics}
                )
            volume.commit()

    trainer = SyllableLengthTrainer(
        model=model,
        args=train_args,
        train_dataset=train_set,
        eval_dataset=dev_eval_set,
        generator=generator,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=compute_length_metrics,
        callbacks=[_LengthPersistenceCallback()],
    )

    tokenizer.save_pretrained(train_args.output_dir)
    _write_json_atomic(
        ckpt_root / "args.json",
        {
            "data": argument_filter(data_args.__dict__),
            "generator": argument_filter(gen_args.__dict__),
            "model": argument_filter(model_args.__dict__),
            "train": argument_filter(train_args.__dict__),
        },
    )

    resume_ckpt = None
    if resume and ckpt_root.exists():
        resume_ckpt = get_last_checkpoint(str(ckpt_root))
        if resume_ckpt:
            print(f"[{run_id}] Resuming from checkpoint: {resume_ckpt}", flush=True)

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    mem_check = verify_generator_unchanged(model, gen_checksums)
    print(f"[{run_id}] In-memory generator checksum check: {mem_check}", flush=True)

    should_calibrate = (not smoke) if calibrate is None else bool(calibrate)
    calibration_result: dict[str, Any] | None = None

    # Full dev evaluation/calibration without sample cap.
    data_args.dev_streaming_size = None
    full_dev_set = StreamingVi2EnMmBertDataset.load_dev_data(
        data_args, tokenizer, model_args=model_args
    )
    if should_calibrate and full_dev_set is not None:
        calibration_result = trainer.calibrate_buffer(
            full_dev_set,
            coverage_target=coverage_target,
            save_checkpoint=True,
        )
    else:
        trainer.save_model(str(ckpt_root))

    best_ckpt = trainer.state.best_model_checkpoint or str(ckpt_root)
    disk_check_best = _verify_saved_checkpoint_generator_matches(
        best_ckpt, base_generator_ckpt
    )
    disk_check_root = _verify_saved_checkpoint_generator_matches(
        ckpt_root, base_generator_ckpt
    )
    print(
        f"[{run_id}] Saved checkpoint generator verification: best={disk_check_best}, root={disk_check_root}",
        flush=True,
    )

    # Full dev (7,528 rows) and full validation (10,261 rows) length metrics.
    dev_full_metrics = (
        trainer.evaluate_length_split(full_dev_set) if full_dev_set is not None else {}
    )
    data_args.val_streaming_size = 100000
    _, full_val_set, _ = StreamingVi2EnMmBertDataset.load_data(
        data_args,
        tokenizer,
        train=False,
        valid=True,
        test=False,
        model_args=model_args,
    )
    val_full_metrics = (
        trainer.evaluate_length_split(full_val_set) if full_val_set is not None else {}
    )
    print(
        f"[{run_id}] Full dev metrics: {json.dumps(dev_full_metrics)}",
        flush=True,
    )
    print(
        f"[{run_id}] Full validation metrics: {json.dumps(val_full_metrics)}",
        flush=True,
    )

    should_push = (not smoke) if push_best is None else bool(push_best)
    target_hub_id = (
        hub_model_id
        or getattr(train_args, "hub_model_id", None)
        or "aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot-length"
    )
    pushed_repo = None
    if should_push:
        pushed_repo = _push_length_checkpoint_to_hub(
            best_ckpt=best_ckpt,
            hub_model_id=target_hub_id,
            ckpt_root=ckpt_root,
        )

    gpu_name, hourly_usd = _detect_runtime_gpu_and_rate()
    elapsed_sec = time.monotonic() - t_start
    est_cost_usd = (elapsed_sec / 3600.0) * hourly_usd
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    mean_step_s = perf_state["total_train_s"] / max(1, perf_state["total_steps"])

    summary = {
        "run_id": run_id,
        "gpu": gpu_name,
        "hourly_usd": hourly_usd,
        "smoke": smoke,
        "base_generator_checkpoint": base_generator_ckpt,
        "wiring": wiring,
        "generator_in_memory_check": mem_check,
        "generator_disk_check_best": disk_check_best,
        "generator_disk_check_root": disk_check_root,
        "final_step": int(trainer.state.global_step),
        "train_loss": float(train_result.training_loss),
        "mean_ms_per_step": round(mean_step_s * 1000.0, 2),
        "mean_samples_per_sec": round(eff_batch / max(1e-6, mean_step_s), 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "best_checkpoint": best_ckpt,
        "calibration": calibration_result,
        "dev_full_metrics": dev_full_metrics,
        "validation_full_metrics": val_full_metrics,
        "pushed_repo": pushed_repo,
        "loss_history": loss_history,
        "elapsed_seconds": round(elapsed_sec, 2),
        "estimated_cost_usd": round(est_cost_usd, 4),
    }
    _write_json_atomic(log_root / "run_summary.json", summary)
    volume.commit()
    print(f"[{run_id}] Summary:\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.function(
    image=image,
    gpu="H100",
    timeout=1800,
    volumes={VOLUME_MOUNT_PATH: volume},
    secrets=[hf_secret],
)
def calibrate_length(
    checkpoint_dir: str = f"{VOLUME_MOUNT_PATH}/checkpoints/vi2en_mmbert_pilot_10k_length",
    base_generator_checkpoint: str = f"{VOLUME_MOUNT_PATH}/checkpoints/vi2en_mmbert_pilot_10k/checkpoint-8000",
    config: str = "configs/vi2en_mmbert_length.json",
    coverage_target: float = 0.97,
    per_device_eval_batch_size: int = 128,
    push_best: bool = False,
    hub_model_id: str = "aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot-length",
) -> dict[str, Any]:
    """Calibrate dev buffer for a trained length-stage checkpoint and evaluate splits."""
    _ensure_remote_sys_path()
    volume.reload()
    t_start = time.monotonic()

    import transformers
    from transformers.trainer_utils import get_last_checkpoint

    from data.dd_data import (
        DiscreteDiffusionDataArguments,
        DiscreteDiffusionDataCollator,
    )
    from data.vi2en_mmbert import StreamingVi2EnMmBertDataset
    from dd_generator import (
        DiscreteDiffusionGenerator,
        DiscreteDiffusionGeneratorArguments,
    )
    from model.dd_model import DiscreteDiffusionModelArguments
    from model.syllable_length_predictor import verify_length_stage_wiring
    from trainer.dd_trainer import (
        DiscreteDiffusionTrainingArguments,
        SyllableLengthTrainer,
        compute_length_metrics,
    )
    from utils import load_model_tokenizer

    _configure_cuda_math(enable_tf32=True)
    config_path = _resolve_config_path(config)
    parser = transformers.HfArgumentParser(
        (
            DiscreteDiffusionDataArguments,
            DiscreteDiffusionModelArguments,
            DiscreteDiffusionTrainingArguments,
            DiscreteDiffusionGeneratorArguments,
        )
    )
    data_args, model_args, train_args, gen_args = parser.parse_json_file(
        json_file=config_path, allow_extra_keys=True
    )

    ckpt_path = Path(checkpoint_dir)
    ckpt_root = (
        ckpt_path.parent if ckpt_path.name.startswith("checkpoint-") else ckpt_path
    )
    if (
        not (ckpt_path / "pytorch_model.bin").is_file()
        and not (ckpt_path / "model.safetensors").is_file()
    ):
        last_ckpt = get_last_checkpoint(str(ckpt_path))
        if last_ckpt is None:
            raise FileNotFoundError(f"No weights found under '{checkpoint_dir}'.")
        ckpt_path = Path(last_ckpt)

    data_args.precomputed_data_dir = FULL_DATA_DIR
    data_args.dev_streaming_size = None
    data_args.val_streaming_size = 100000
    data_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"
    model_args.cache_dir = f"{VOLUME_MOUNT_PATH}/hf_cache"
    model_args.dataset_type = data_args.dataset_type
    model_args.audio_encoder_name = data_args.audio_encoder_name
    model_args.train_length = False
    model_args.load_audio_encoder = False
    model_args.audio_hidden_size = 768
    model_args.skip_legacy_length_head = True
    model_args.length_mode = "syllable"

    train_args.output_dir = str(ckpt_root)
    train_args.length_training_stage = True
    train_args.length_coverage_target = float(coverage_target)
    train_args.per_device_eval_batch_size = int(per_device_eval_batch_size)
    train_args.bf16 = True
    train_args.bf16_full_eval = True
    train_args.dataloader_num_workers = 4
    train_args.dataloader_pin_memory = True
    train_args.report_to = []

    model, tokenizer = load_model_tokenizer(model_args, do_train=False)
    state_dict = _load_raw_state_dict(ckpt_path)
    if hasattr(model, "backbone_adapter") and model.backbone_adapter is not None:
        model.backbone_adapter.fix_tied_weights_in_state_dict(
            state_dict, prefix="model."
        )
    incompatible = model.load_state_dict(state_dict, strict=False)
    if hasattr(model, "backbone_adapter") and model.backbone_adapter is not None:
        model.backbone_adapter.tie_weights()
    model.configure_length_training(True)
    wiring = verify_length_stage_wiring(model, incompatible_keys=incompatible)

    disk_check = _verify_saved_checkpoint_generator_matches(
        ckpt_path, base_generator_checkpoint
    )

    dev_set = StreamingVi2EnMmBertDataset.load_dev_data(
        data_args, tokenizer, model_args=model_args
    )
    _, val_set, _ = StreamingVi2EnMmBertDataset.load_data(
        data_args,
        tokenizer,
        train=False,
        valid=True,
        test=False,
        model_args=model_args,
    )
    if dev_set is None or val_set is None:
        raise RuntimeError(f"Expected dev and validation splits in '{FULL_DATA_DIR}'.")

    collator = DiscreteDiffusionDataCollator(
        bos_id=tokenizer.bos_token_id,
        eos_id=tokenizer.eos_token_id,
        pad_id=tokenizer.pad_token_id,
        audio_pad_multiple=int(getattr(data_args, "audio_pad_multiple", 1)),
        text_pad_multiple=int(getattr(data_args, "text_pad_multiple", 1)),
    )
    generator = DiscreteDiffusionGenerator(gen_args, tokenizer=tokenizer)
    trainer = SyllableLengthTrainer(
        model=model,
        args=train_args,
        eval_dataset=dev_set,
        generator=generator,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=compute_length_metrics,
    )
    if ckpt_path != ckpt_root:
        trainer.state.best_model_checkpoint = str(ckpt_path)

    calibration = trainer.calibrate_buffer(
        dev_set, coverage_target=coverage_target, save_checkpoint=True
    )
    dev_metrics = trainer.evaluate_length_split(dev_set)
    val_metrics = trainer.evaluate_length_split(val_set)

    pushed_repo = None
    if push_best:
        pushed_repo = _push_length_checkpoint_to_hub(
            best_ckpt=str(ckpt_path),
            hub_model_id=hub_model_id,
            ckpt_root=ckpt_root,
        )

    gpu_name, hourly_usd = _detect_runtime_gpu_and_rate()
    elapsed_sec = time.monotonic() - t_start
    est_cost_usd = (elapsed_sec / 3600.0) * hourly_usd
    summary = {
        "checkpoint_dir": str(ckpt_path),
        "wiring": wiring,
        "generator_disk_check": disk_check,
        "calibration": calibration,
        "dev_full_metrics": dev_metrics,
        "validation_full_metrics": val_metrics,
        "pushed_repo": pushed_repo,
        "gpu": gpu_name,
        "elapsed_seconds": round(elapsed_sec, 2),
        "estimated_cost_usd": round(est_cost_usd, 4),
    }
    _write_json_atomic(
        Path(f"{VOLUME_MOUNT_PATH}/logs/length_calibration_summary.json"), summary
    )
    volume.commit()
    print(f"[calibrate_length] Summary:\n{json.dumps(summary, indent=2)}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    action: str = "train",
    gpu: str = "l40s",
    config: str = "configs/vi2en_mmbert_prefix.json",
    mode: str = "sweep",
    smoke: bool = False,
    resume: bool = True,
    max_steps: int | None = None,
    stop_after_steps: int | None = None,
    resume_from_checkpoint: str | None = None,
    finetune_from_model: str | None = None,
    checkpoint_dir: str = f"{VOLUME_MOUNT_PATH}/checkpoints/vi2en_mmbert_pilot_10k_length",
    per_device_train_batch_size: int | None = None,
    per_device_eval_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    learning_rate: float | None = None,
    audio_lr_multiplier: float | None = None,
    warmup_steps: float | None = None,
    lr_scheduler_type: str | None = None,
    audio_pad_multiple: int | None = None,
    text_pad_multiple: int | None = None,
    eval_steps: int | None = None,
    save_steps: int | None = None,
    val_samples: int | None = None,
    dev_eval_samples: int | None = None,
    run_name: str | None = None,
    use_torch_compile: bool = True,
    calibrate: bool | None = None,
    coverage_target: float = 0.97,
    push_best: bool | None = None,
    hub_model_id: str | None = None,
    max_runtime_hours: float | None = None,
    min_bleu_at_4k: float | None = None,
    warmup_steps_bench: int = 16,
    measure_steps: int = 16,
    effective_batch_size: int = 256,
    repo_id: str = "",
    output_json: str = f"{VOLUME_MOUNT_PATH}/logs/eval_vi2en.json",
    dataset_id: str = "aiai-laboratory/vietspeech-validation-translated",
    split: str = "validation",
    limit: int = 100,
    batch_size: int = 64,
    iterations: int = 10,
    strategy: str = "reparam-uncond-deterministic-cosine",
    length_mode: str = "oracle",
    length_beam: int = 1,
    fleurs_cache_dir: str = FLEURS_CACHE_DIR,
    cache_audio_embeds: bool = False,
    decoding_kwargs_json: str = "",
    sweep_configs: str = "",
    sweep_name: str = "fleurs_val_sweep",
    eval_output_dir: str = FLEURS_EVAL_DIR,
    skip_existing: bool = True,
    measure_bs1_latency: bool = False,
    compile_bs1_name: str = "",
    compile_mode: str = "default",
) -> None:
    """Dispatch Modal actions (train, eval, stage-fleurs, fleurs-sweep, eval-ref-baseline)."""
    modal_gpu, hourly_usd = resolve_gpu_spec(gpu)
    print(f"[main] action={action} gpu={modal_gpu} (${hourly_usd:.2f}/hr)", flush=True)

    if action == "benchmark":
        res = benchmark.with_options(gpu=modal_gpu).remote(
            config=config,
            mode=mode,
            warmup_steps=warmup_steps_bench,
            measure_steps=measure_steps,
            effective_batch_size=effective_batch_size,
        )
        print(json.dumps(res, indent=2), flush=True)
    elif action == "train":
        res = train.with_options(gpu=modal_gpu).remote(
            config=config,
            smoke=smoke,
            resume=resume,
            max_steps=max_steps,
            stop_after_steps=stop_after_steps,
            resume_from_checkpoint=resume_from_checkpoint,
            finetune_from_model=finetune_from_model,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            audio_lr_multiplier=audio_lr_multiplier,
            audio_pad_multiple=audio_pad_multiple,
            text_pad_multiple=text_pad_multiple,
            eval_steps=eval_steps,
            save_steps=save_steps,
            val_samples=val_samples,
            run_name=run_name,
            use_torch_compile=use_torch_compile,
            push_best=push_best,
            max_runtime_hours=max_runtime_hours,
            min_bleu_at_4k=min_bleu_at_4k,
        )
        print(json.dumps(res, indent=2), flush=True)
    elif action == "train-length":
        length_cfg = (
            "configs/vi2en_mmbert_length.json"
            if config == "configs/vi2en_mmbert_prefix.json"
            else config
        )
        res = train_length.with_options(gpu=modal_gpu).remote(
            config=length_cfg,
            smoke=smoke,
            resume=resume,
            finetune_from_model=finetune_from_model,
            max_steps=max_steps,
            eval_steps=eval_steps,
            save_steps=save_steps,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            lr_scheduler_type=lr_scheduler_type,
            dev_eval_samples=dev_eval_samples,
            audio_pad_multiple=audio_pad_multiple,
            text_pad_multiple=text_pad_multiple,
            run_name=run_name,
            calibrate=calibrate,
            coverage_target=coverage_target,
            push_best=push_best,
            hub_model_id=hub_model_id,
        )
        print(json.dumps(res, indent=2), flush=True)
    elif action == "calibrate-length":
        length_cfg = (
            "configs/vi2en_mmbert_length.json"
            if config == "configs/vi2en_mmbert_prefix.json"
            else config
        )
        res = calibrate_length.with_options(gpu=modal_gpu).remote(
            checkpoint_dir=checkpoint_dir,
            base_generator_checkpoint=(
                finetune_from_model
                or f"{VOLUME_MOUNT_PATH}/checkpoints/vi2en_mmbert_pilot_10k/checkpoint-8000"
            ),
            config=length_cfg,
            coverage_target=coverage_target,
            per_device_eval_batch_size=(
                per_device_eval_batch_size
                if per_device_eval_batch_size is not None
                else 128
            ),
            push_best=bool(push_best) if push_best is not None else False,
            hub_model_id=(
                hub_model_id
                or "aiai-laboratory/discrete-diffusion-vi2en-mmbert-pilot-length"
            ),
        )
        print(json.dumps(res, indent=2), flush=True)
    elif action == "stage-fleurs":
        res = stage_fleurs_vi2en.remote(cache_dir=fleurs_cache_dir)
        print(json.dumps(res, indent=2), flush=True)
    elif action == "build-multidomain-data":
        res = build_multidomain_data.with_options(gpu=modal_gpu).remote(
            fleurs_cache_dir=fleurs_cache_dir,
        )
        print(json.dumps(res, indent=2), flush=True)
    elif action == "fleurs-sweep":
        if not repo_id:
            raise ValueError("--repo-id is required when --action fleurs-sweep")
        if not sweep_configs:
            raise ValueError("--sweep-configs is required when --action fleurs-sweep")
        cfg_path = Path(sweep_configs)
        raw_configs = (
            cfg_path.read_text(encoding="utf-8")
            if cfg_path.is_file()
            else sweep_configs
        )
        res = fleurs_decoding_sweep.with_options(gpu=modal_gpu).remote(
            repo_id=repo_id,
            configs_json=raw_configs,
            dataset_id=dataset_id,
            split=split,
            limit=limit,
            batch_size=batch_size,
            cache_dir=fleurs_cache_dir,
            output_dir=eval_output_dir,
            sweep_name=sweep_name,
            skip_existing=skip_existing,
            measure_bs1_latency=measure_bs1_latency,
            compile_bs1_name=compile_bs1_name,
            compile_mode=compile_mode,
        )
        print(json.dumps(res, indent=2), flush=True)
    elif action == "eval-ref-baseline":
        out_dir = (
            PHASE1_EVAL_DIR if eval_output_dir == FLEURS_EVAL_DIR else eval_output_dir
        )
        res = eval_ref_baseline.with_options(gpu=modal_gpu).remote(
            cache_dir=fleurs_cache_dir,
            output_dir=out_dir,
            seed=42,
        )
        print(json.dumps(res, indent=2), flush=True)
    elif action == "eval":
        if not repo_id:
            raise ValueError("--repo-id is required when --action eval")
        res = eval_checkpoint.with_options(gpu=modal_gpu).remote(
            repo_id=repo_id,
            output_json=output_json,
            dataset_id=dataset_id,
            split=split,
            limit=limit,
            batch_size=batch_size,
            iterations=iterations,
            strategy=strategy,
            length_mode=length_mode,
            length_beam=length_beam,
            fleurs_cache_dir=fleurs_cache_dir,
            cache_audio_embeds=cache_audio_embeds,
            decoding_kwargs_json=decoding_kwargs_json,
        )
        print(json.dumps(res, indent=2), flush=True)
    else:
        raise ValueError(
            f"Unsupported action='{action}'. Expected benchmark, train, train-length, calibrate-length, stage-fleurs, build-multidomain-data, fleurs-sweep, eval-ref-baseline, or eval."
        )
