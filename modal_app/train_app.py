"""Modal app for building the vi2en mmBERT dataset and training on 1x L40S.

Usage:
    # Build missing dataset shards (2..151) on CPU workers + verify stats
    uv run modal run modal_app/train_app.py::build_all_data

    # Run L40S optimization ablation & batch size sweep
    uv run modal run modal_app/train_app.py::benchmark_l40s

    # Run 500-step smoke training with final eval
    uv run modal run modal_app/train_app.py::train --config configs/vi2en_mmbert_prefix.json --smoke

    # Run full training
    uv run modal run --detach modal_app/train_app.py::train --config configs/vi2en_mmbert_prefix.json
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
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
DEFAULT_HUB_MODEL_ID = "aiai-laboratory/diffusion-vi2en-mmbert"
VOLUME_MOUNT_PATH = "/vol"
REMOTE_APP_DIR = "/app"
L40S_HOURLY_USD = 1.95

PROJECT_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name(HF_SECRET_NAME)


def _resolve_training_secrets() -> list[modal.Secret]:
    """Attach optional W&B secret only when explicitly enabled or present on Modal."""
    secrets: list[modal.Secret] = [hf_secret]
    if os.getenv("DIFFSPEECH_DISABLE_WANDB", "0") == "1":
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

    Installs system dependencies needed for audio decoding and ``torch.compile``
    (``build-essential``), syncs locked Python dependencies via ``uv_sync``
    (which resolves ``torch==2.11.0+cu128`` on Linux), optionally installs a
    prebuilt ``flash-attn`` wheel if ``FLASH_ATTN_WHEEL_URL`` is configured, and
    mounts ``src/``, ``configs/``, and ``scripts/``.
    """
    base_image = (
        modal.Image.debian_slim(python_version="3.12")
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
    warmup_steps: int = 8,
    measure_steps: int = 16,
) -> dict[str, Any]:
    """Benchmark one training optimization setting on 1x L40S and return metrics."""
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

    _configure_cuda_math(enable_tf32=use_tf32)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    local_data_args = copy.deepcopy(data_args)
    local_data_args.group_by_length = group_by_length
    local_data_args.length_group_batch_size = batch_size
    local_data_args.length_group_pool_batches = 16
    local_data_args.max_dataset_samples = (
        warmup_steps + measure_steps + 4
    ) * batch_size

    local_model_args = copy.deepcopy(model_args)
    local_model_args.dataset_type = local_data_args.dataset_type
    local_model_args.audio_encoder_name = local_data_args.audio_encoder_name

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
        lr=1e-4,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=use_fused_adamw,
    )

    train_args = DiscreteDiffusionTrainingArguments(
        output_dir="/tmp/bench_out",
        per_device_train_batch_size=batch_size,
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
    for step_idx in range(warmup_steps + measure_steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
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

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = trainer.compute_loss(model, prepared)
        loss.backward()
        optimizer.step()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        if step_idx >= warmup_steps:
            step_times.append(dt)
            nsent = int(prepared["nsentences"])
            ntok = int(prepared["ntokens"])
            naudio = (
                int(prepared["net_input"]["precomputed_audio_mask"].sum().item())
                if "precomputed_audio_mask" in prepared["net_input"]
                else 0
            )
            total_samples += nsent
            total_target_tokens += ntok
            total_combined_tokens += ntok + naudio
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

    result = {
        "name": name,
        "batch_size": batch_size,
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
    }
    del model, optimizer, trainer, dataloader
    torch.cuda.empty_cache()
    return result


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
    per_device_train_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    use_torch_compile: bool = False,
    push_best: bool | None = None,
) -> dict[str, Any]:
    """Train or smoke-test the vi2en mmBERT diffusion model on 1x L40S.

    Args:
        config: Path to the training JSON config file.
        smoke: Run a 500-step smoke run on a small subset with final BLEU eval.
        resume: Resume from the latest checkpoint in the Modal Volume if found.
        max_steps: Optional override for total optimizer steps.
        stop_after_steps: Optional early-stop step count (keeps full LR schedule
            for testing checkpoint save and resume).
        per_device_train_batch_size: Optional batch size override.
        gradient_accumulation_steps: Optional gradient accumulation override.
        use_torch_compile: Whether to apply ``torch.compile`` to the ModernBERT
            backbone (enable only when verified >=10% faster without recompile storms).
        push_best: Whether to push the best checkpoint to HF Hub after training.
            Defaults to True for full runs and False for smoke runs.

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
    from utils import argument_filter, load_model_tokenizer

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

    run_base_name = getattr(train_args, "run_name", None) or Path(config_path).stem
    run_suffix = "_smoke" if smoke else ""
    run_id = f"{run_base_name}{run_suffix}"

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
    if gradient_accumulation_steps is not None:
        train_args.gradient_accumulation_steps = int(gradient_accumulation_steps)

    if smoke:
        train_args.max_steps = int(max_steps) if max_steps is not None else 500
        train_args.save_strategy = "steps"
        train_args.save_steps = 250
        train_args.logging_steps = 25
        train_args.eval_strategy = "no"
        train_args.do_eval = True
        train_args.load_best_model_at_end = False
        data_args.max_dataset_samples = 8192
        data_args.val_streaming_size = 200
        gen_args.oracle_length = True
    elif max_steps is not None:
        train_args.max_steps = int(max_steps)

    report_to = _resolve_wandb_setting(train_args.report_to, run_id)
    train_args.report_to = [report_to] if report_to != "none" else ["none"]

    # Length-grouped batching by (audio_len + target_len)
    data_args.group_by_length = True
    data_args.length_group_batch_size = train_args.per_device_train_batch_size
    data_args.length_group_pool_batches = 16

    model_args.dataset_type = data_args.dataset_type
    model_args.audio_encoder_name = data_args.audio_encoder_name
    model, tokenizer = load_model_tokenizer(model_args, do_train=True)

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
            entry = {"step": int(state.global_step), **logs}
            loss_history.append(entry)
            _append_jsonl(metrics_jsonl, entry)
            print(f"[{run_id}] {json.dumps(entry)}", flush=True)
            if "loss" in logs and not torch.isfinite(torch.tensor(float(logs["loss"]))):
                raise RuntimeError(
                    f"Non-finite loss detected at step {state.global_step}"
                )

        def on_step_end(self, args, state, control, **_kwargs):
            if stop_after_steps is not None and state.global_step >= stop_after_steps:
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
            volume.commit()

    trainer = DiscreteDiffusionTrainer(
        model=model,
        args=train_args,
        train_dataset=train_set,
        eval_dataset=valid_set,
        generator=generator,
        data_collator=collator,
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

    resume_ckpt = None
    if resume and ckpt_root.exists():
        resume_ckpt = get_last_checkpoint(str(ckpt_root))
        if resume_ckpt:
            print(f"[{run_id}] Resuming from checkpoint: {resume_ckpt}", flush=True)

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
        pushed_repo = hub_model_id

    elapsed_sec = time.monotonic() - t_start
    est_cost_usd = (elapsed_sec / 3600.0) * L40S_HOURLY_USD
    summary = {
        "run_id": run_id,
        "smoke": smoke,
        "report_to": report_to,
        "resumed_from": resume_ckpt,
        "final_step": int(trainer.state.global_step),
        "train_loss": float(train_result.training_loss),
        "loss_history": loss_history,
        "eval_metrics": eval_metrics,
        "best_checkpoint": best_ckpt,
        "pushed_repo": pushed_repo,
        "metrics_log_path": f"{VOLUME_NAME}:{metrics_jsonl}",
        "eval_log_path": f"{VOLUME_NAME}:{log_root / 'eval_results.json'}",
        "elapsed_seconds": round(elapsed_sec, 2),
        "estimated_l40s_cost_usd": round(est_cost_usd, 4),
    }
    _write_json_atomic(log_root / "run_summary.json", summary)
    volume.commit()
    print(f"[{run_id}] Run summary:\n{json.dumps(summary, indent=2)}", flush=True)
    return summary
