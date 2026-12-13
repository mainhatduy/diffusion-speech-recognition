"""Build streaming-ready vi-to-en dataset for mmBERT-small from precomputed audio embeddings.

Reuses Moonshine audio embeddings from ``aiai-laboratory/vietspeech-train-streaming``
(without re-running the audio encoder), joins Vietnamese transcripts and English
translations from ``aiai-laboratory/vietspeech-train-translated`` and
``aiai-laboratory/vietspeech-validation-translated`` by sample ``id``, tokenizes
English text with ``PrunedTokenizer`` (``aiai-laboratory/mmBERT-small-vien``),
computes ``vi_syllable_count`` and ``en_token_count``, and writes resumable
Parquet shards to ``aiai-laboratory/vietspeech-vi2en-mmbert``.

Can be invoked either as a CLI or imported and called via :func:`build_dataset`
on a remote worker (e.g. Modal) with ``shard_start`` / ``shard_end`` ranges.

Usage:
    uv run python scripts/data-preprocess/build_vi2en_mmbert_dataset.py \
        --shard_start 0 --shard_end 2 --shards_per_commit 2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
    HfFileSystem,
    hf_hub_download,
    list_repo_files,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model.pruned_tokenizer import PrunedTokenizer

OUTPUT_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("embedding_bytes", pa.binary()),
        ("shape", pa.list_(pa.int64())),
        ("audio_length", pa.int64()),
        ("en_input_ids", pa.list_(pa.int64())),
        ("en_token_count", pa.int64()),
        ("vi_text", pa.string()),
        ("vi_syllable_count", pa.int64()),
    ]
)


def count_vi_syllables(text: str) -> int:
    """Count Vietnamese syllables after NFC normalization and punctuation removal.

    Steps:
        1. Unicode NFC normalize.
        2. Lower-case.
        3. Replace Unicode punctuation characters with spaces.
        4. Split on whitespace and count non-empty parts.

    Args:
        text: Input Vietnamese transcript string.

    Returns:
        Number of non-empty whitespace-delimited syllables.
    """
    if not text:
        return 0
    normalized = unicodedata.normalize("NFC", text).lower()
    cleaned = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch for ch in normalized
    )
    return len([part for part in cleaned.split() if part])


def compute_corpus_stats(en_counts: list[int], vi_counts: list[int]) -> dict[str, Any]:
    """Compute summary statistics and Pearson correlation for token/syllable counts.

    Args:
        en_counts: List of English token counts.
        vi_counts: List of Vietnamese syllable counts.

    Returns:
        Dictionary with mean, p50, p95, max for both counts and Pearson ``r``.
    """
    if not en_counts or not vi_counts:
        return {}
    en_arr = np.asarray(en_counts, dtype=np.float64)
    vi_arr = np.asarray(vi_counts, dtype=np.float64)

    def _summary(arr: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "max": int(np.max(arr)),
        }

    if len(en_arr) > 1 and np.std(en_arr) > 0 and np.std(vi_arr) > 0:
        pearson_r = float(np.corrcoef(en_arr, vi_arr)[0, 1])
    else:
        pearson_r = 0.0

    return {
        "num_samples": len(en_counts),
        "en_token_count": _summary(en_arr),
        "vi_syllable_count": _summary(vi_arr),
        "pearson_r": pearson_r,
    }


def _embed_file_to_sample_id(embed_file: str) -> str:
    """Map an embedding filename like ``000000001_000000001.npy`` to ``.wav`` ID."""
    stem = embed_file.rsplit(".", 1)[0] if "." in embed_file else embed_file
    return f"{stem}.wav"


def build_text_lookup(
    train_repo: str,
    val_repo: str,
    token: str | None,
    cache_dir: str | None = None,
) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """Load translated train and validation text datasets and align by sample ID.

    In ``vietspeech-train-translated``, duplicate ``id`` filenames follow the same
    last-occurrence overwrite rule used when ``vietspeech-train-streaming`` was
    built. Validation rows whose ``(id, english)`` match that last-occurrence
    audio embedding are routed to the validation map and excluded from train so
    there is zero train/validation leakage or audio-text mismatch.

    Args:
        train_repo: Hugging Face repo ID for translated training text.
        val_repo: Hugging Face repo ID for translated validation split.
        token: Optional Hugging Face token.
        cache_dir: Optional Hugging Face datasets cache directory.

    Returns:
        Tuple of ``(train_map, val_map)`` mapping sample ``id`` to
        ``(vi_text, en_text)``.
    """
    print(f"Loading translated train text from {train_repo}...")
    train_ds = load_dataset(train_repo, split="train", token=token, cache_dir=cache_dir)
    train_map: dict[str, tuple[str, str]] = {}
    for wid, vi_txt, en_txt in zip(
        train_ds["id"], train_ds["vietnamese"], train_ds["english"]
    ):
        if wid and vi_txt and en_txt:
            train_map[wid] = (vi_txt, en_txt)

    print(
        f"Loaded {len(train_ds):,} train rows -> {len(train_map):,} unique audio IDs."
    )

    print(f"Loading translated validation text from {val_repo}...")
    val_ds = load_dataset(
        val_repo, split="validation", token=token, cache_dir=cache_dir
    )
    val_map: dict[str, tuple[str, str]] = {}
    for wid, vi_txt, en_txt in zip(
        val_ds["id"], val_ds["vietnamese"], val_ds["english"]
    ):
        if not (wid and vi_txt and en_txt):
            continue
        # Only place in validation if the audio embedding in vietspeech-train-streaming
        # corresponds to this exact utterance (avoiding colliding-filename mismatches).
        if wid in train_map and train_map[wid][1] == en_txt:
            val_map[wid] = (vi_txt, en_txt)

    for wid in val_map:
        train_map.pop(wid, None)

    print(
        f"Matched {len(val_map):,} aligned validation IDs "
        f"({len(train_map):,} train IDs remaining)."
    )
    return train_map, val_map


def select_shard_slice(
    source_shards: list[str],
    shard_start: int = 0,
    shard_end: int | None = None,
    max_shards: int | None = None,
) -> list[str]:
    """Slice sorted source shard list by ``[shard_start, shard_end)`` and ``max_shards``.

    Args:
        source_shards: Sorted list of source shard paths.
        shard_start: Inclusive starting shard index.
        shard_end: Exclusive ending shard index (or ``None`` for end of list).
        max_shards: Optional maximum number of shards from the sliced range.

    Returns:
        Selected list of shard paths.

    Raises:
        ValueError: If ``shard_start`` is negative or ``shard_end < shard_start``.
    """
    if shard_start < 0:
        raise ValueError(f"shard_start must be >= 0, got {shard_start}")
    if shard_end is not None and shard_end < shard_start:
        raise ValueError(
            f"shard_end ({shard_end}) must be >= shard_start ({shard_start})"
        )
    selected = source_shards[shard_start:shard_end]
    if max_shards is not None:
        selected = selected[:max_shards]
    return selected


def process_shard(
    shard_path: str,
    train_map: dict[str, tuple[str, str]],
    val_map: dict[str, tuple[str, str]],
    tokenizer: PrunedTokenizer,
    batch_size: int = 1024,
) -> tuple[pa.Table | None, pa.Table | None, dict[str, list[int]]]:
    """Join one audio-embedding shard with Vietnamese/English text and tokenize.

    Args:
        shard_path: Local path to a ``vietspeech-train-streaming`` Parquet shard.
        train_map: Mapping of train sample IDs to ``(vi_text, en_text)``.
        val_map: Mapping of validation sample IDs to ``(vi_text, en_text)``.
        tokenizer: Initialized ``PrunedTokenizer`` instance.
        batch_size: Batch size for tokenizer calls.

    Returns:
        Tuple of ``(train_table, val_table, counts_dict)`` where tables may be
        ``None`` if no rows matched that split.
    """
    table = pq.read_table(
        shard_path, columns=["embed_file", "embedding_bytes", "shape"]
    )
    embed_files = table["embed_file"].to_pylist()
    embedding_bytes_col = table["embedding_bytes"].to_pylist()
    shapes_col = table["shape"].to_pylist()

    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    split_en_texts: dict[str, list[str]] = {"train": [], "validation": []}

    for ef, emb_bytes, shape in zip(embed_files, embedding_bytes_col, shapes_col):
        sample_id = _embed_file_to_sample_id(ef)
        if sample_id in val_map:
            split = "validation"
            vi_text, en_text = val_map[sample_id]
        elif sample_id in train_map:
            split = "train"
            vi_text, en_text = train_map[sample_id]
        else:
            continue

        vi_text_clean = vi_text.strip()
        en_text_clean = en_text.strip()
        if not vi_text_clean or not en_text_clean:
            continue

        audio_len = int(shape[0]) if shape else int(len(emb_bytes) // (2 * 768))
        shape_list = [int(x) for x in shape] if shape else [audio_len, 768]
        vi_syl = count_vi_syllables(vi_text_clean)

        split_records[split].append(
            {
                "id": sample_id,
                "embedding_bytes": emb_bytes,
                "shape": shape_list,
                "audio_length": audio_len,
                "vi_text": vi_text_clean,
                "vi_syllable_count": vi_syl,
            }
        )
        split_en_texts[split].append(en_text_clean)

    counts: dict[str, list[int]] = {
        "train_en": [],
        "train_vi": [],
        "val_en": [],
        "val_vi": [],
    }
    tables: dict[str, pa.Table | None] = {"train": None, "validation": None}

    for split in ("train", "validation"):
        records = split_records[split]
        en_texts = split_en_texts[split]
        if not records:
            continue

        tokenized_ids: list[list[int]] = []
        for start in range(0, len(en_texts), batch_size):
            batch_texts = en_texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                add_special_tokens=False,
                padding=False,
                truncation=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            tokenized_ids.extend(enc["input_ids"])

        final_rows: list[dict[str, Any]] = []
        en_key = "train_en" if split == "train" else "val_en"
        vi_key = "train_vi" if split == "train" else "val_vi"
        for rec, ids in zip(records, tokenized_ids):
            if not ids:
                continue
            rec["en_input_ids"] = [int(x) for x in ids]
            rec["en_token_count"] = len(ids)
            final_rows.append(rec)
            counts[en_key].append(len(ids))
            counts[vi_key].append(rec["vi_syllable_count"])

        if final_rows:
            tables[split] = pa.Table.from_pylist(final_rows, schema=OUTPUT_SCHEMA)

    return tables["train"], tables["validation"], counts


def build_dataset(
    streaming_repo: str = "aiai-laboratory/vietspeech-train-streaming",
    train_translated_repo: str = "aiai-laboratory/vietspeech-train-translated",
    val_translated_repo: str = "aiai-laboratory/vietspeech-validation-translated",
    target_repo: str = "aiai-laboratory/vietspeech-vi2en-mmbert",
    tokenizer_repo: str = "aiai-laboratory/mmBERT-small-vien",
    shards_per_commit: int = 5,
    shard_start: int = 0,
    shard_end: int | None = None,
    max_shards: int | None = None,
    resume: bool = True,
    dry_run: bool = False,
    local_output_dir: str | None = None,
    cache_dir: str | None = None,
    private: bool = False,
    update_metadata: bool = True,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Build and optionally push a range of vi-to-en mmBERT Parquet shards.

    Designed for both local invocation and remote execution (for example Modal
    workers processing disjoint ``[shard_start, shard_end)`` ranges). Reads
    ``HF_TOKEN`` from the environment when ``hf_token`` is omitted.

    Args:
        streaming_repo: Source HF repo containing Moonshine audio embedding shards.
        train_translated_repo: Source HF repo with Vietnamese and English train text.
        val_translated_repo: Source HF repo with Vietnamese and English validation text.
        target_repo: Destination HF dataset repository ID.
        tokenizer_repo: HF repo or local path for ``PrunedTokenizer``.
        shards_per_commit: Number of source shards to bundle per HF Hub commit.
        shard_start: Inclusive starting shard index in sorted source shards.
        shard_end: Exclusive ending shard index (or ``None`` for end of list).
        max_shards: Optional cap on shards selected from ``[shard_start, shard_end)``.
        resume: Skip shards already uploaded to ``target_repo`` (or written locally).
        dry_run: Build shards locally without uploading to HF Hub.
        local_output_dir: Optional local directory to persist built Parquet shards.
        cache_dir: Optional Hugging Face cache directory.
        private: Create target repo as private when creating it.
        update_metadata: Whether to upload ``metadata.json`` after committing shards.
        hf_token: Optional explicit HF token; defaults to ``os.getenv("HF_TOKEN")``.

    Returns:
        Summary dictionary with shard counts, sample counts, timings, and stats.

    Raises:
        RuntimeError: If ``HF_TOKEN`` is missing when ``dry_run`` is False.
    """
    load_dotenv()
    token = hf_token or os.getenv("HF_TOKEN")
    if not token and not dry_run:
        raise RuntimeError(
            "HF_TOKEN not found in environment or .env file. "
            "Set HF_TOKEN or pass dry_run=True."
        )

    api = HfApi(token=token)

    print("=============================================================")
    print("  Building vietspeech-vi2en-mmbert Streaming Dataset")
    print(f"  Audio Source     : {streaming_repo}")
    print(f"  Train Text       : {train_translated_repo}")
    print(f"  Val Text         : {val_translated_repo}")
    print(f"  Target Repo      : {target_repo}")
    print(f"  Tokenizer        : {tokenizer_repo}")
    print(f"  Shard Range      : [{shard_start}, {shard_end})")
    print(f"  Max Shards       : {max_shards or 'ALL'}")
    print(f"  Resume           : {resume}")
    print(f"  Dry Run          : {dry_run}")
    print("=============================================================")

    target_files: set[str] = set()
    if not dry_run:
        api.create_repo(
            repo_id=target_repo,
            repo_type="dataset",
            private=private,
            exist_ok=True,
        )
        target_files = set(
            list_repo_files(repo_id=target_repo, repo_type="dataset", token=token)
        )
        print(f"Target repo has {len(target_files)} existing file(s).")

    tokenizer = PrunedTokenizer.from_pretrained(
        tokenizer_repo, cache_dir=cache_dir, token=token
    )
    print(f"Loaded PrunedTokenizer (vocab size: {len(tokenizer)}).")

    train_map, val_map = build_text_lookup(
        train_translated_repo,
        val_translated_repo,
        token=token,
        cache_dir=cache_dir,
    )

    repo_files = list_repo_files(
        repo_id=streaming_repo, repo_type="dataset", token=token
    )
    all_source_shards = sorted(
        f for f in repo_files if f.startswith("data/") and f.endswith(".parquet")
    )
    total_source_shards = len(all_source_shards)
    print(f"Found {total_source_shards} total source shards in {streaming_repo}.")

    source_shards = select_shard_slice(
        all_source_shards,
        shard_start=shard_start,
        shard_end=shard_end,
        max_shards=max_shards,
    )
    print(f"Selected {len(source_shards)} shard(s) for this worker/run.")

    pending_shards = []
    for s in source_shards:
        shard_name = os.path.basename(s)
        train_target = f"data/train/{shard_name}"
        local_train_target = (
            os.path.join(local_output_dir, "data", "train", shard_name)
            if local_output_dir
            else None
        )
        already_remote = (not dry_run) and (train_target in target_files)
        already_local = bool(local_train_target and os.path.exists(local_train_target))
        if resume and (already_remote or already_local):
            print(f"  [Skip] {train_target} already exists.")
        else:
            pending_shards.append(s)

    print(f"Pending shards to process: {len(pending_shards)} / {len(source_shards)}")

    all_train_en: list[int] = []
    all_train_vi: list[int] = []
    all_val_en: list[int] = []
    all_val_vi: list[int] = []
    total_train_rows = 0
    total_val_rows = 0
    shard_timings: list[float] = []

    if local_output_dir:
        os.makedirs(os.path.join(local_output_dir, "data", "train"), exist_ok=True)
        os.makedirs(os.path.join(local_output_dir, "data", "validation"), exist_ok=True)

    batch_size = max(1, shards_per_commit)
    for batch_start in range(0, len(pending_shards), batch_size):
        batch_shards = pending_shards[batch_start : batch_start + batch_size]
        batch_num = (batch_start // batch_size) + 1
        total_batches = (len(pending_shards) + batch_size - 1) // batch_size
        print(
            f"\n--- Batch {batch_num}/{total_batches} ({len(batch_shards)} shard(s)) ---"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            commit_ops: list[CommitOperationAdd] = []

            for shard_rel in batch_shards:
                t0 = time.monotonic()
                shard_name = os.path.basename(shard_rel)
                print(f"Downloading {shard_rel}...")
                local_shard = hf_hub_download(
                    repo_id=streaming_repo,
                    filename=shard_rel,
                    repo_type="dataset",
                    token=token,
                    local_dir=tmp_dir,
                )

                train_tbl, val_tbl, counts = process_shard(
                    local_shard, train_map, val_map, tokenizer
                )
                if os.path.exists(local_shard):
                    os.remove(local_shard)

                all_train_en.extend(counts["train_en"])
                all_train_vi.extend(counts["train_vi"])
                all_val_en.extend(counts["val_en"])
                all_val_vi.extend(counts["val_vi"])

                if train_tbl is not None:
                    total_train_rows += train_tbl.num_rows
                    out_dir = (
                        os.path.join(local_output_dir, "data", "train")
                        if local_output_dir
                        else tmp_dir
                    )
                    out_train_path = os.path.join(out_dir, shard_name)
                    pq.write_table(train_tbl, out_train_path, compression="snappy")
                    size_mb = os.path.getsize(out_train_path) / (1024 * 1024)
                    print(
                        f"  Train shard {shard_name}: {train_tbl.num_rows:,} rows ({size_mb:.1f} MB)"
                    )
                    commit_ops.append(
                        CommitOperationAdd(
                            path_in_repo=f"data/train/{shard_name}",
                            path_or_fileobj=out_train_path,
                        )
                    )

                if val_tbl is not None:
                    total_val_rows += val_tbl.num_rows
                    out_dir = (
                        os.path.join(local_output_dir, "data", "validation")
                        if local_output_dir
                        else tmp_dir
                    )
                    out_val_path = os.path.join(out_dir, f"val_{shard_name}")
                    pq.write_table(val_tbl, out_val_path, compression="snappy")
                    size_mb = os.path.getsize(out_val_path) / (1024 * 1024)
                    print(
                        f"  Val shard {shard_name}: {val_tbl.num_rows:,} rows ({size_mb:.1f} MB)"
                    )
                    commit_ops.append(
                        CommitOperationAdd(
                            path_in_repo=f"data/validation/{shard_name}",
                            path_or_fileobj=out_val_path,
                        )
                    )

                elapsed = time.monotonic() - t0
                shard_timings.append(elapsed)
                print(f"  Processed {shard_name} in {elapsed:.1f}s")

            if not dry_run and commit_ops:
                t_up = time.monotonic()
                _retry_hf_op(
                    lambda ops=commit_ops, bs=batch_shards: api.create_commit(
                        repo_id=target_repo,
                        repo_type="dataset",
                        operations=ops,
                        commit_message=(f"Add vi2en-mmbert shards: {bs[0]}..{bs[-1]}"),
                        token=token,
                    ),
                    desc=f"commit {batch_shards[0]}..{batch_shards[-1]}",
                )
                up_elapsed = time.monotonic() - t_up
                print(f"Committed {len(commit_ops)} file(s) in {up_elapsed:.1f}s.")

    train_stats = compute_corpus_stats(all_train_en, all_train_vi)
    val_stats = compute_corpus_stats(all_val_en, all_val_vi)
    combined_stats = compute_corpus_stats(
        all_train_en + all_val_en, all_train_vi + all_val_vi
    )
    avg_sec = float(np.mean(shard_timings)) if shard_timings else 0.0
    est_full_min = (avg_sec * total_source_shards) / 60.0

    summary = {
        "audio_encoder_name": "UsefulSensors/moonshine-streaming-medium",
        "audio_hidden_size": 768,
        "save_dtype": "float16",
        "tokenizer_repo": tokenizer_repo,
        "tokenizer_vocab_size": len(tokenizer),
        "source_total_shards": total_source_shards,
        "shard_start": shard_start,
        "shard_end": shard_end,
        "shards_processed_this_run": len(shard_timings),
        "train_samples_this_run": total_train_rows,
        "validation_samples_this_run": total_val_rows,
        "avg_seconds_per_shard": avg_sec,
        "estimated_full_build_minutes": est_full_min,
        "train_stats": train_stats,
        "validation_stats": val_stats,
        "combined_stats": combined_stats,
    }

    print("\n=============================================================")
    print("  Build Summary")
    print(json.dumps(summary, indent=2))
    print("=============================================================")

    if local_output_dir:
        meta_path = os.path.join(local_output_dir, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    if not dry_run and update_metadata and shard_timings:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", encoding="utf-8"
        ) as meta_tmp:
            json.dump(summary, meta_tmp, indent=2)
            meta_tmp.flush()
            _retry_hf_op(
                lambda path=meta_tmp.name: api.upload_file(
                    path_or_fileobj=path,
                    path_in_repo="metadata.json",
                    repo_id=target_repo,
                    repo_type="dataset",
                    commit_message="Update dataset metadata and statistics",
                    token=token,
                ),
                desc="upload metadata.json",
            )

    return summary


def _retry_hf_op(fn, *, desc: str, max_attempts: int = 6, base_delay: float = 2.0):
    """Retry transient HF Hub commit/upload conflicts with exponential backoff."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            retryable = any(
                code in msg
                for code in ("412", "429", "500", "502", "503", "504", "Timeout")
            )
            if not retryable or attempt == max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0.5, 2.5)
            print(
                f"  [HF Retry {attempt}/{max_attempts}] {desc} failed ({exc}); "
                f"sleeping {delay:.1f}s..."
            )
            time.sleep(delay)


def verify_dataset_stats(
    target_repo: str = "aiai-laboratory/vietspeech-vi2en-mmbert",
    tokenizer_repo: str = "aiai-laboratory/mmBERT-small-vien",
    hf_token: str | None = None,
    max_workers: int = 8,
    upload_metadata: bool = False,
) -> dict[str, Any]:
    """Verify full-corpus shard counts and token/syllable stats via column-only reads.

    Reads only ``en_token_count`` and ``vi_syllable_count`` from remote Parquet
    shards using ``HfFileSystem`` range requests so full ``embedding_bytes``
    payloads are never downloaded.

    Args:
        target_repo: Destination HF dataset repo ID.
        tokenizer_repo: Tokenizer HF repo ID recorded in metadata.
        hf_token: Optional Hugging Face token; defaults to ``HF_TOKEN`` env var.
        max_workers: Thread pool size for parallel Parquet column reads.
        upload_metadata: Whether to upload aggregated ``metadata.json`` to HF Hub.

    Returns:
        Aggregated dataset verification summary dictionary.
    """
    load_dotenv()
    token = hf_token or os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment or .env file.")

    repo_files = sorted(
        list_repo_files(repo_id=target_repo, repo_type="dataset", token=token)
    )
    train_shards = [
        f for f in repo_files if f.startswith("data/train/") and f.endswith(".parquet")
    ]
    val_shards = [
        f
        for f in repo_files
        if f.startswith("data/validation/") and f.endswith(".parquet")
    ]

    fs = HfFileSystem(token=token)

    def _read_counts(rel_path: str) -> tuple[list[int], list[int]]:
        remote_path = f"datasets/{target_repo}/{rel_path}"
        with fs.open(remote_path, "rb") as f:
            table = pq.ParquetFile(f).read(
                columns=["en_token_count", "vi_syllable_count"]
            )
        return (
            table["en_token_count"].to_pylist(),
            table["vi_syllable_count"].to_pylist(),
        )

    def _collect_split(shard_paths: list[str]) -> tuple[list[int], list[int]]:
        en_all: list[int] = []
        vi_all: list[int] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, max_workers)
        ) as pool:
            for en_col, vi_col in pool.map(_read_counts, shard_paths):
                en_all.extend(int(x) for x in en_col)
                vi_all.extend(int(x) for x in vi_col)
        return en_all, vi_all

    train_en, train_vi = _collect_split(train_shards)
    val_en, val_vi = _collect_split(val_shards)

    summary = {
        "target_repo": target_repo,
        "audio_encoder_name": "UsefulSensors/moonshine-streaming-medium",
        "audio_hidden_size": 768,
        "save_dtype": "float16",
        "tokenizer_repo": tokenizer_repo,
        "train_shard_count": len(train_shards),
        "validation_shard_count": len(val_shards),
        "train_samples": len(train_en),
        "validation_samples": len(val_en),
        "total_samples": len(train_en) + len(val_en),
        "train_stats": compute_corpus_stats(train_en, train_vi),
        "validation_stats": compute_corpus_stats(val_en, val_vi),
        "combined_stats": compute_corpus_stats(train_en + val_en, train_vi + val_vi),
    }

    if upload_metadata:
        api = HfApi(token=token)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", encoding="utf-8"
        ) as meta_tmp:
            json.dump(summary, meta_tmp, indent=2)
            meta_tmp.flush()
            _retry_hf_op(
                lambda path=meta_tmp.name: api.upload_file(
                    path_or_fileobj=path,
                    path_in_repo="metadata.json",
                    repo_id=target_repo,
                    repo_type="dataset",
                    commit_message="Update full-corpus dataset metadata and statistics",
                    token=token,
                ),
                desc="upload verified metadata.json",
            )

    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building the vi-to-en mmBERT Parquet dataset."""
    parser = argparse.ArgumentParser(
        description="Build vietspeech-vi2en-mmbert streaming Parquet dataset."
    )
    parser.add_argument(
        "--streaming_repo",
        type=str,
        default="aiai-laboratory/vietspeech-train-streaming",
        help="Source repo containing precomputed Moonshine audio embeddings.",
    )
    parser.add_argument(
        "--train_translated_repo",
        type=str,
        default="aiai-laboratory/vietspeech-train-translated",
        help="Source repo with Vietnamese and English train text.",
    )
    parser.add_argument(
        "--val_translated_repo",
        type=str,
        default="aiai-laboratory/vietspeech-validation-translated",
        help="Source repo with Vietnamese and English validation text.",
    )
    parser.add_argument(
        "--target_repo",
        type=str,
        default="aiai-laboratory/vietspeech-vi2en-mmbert",
        help="Destination Hugging Face dataset repository ID.",
    )
    parser.add_argument(
        "--tokenizer_repo",
        type=str,
        default="aiai-laboratory/mmBERT-small-vien",
        help="Hugging Face repo or local path for PrunedTokenizer.",
    )
    parser.add_argument(
        "--shards_per_commit",
        type=int,
        default=5,
        help="Number of shards to bundle per Hub commit.",
    )
    parser.add_argument(
        "--shard_start",
        type=int,
        default=0,
        help="Inclusive start index in sorted source shards.",
    )
    parser.add_argument(
        "--shard_end",
        type=int,
        default=None,
        help="Exclusive end index in sorted source shards.",
    )
    parser.add_argument(
        "--max_shards",
        type=int,
        default=None,
        help="Optional cap on number of source shards to process in this run.",
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Reprocess and overwrite shards even if they already exist in target_repo.",
    )
    parser.add_argument(
        "--no_update_metadata",
        action="store_true",
        help="Skip uploading metadata.json (useful when running parallel remote shard workers).",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode: equivalent to --max_shards 1.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Build shards locally without uploading to HF Hub.",
    )
    parser.add_argument(
        "--local_output_dir",
        type=str,
        default=None,
        help="Optional directory to persist built Parquet shards and stats locally.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Optional Hugging Face cache directory.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create target repository as private if it does not exist.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point delegating to :func:`build_dataset`."""
    args = parse_args()
    build_dataset(
        streaming_repo=args.streaming_repo,
        train_translated_repo=args.train_translated_repo,
        val_translated_repo=args.val_translated_repo,
        target_repo=args.target_repo,
        tokenizer_repo=args.tokenizer_repo,
        shards_per_commit=args.shards_per_commit,
        shard_start=args.shard_start,
        shard_end=args.shard_end,
        max_shards=1 if args.test else args.max_shards,
        resume=not args.no_resume,
        dry_run=args.dry_run,
        local_output_dir=args.local_output_dir,
        cache_dir=args.cache_dir,
        private=args.private,
        update_metadata=not args.no_update_metadata,
    )


if __name__ == "__main__":
    main()
