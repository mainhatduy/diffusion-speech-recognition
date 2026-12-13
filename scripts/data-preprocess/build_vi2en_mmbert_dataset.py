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
    CommitOperationCopy,
    CommitOperationDelete,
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

    return (
        tables["train"],
        tables["validation"],
        counts,
    )  # validation slot holds dev split rows from train-streaming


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
        os.makedirs(os.path.join(local_output_dir, "data", "dev"), exist_ok=True)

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
                        os.path.join(local_output_dir, "data", "dev")
                        if local_output_dir
                        else tmp_dir
                    )
                    out_val_path = os.path.join(out_dir, f"dev_{shard_name}")
                    pq.write_table(val_tbl, out_val_path, compression="snappy")
                    size_mb = os.path.getsize(out_val_path) / (1024 * 1024)
                    print(
                        f"  Dev shard {shard_name}: {val_tbl.num_rows:,} rows ({size_mb:.1f} MB)"
                    )
                    commit_ops.append(
                        CommitOperationAdd(
                            path_in_repo=f"data/dev/{shard_name}",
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
    dev_shards = [
        f for f in repo_files if f.startswith("data/dev/") and f.endswith(".parquet")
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
        if not shard_paths:
            return [], []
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
    dev_en, dev_vi = _collect_split(dev_shards)
    val_en, val_vi = _collect_split(val_shards)

    summary = {
        "target_repo": target_repo,
        "audio_encoder_name": "UsefulSensors/moonshine-streaming-medium",
        "audio_hidden_size": 768,
        "save_dtype": "float16",
        "tokenizer_repo": tokenizer_repo,
        "train_shard_count": len(train_shards),
        "dev_shard_count": len(dev_shards),
        "validation_shard_count": len(val_shards),
        "train_samples": len(train_en),
        "dev_samples": len(dev_en),
        "validation_samples": len(val_en),
        "total_samples": len(train_en) + len(dev_en) + len(val_en),
        "train_stats": compute_corpus_stats(train_en, train_vi),
        "dev_stats": compute_corpus_stats(dev_en, dev_vi),
        "validation_stats": compute_corpus_stats(val_en, val_vi),
        "combined_stats": compute_corpus_stats(
            train_en + dev_en + val_en, train_vi + dev_vi + val_vi
        ),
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


def migrate_validation_to_dev(
    target_repo: str = "aiai-laboratory/vietspeech-vi2en-mmbert",
    hf_token: str | None = None,
    batch_size: int = 50,
) -> dict[str, int]:
    """Move legacy ``data/validation/shard_*.parquet`` files to ``data/dev/``.

    Uses server-side ``CommitOperationCopy`` + ``CommitOperationDelete`` so no
    Parquet bytes need to be downloaded or re-uploaded.
    """
    load_dotenv()
    token = hf_token or os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment or .env file.")

    api = HfApi(token=token)
    repo_files = set(
        list_repo_files(repo_id=target_repo, repo_type="dataset", token=token)
    )
    legacy_val = sorted(
        f
        for f in repo_files
        if f.startswith("data/validation/shard_") and f.endswith(".parquet")
    )
    existing_dev = {
        f for f in repo_files if f.startswith("data/dev/") and f.endswith(".parquet")
    }

    copied = 0
    deleted = 0
    for start in range(0, len(legacy_val), batch_size):
        chunk = legacy_val[start : start + batch_size]
        ops: list[CommitOperationCopy | CommitOperationDelete] = []
        for src_path in chunk:
            dst_path = f"data/dev/{os.path.basename(src_path)}"
            if dst_path not in existing_dev:
                ops.append(
                    CommitOperationCopy(
                        src_path_in_repo=src_path, path_in_repo=dst_path
                    )
                )
                copied += 1
            ops.append(CommitOperationDelete(path_in_repo=src_path))
            deleted += 1
        if ops:
            _retry_hf_op(
                lambda o=ops: api.create_commit(
                    repo_id=target_repo,
                    repo_type="dataset",
                    operations=o,
                    commit_message="Move train-streaming validation subset to data/dev/",
                    token=token,
                ),
                desc=f"migrate {chunk[0]}..{chunk[-1]}",
            )
    return {"copied_to_dev": copied, "deleted_from_validation": deleted}


def build_validation_from_translated(
    val_translated_repo: str = "aiai-laboratory/vietspeech-validation-translated",
    target_repo: str = "aiai-laboratory/vietspeech-vi2en-mmbert",
    tokenizer_repo: str = "aiai-laboratory/mmBERT-small-vien",
    audio_encoder_name: str = "UsefulSensors/moonshine-streaming-medium",
    batch_size: int = 32,
    rows_per_shard: int = 5200,
    cache_dir: str | None = None,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Encode all samples of ``vietspeech-validation-translated`` into ``data/validation/``.

    Uses the frozen Moonshine encoder and ``Wav2Vec2FeatureExtractor``
    (16 kHz, ``pad_to_multiple_of=80``, fp16 inference cast to float16) matching
    ``precompute_embeddings.py``, and tokenizes English targets with
    ``PrunedTokenizer``.
    """
    import torch
    from datasets import Audio
    from transformers import MoonshineStreamingModel, Wav2Vec2FeatureExtractor

    from data.utils import _decode_wav_bytes

    load_dotenv()
    token = hf_token or os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment or .env file.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = PrunedTokenizer.from_pretrained(
        tokenizer_repo, cache_dir=cache_dir, token=token
    )
    feat_ext = Wav2Vec2FeatureExtractor.from_pretrained(
        audio_encoder_name, cache_dir=cache_dir, token=token
    )
    encoder = (
        MoonshineStreamingModel.from_pretrained(
            audio_encoder_name, cache_dir=cache_dir, token=token
        )
        .encoder.to(device)
        .eval()
    )
    for param in encoder.parameters():
        param.requires_grad = False

    val_ds = load_dataset(
        val_translated_repo, split="validation", token=token, cache_dir=cache_dir
    ).cast_column("audio", Audio(decode=False))

    records: list[dict[str, Any]] = []
    en_texts: list[str] = []
    waveforms: list[np.ndarray] = []
    sample_meta: list[tuple[str, str, int]] = []

    target_sr = 16000
    for idx in range(len(val_ds)):
        row = val_ds[idx]
        vi_txt = (row.get("vietnamese") or "").strip()
        en_txt = (row.get("english") or "").strip()
        audio_info = row.get("audio")
        if not (vi_txt and en_txt and audio_info and audio_info.get("bytes")):
            continue
        waveform, sr = _decode_wav_bytes(audio_info["bytes"])
        if sr != target_sr:
            new_len = int(len(waveform) * (target_sr / sr))
            waveform = np.interp(
                np.linspace(0, len(waveform) - 1, new_len),
                np.arange(len(waveform)),
                waveform,
            )
        audio_in = feat_ext(
            waveform, sampling_rate=target_sr, return_tensors="pt", padding=False
        )
        waveforms.append(audio_in.input_values.squeeze(0).numpy())
        en_texts.append(en_txt)
        sample_meta.append((str(row["id"]), vi_txt, count_vi_syllables(vi_txt)))

    all_en_ids: list[list[int]] = []
    for start in range(0, len(en_texts), 1024):
        enc = tokenizer(
            en_texts[start : start + 1024],
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        all_en_ids.extend(enc["input_ids"])

    en_counts: list[int] = []
    vi_counts: list[int] = []

    with (
        torch.no_grad(),
        torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=(device.type == "cuda")
        ),
    ):
        for start in range(0, len(waveforms), batch_size):
            batch_wavs = waveforms[start : start + batch_size]
            max_len = max(w.shape[-1] for w in batch_wavs)
            max_len = ((max_len + 79) // 80) * 80
            padded = torch.zeros(len(batch_wavs), max_len, dtype=torch.float32)
            mask = torch.zeros(len(batch_wavs), max_len, dtype=torch.long)
            for i, w in enumerate(batch_wavs):
                length = w.shape[-1]
                padded[i, :length] = torch.from_numpy(w)
                mask[i, :length] = 1
            out = encoder(padded.to(device), attention_mask=mask.to(device))
            embeds = out.last_hidden_state
            if hasattr(out, "attention_mask") and out.attention_mask is not None:
                vmask = out.attention_mask
            else:
                vmask = encoder._get_feature_vector_attention_mask(
                    embeds.size(1), mask.to(device)
                )
            for i in range(len(batch_wavs)):
                global_i = start + i
                ids = [int(x) for x in all_en_ids[global_i]]
                if not ids:
                    continue
                vlen = (
                    int(vmask[i].sum().item()) if vmask is not None else embeds.size(1)
                )
                emb_np = embeds[i, :vlen].detach().cpu().numpy().astype(np.float16)
                wid, vi_txt, vi_syl = sample_meta[global_i]
                records.append(
                    {
                        "id": wid,
                        "embedding_bytes": emb_np.tobytes(),
                        "shape": [int(emb_np.shape[0]), int(emb_np.shape[1])],
                        "audio_length": int(emb_np.shape[0]),
                        "en_input_ids": ids,
                        "en_token_count": len(ids),
                        "vi_text": vi_txt,
                        "vi_syllable_count": int(vi_syl),
                    }
                )
                en_counts.append(len(ids))
                vi_counts.append(int(vi_syl))

    api = HfApi(token=token)
    existing_val = [
        f
        for f in list_repo_files(repo_id=target_repo, repo_type="dataset", token=token)
        if f.startswith("data/validation/") and f.endswith(".parquet")
    ]
    ops: list[CommitOperationAdd | CommitOperationDelete] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        new_files: set[str] = set()
        for shard_idx, start in enumerate(range(0, len(records), rows_per_shard)):
            chunk = records[start : start + rows_per_shard]
            tbl = pa.Table.from_pylist(chunk, schema=OUTPUT_SCHEMA)
            fname = f"val_shard_{shard_idx:05d}.parquet"
            local_p = os.path.join(tmp_dir, fname)
            pq.write_table(tbl, local_p, compression="snappy")
            repo_p = f"data/validation/{fname}"
            new_files.add(repo_p)
            ops.append(CommitOperationAdd(path_in_repo=repo_p, path_or_fileobj=local_p))
        for old_f in existing_val:
            if old_f not in new_files:
                ops.append(CommitOperationDelete(path_in_repo=old_f))
        _retry_hf_op(
            lambda: api.create_commit(
                repo_id=target_repo,
                repo_type="dataset",
                operations=ops,
                commit_message=(
                    f"Add full validation split from {val_translated_repo} ({len(records)} samples)"
                ),
                token=token,
            ),
            desc="commit full validation split",
        )

    return {
        "source_rows": len(val_ds),
        "validation_rows": len(records),
        "validation_shards": (len(records) + rows_per_shard - 1) // rows_per_shard,
        "validation_stats": compute_corpus_stats(en_counts, vi_counts),
    }


def compute_vs_mismatched_ids(
    train_translated_repo: str = "aiai-laboratory/vietspeech-train-translated",
    vietspeech_repo: str = "NhutP/VietSpeech",
    cache_dir: str | None = None,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Spot-check ``NhutP/VietSpeech`` row-order parity on first, middle, and last shards.

    Avoids hitting Hugging Face Hub rate limits by checking dataset total row
    count via metadata and comparing ``transcription`` against
    ``vietspeech-train-translated`` on 3 shards (indices ``0``, ``N//2``, ``N-1``).
    """
    from datasets import load_dataset_builder

    load_dotenv()
    token = hf_token or os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment or .env file.")

    train_ds = load_dataset(
        train_translated_repo, split="train", token=token, cache_dir=cache_dir
    )
    tr_vi_nfc = [
        unicodedata.normalize("NFC", (t or "").strip()) for t in train_ds["vietnamese"]
    ]
    vs_info = load_dataset_builder(vietspeech_repo, token=token).info
    vs_total_rows = int(vs_info.splits["train"].num_examples)

    vs_files = sorted(
        f
        for f in list_repo_files(
            repo_id=vietspeech_repo, repo_type="dataset", token=token
        )
        if f.endswith(".parquet")
    )
    spot_indices = sorted({0, len(vs_files) // 2, len(vs_files) - 1})
    fs = HfFileSystem(token=token)

    def _read_spot_row_group(
        rel_p: str, last_rg: bool = False
    ) -> tuple[list[str], int]:
        with fs.open(f"datasets/{vietspeech_repo}/{rel_p}", "rb") as f:
            pf = pq.ParquetFile(f)
            rg_idx = (pf.num_row_groups - 1) if last_rg else 0
            tbl = pf.read_row_group(rg_idx, columns=["transcription"])
            return (
                [
                    unicodedata.normalize("NFC", (t or "").strip())
                    for t in tbl["transcription"].to_pylist()
                ],
                int(pf.metadata.num_rows),
            )

    mismatched_ids: set[str] = set()
    mismatch_rows = 0
    spot_results: list[dict[str, Any]] = []

    row_count_matches = vs_total_rows == len(train_ds)
    if not row_count_matches:
        from collections import Counter

        id_counts = Counter(train_ds["id"])
        mismatched_ids = {k for k, c in id_counts.items() if c > 1}
        mismatch_rows = len(train_ds)
    else:
        last_idx = len(vs_files) - 1
        for sidx in spot_indices:
            rel_p = vs_files[sidx]
            is_last = sidx == last_idx
            vs_chunk, shard_rows = _read_spot_row_group(rel_p, last_rg=is_last)
            n = len(vs_chunk)
            if sidx == 0:
                offset = 0
            elif is_last:
                offset = len(tr_vi_nfc) - n
            else:
                anchor = vs_chunk[:5]
                offset = -1
                for cand in range(len(tr_vi_nfc) - 5):
                    if tr_vi_nfc[cand : cand + 5] == anchor:
                        offset = cand
                        break
            if offset < 0:
                local_mismatches = n
            else:
                local_mismatches = 0
                for j, (tr_t, vs_t) in enumerate(
                    zip(tr_vi_nfc[offset : offset + n], vs_chunk)
                ):
                    if tr_t != vs_t:
                        local_mismatches += 1
                        wid = train_ds["id"][offset + j]
                        if wid:
                            mismatched_ids.add(wid)
            mismatch_rows += local_mismatches
            spot_results.append(
                {
                    "shard_idx": sidx,
                    "file": rel_p,
                    "shard_total_rows": shard_rows,
                    "checked_rows": n,
                    "offset": offset,
                    "mismatches": local_mismatches,
                }
            )

    return {
        "row_order_confirmed": row_count_matches and mismatch_rows == 0,
        "train_translated_rows": len(train_ds),
        "vietspeech_rows": vs_total_rows,
        "mismatch_row_count": mismatch_rows,
        "mismatched_ids": sorted(mismatched_ids),
        "spot_checks": spot_results,
    }


def audit_and_clean_train_shards(
    shard_start: int = 0,
    shard_end: int | None = None,
    target_repo: str = "aiai-laboratory/vietspeech-vi2en-mmbert",
    streaming_repo: str = "aiai-laboratory/vietspeech-train-streaming",
    train_translated_repo: str = "aiai-laboratory/vietspeech-train-translated",
    val_translated_repo: str = "aiai-laboratory/vietspeech-validation-translated",
    vietspeech_repo: str = "NhutP/VietSpeech",
    apply_cleaning: bool = False,
    shards_per_commit: int = 5,
    cache_dir: str | None = None,
    hf_token: str | None = None,
    mismatched_vs_ids: set[str] | list[str] | None = None,
) -> dict[str, Any]:
    """Audit colliding filenames and validation overlap in ``data/train/`` shards.

    Confirms whether ``NhutP/VietSpeech`` matches ``vietspeech-train-translated``
    row-by-row and whether ``vietspeech-train-streaming``'s ``english`` token
    sequence matches the last-occurrence text in ``train_map``. Removes every
    row whose ``id`` overlaps ``vietspeech-validation-translated`` or whose
    colliding-filename audio-text pairing cannot be confirmed.
    """
    from collections import Counter

    from transformers import AutoTokenizer

    from data.utils import normalize_text

    load_dotenv()
    token = hf_token or os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment or .env file.")

    train_ds = load_dataset(
        train_translated_repo, split="train", token=token, cache_dir=cache_dir
    )
    id_counts = Counter(train_ds["id"])
    tr_last: dict[str, tuple[str, str]] = {}
    for wid, vi_txt, en_txt in zip(
        train_ds["id"], train_ds["vietnamese"], train_ds["english"]
    ):
        if wid and vi_txt and en_txt:
            tr_last[wid] = (vi_txt, en_txt)

    val_ds = load_dataset(
        val_translated_repo, split="validation", token=token, cache_dir=cache_dir
    )
    val_ids = {wid for wid in val_ds["id"] if wid}
    val_text_pairs = {
        (
            normalize_text(unicodedata.normalize("NFC", vi or "")),
            normalize_text(en or ""),
        )
        for vi, en in zip(val_ds["vietnamese"], val_ds["english"])
        if vi and en
    }

    fs = HfFileSystem(token=token)
    if mismatched_vs_ids is None:
        vs_audit = compute_vs_mismatched_ids(
            train_translated_repo=train_translated_repo,
            vietspeech_repo=vietspeech_repo,
            cache_dir=cache_dir,
            hf_token=token,
        )
        mismatched_set = set(vs_audit["mismatched_ids"])
    else:
        mismatched_set = set(mismatched_vs_ids)

    xlmr_tok = AutoTokenizer.from_pretrained(
        "FacebookAI/xlm-roberta-base", use_fast=False, cache_dir=cache_dir
    )

    target_files = sorted(
        f
        for f in list_repo_files(repo_id=target_repo, repo_type="dataset", token=token)
        if f.startswith("data/train/") and f.endswith(".parquet")
    )
    selected_train = select_shard_slice(
        target_files, shard_start=shard_start, shard_end=shard_end
    )

    api = HfApi(token=token)
    stats = {
        "train_rows_before": 0,
        "train_rows_kept": 0,
        "train_rows_colliding_id_kept": 0,
        "train_rows_removed_collision": 0,
        "train_rows_removed_val_overlap": 0,
        "vs_transcription_mismatches": len(mismatched_set),
        "sample_colliding_checked": [],
        "shards_rewritten": 0,
    }

    for batch_start in range(0, len(selected_train), max(1, shards_per_commit)):
        batch = selected_train[batch_start : batch_start + max(1, shards_per_commit)]
        with tempfile.TemporaryDirectory() as tmp_dir:
            commit_ops: list[CommitOperationAdd] = []
            for train_rel in batch:
                shard_name = os.path.basename(train_rel)
                stream_rel = f"data/{shard_name}"

                # Read streaming english token IDs to verify per-row text alignment.
                with fs.open(f"datasets/{streaming_repo}/{stream_rel}", "rb") as f:
                    st_tbl = pq.ParquetFile(f).read(columns=["embed_file", "english"])
                stream_en_map: dict[str, str] = {}
                for ef, en_ids in zip(
                    st_tbl["embed_file"].to_pylist(), st_tbl["english"].to_pylist()
                ):
                    wid = _embed_file_to_sample_id(ef)
                    stream_en_map[wid] = normalize_text(
                        xlmr_tok.decode(en_ids, skip_special_tokens=True)
                    )

                with fs.open(f"datasets/{target_repo}/{train_rel}", "rb") as f:
                    meta_tbl = pq.ParquetFile(f).read(columns=["id", "vi_text"])

                ids_col = meta_tbl["id"].to_pylist()
                vi_col = meta_tbl["vi_text"].to_pylist()
                stats["train_rows_before"] += len(ids_col)
                keep_indices: list[int] = []
                removed_here = 0

                for idx, (wid, vi_txt) in enumerate(zip(ids_col, vi_col)):
                    tr_pair = (
                        normalize_text(unicodedata.normalize("NFC", vi_txt or "")),
                        normalize_text(tr_last.get(wid, ("", ""))[1]),
                    )
                    if wid in val_ids or tr_pair in val_text_pairs:
                        stats["train_rows_removed_val_overlap"] += 1
                        removed_here += 1
                        continue

                    is_colliding = id_counts.get(wid, 0) > 1
                    if is_colliding:
                        expected_norm = tr_pair[1]
                        stream_norm = stream_en_map.get(wid, "")
                        text_matches = bool(expected_norm) and (
                            stream_norm == expected_norm
                            or (
                                len(stream_norm) >= 40
                                and expected_norm.startswith(stream_norm)
                            )
                        )
                        confirmed = (wid not in mismatched_set) and text_matches
                        if len(stats["sample_colliding_checked"]) < 10:
                            stats["sample_colliding_checked"].append(
                                {
                                    "id": wid,
                                    "occurrences": id_counts[wid],
                                    "confirmed": confirmed,
                                    "stream_en": stream_norm[:60],
                                    "last_en": expected_norm[:60],
                                }
                            )
                        if not confirmed:
                            stats["train_rows_removed_collision"] += 1
                            removed_here += 1
                            continue
                        stats["train_rows_colliding_id_kept"] += 1

                    keep_indices.append(idx)
                    stats["train_rows_kept"] += 1

                if apply_cleaning and removed_here > 0:
                    local_train = hf_hub_download(
                        repo_id=target_repo,
                        filename=train_rel,
                        repo_type="dataset",
                        token=token,
                        local_dir=tmp_dir,
                    )
                    full_tbl = pq.read_table(local_train)
                    cleaned_tbl = full_tbl.take(keep_indices)
                    out_path = os.path.join(tmp_dir, f"clean_{shard_name}")
                    pq.write_table(cleaned_tbl, out_path, compression="snappy")
                    commit_ops.append(
                        CommitOperationAdd(
                            path_in_repo=train_rel, path_or_fileobj=out_path
                        )
                    )
                    stats["shards_rewritten"] += 1
                    if os.path.exists(local_train):
                        os.remove(local_train)

            if apply_cleaning and commit_ops:
                _retry_hf_op(
                    lambda ops=commit_ops, bs=batch: api.create_commit(
                        repo_id=target_repo,
                        repo_type="dataset",
                        operations=ops,
                        commit_message=f"Clean train shards {bs[0]}..{bs[-1]}",
                        token=token,
                    ),
                    desc=f"clean {batch[0]}..{batch[-1]}",
                )

    return stats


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
