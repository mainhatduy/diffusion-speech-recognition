"""Evaluate vi-to-en Discrete Diffusion Speech Translation models.

Supports both the new pruned-tokenizer mmBERT-small prefix-fusion checkpoints
and the legacy v1 XLM-RoBERTa checkpoint (``aiai-laboratory/diffusion-speech-translation-from-vi-v1``)
on the same English validation samples and metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sacrebleu
import torch
from datasets import load_dataset
from huggingface_hub import HfFileSystem, hf_hub_download
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor

# Resolve project root and sibling scripts directory for reuse.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.join(PROJECT_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from eval_val import load_audio_from_bytes

from model.configuration_dlm import DiscreteDiffusionConfig
from model.modeling_dlm import (
    DiscreteDiffusionModel,
    build_window_rep_exempt_ids,
    decoder_out_t,
)
from model.pruned_tokenizer import VOCAB_MAP_FILENAME, PrunedTokenizer
from model.syllable_length_predictor import (
    compute_canvas_length,
    resolve_infer_buffer_params,
)

DEFAULT_REPO_ID = "aiai-laboratory/diffusion-speech-translation-from-vi-v1"
DEFAULT_DATASET_ID = "aiai-laboratory/vietspeech-validation-translated"
FLEURS_REPO_ID = "google/fleurs"
FLEURS_PARQUET_REVISION = "refs/convert/parquet"
ENGLISH_TASK_TOKEN = "<vi_en>"
_ADJ_REPEAT_TOKEN_RE = re.compile(r"\w+(?:['\u2019]\w+)*|[,;:!?]")
DURATION_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<8s", 0.0, 8.0),
    ("8-12s", 8.0, 12.0),
    ("12-16s", 12.0, 16.0),
    (">16s", 16.0, float("inf")),
)


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch.

    Args:
        seed: Integer random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_text(text: str) -> str:
    """Normalize text by lowercasing and stripping punctuation.

    Args:
        text: Input string to normalize.

    Returns:
        Lowercased, punctuation-removed, whitespace-collapsed string.
    """
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    normalized = normalized.replace("\u201c", '"').replace("\u201d", '"')
    normalized = normalized.replace("\u2013", "-").replace("\u2014", "-")
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def compute_bleu_scores(
    hyps: list[str], refs: list[str], tokenize: str = "13a"
) -> dict[str, float]:
    """Compute sacreBLEU corpus BLEU-1 through BLEU-4 scores.

    Args:
        hyps: Hypothesis strings.
        refs: Reference strings aligned with ``hyps``.
        tokenize: sacreBLEU tokenization method (default ``"13a"``).

    Returns:
        Dictionary mapping ``bleu-1``..``bleu-4`` to float scores in [0, 100].
    """
    if not hyps or not refs:
        return {f"bleu-{n}": 0.0 for n in (1, 2, 3, 4)}
    scores: dict[str, float] = {}
    for n in (1, 2, 3, 4):
        scores[f"bleu-{n}"] = float(
            sacrebleu.metrics.BLEU(tokenize=tokenize, max_ngram_order=n)
            .corpus_score(hyps, [refs])
            .score
        )
    return scores


def compute_chrfpp(hyps: list[str], refs: list[str]) -> float:
    """Compute sacreBLEU corpus chrF++ score (``word_order=2``).

    Args:
        hyps: Hypothesis strings.
        refs: Reference strings aligned with ``hyps``.

    Returns:
        Corpus chrF++ score in [0, 100].
    """
    if not hyps or not refs:
        return 0.0
    return float(sacrebleu.metrics.CHRF(word_order=2).corpus_score(hyps, [refs]).score)


def has_repeated_ngram(text: str, n: int = 3) -> bool:
    """Return True if any whitespace-delimited n-gram repeats inside ``text``.

    Args:
        text: Output text string.
        n: N-gram order to check (default 3).

    Returns:
        True when at least one n-gram occurs more than once in ``text``.
    """
    tokens = text.lower().split()
    if len(tokens) < n:
        return False
    seen: set[tuple[str, ...]] = set()
    for idx in range(len(tokens) - n + 1):
        gram = tuple(tokens[idx : idx + n])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def compute_repeat_rate(hyps: list[str], n: int = 3) -> float:
    """Compute the fraction of outputs containing a repeated n-gram.

    Args:
        hyps: List of hypothesis strings.
        n: N-gram order to check (default 3).

    Returns:
        Fraction in [0.0, 1.0]. Returns 0.0 for an empty input list.
    """
    if not hyps:
        return 0.0
    count = sum(1 for hyp in hyps if has_repeated_ngram(hyp, n=n))
    return count / len(hyps)


def has_adjacent_repeat(text: str) -> bool:
    """Return True if ``text`` has adjacent duplicate words or punctuation.

    Catches adjacent repeated words (e.g., ``"and and"``, ``"the the"``,
    ``"eat eat;"``) as well as repeated punctuation tokens such as ``",,"``.

    Args:
        text: Output text string.

    Returns:
        True when at least one adjacent token collision is present.
    """
    if not text:
        return False
    tokens = _ADJ_REPEAT_TOKEN_RE.findall(text.lower())
    return any(tokens[idx] == tokens[idx + 1] for idx in range(len(tokens) - 1))


def compute_adjacent_repeat_rate(hyps: list[str]) -> float:
    """Compute the fraction of outputs containing adjacent 1-gram repeats.

    Args:
        hyps: List of hypothesis strings.

    Returns:
        Fraction in [0.0, 1.0]. Returns 0.0 for an empty input list.
    """
    if not hyps:
        return 0.0
    count = sum(1 for hyp in hyps if has_adjacent_repeat(hyp))
    return count / len(hyps)


def count_vi_syllables(text: str) -> int:
    """Count Vietnamese syllables by normalizing NFC, stripping punctuation, and splitting.

    Args:
        text: Vietnamese transcript string.

    Returns:
        Number of whitespace-delimited syllables.
    """
    if not text:
        return 0
    normalized = unicodedata.normalize("NFC", text).lower()
    cleaned = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch for ch in normalized
    )
    return len([part for part in cleaned.split() if part])


def has_non_latin_char(text: str) -> bool:
    """Return True if ``text`` contains any non-Latin alphabetic character.

    ASCII and accented Latin letters (e.g., Vietnamese loanwords), digits,
    spaces, and punctuation are allowed. Characters from scripts such as CJK,
    Hangul, Cyrillic, Arabic, Greek, or Thai trigger this flag.

    Args:
        text: Output text string.

    Returns:
        True if at least one non-Latin letter is present.
    """
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if "LATIN" not in name:
                return True
    return False


def compute_non_latin_rate(hyps: list[str]) -> float:
    """Compute the fraction of outputs containing non-Latin letters.

    Args:
        hyps: List of hypothesis strings.

    Returns:
        Fraction in [0.0, 1.0]. Returns 0.0 for an empty input list.
    """
    if not hyps:
        return 0.0
    count = sum(1 for hyp in hyps if has_non_latin_char(hyp))
    return count / len(hyps)


def compute_cut_rate(cut_flags: list[bool]) -> float:
    """Compute the fraction of outputs cut by a too-short canvas.

    Args:
        cut_flags: Per-sample booleans indicating the last active canvas slot
            is neither EOS nor PAD.

    Returns:
        Fraction in [0.0, 1.0]. Returns 0.0 for an empty list.
    """
    if not cut_flags:
        return 0.0
    return sum(1 for flag in cut_flags if flag) / len(cut_flags)


def compute_length_stats(
    pred_lengths: list[int], ref_lengths: list[int]
) -> dict[str, float]:
    """Compute mean predicted length, mean reference length, and length ratio.

    Args:
        pred_lengths: Per-sample generated token counts.
        ref_lengths: Per-sample reference token counts.

    Returns:
        Dictionary with ``mean_pred_length``, ``mean_ref_length``, and
        ``length_ratio`` keys.
    """
    mean_pred = float(np.mean(pred_lengths)) if pred_lengths else 0.0
    mean_ref = float(np.mean(ref_lengths)) if ref_lengths else 0.0
    ratio = (mean_pred / mean_ref) if mean_ref > 0 else 0.0
    return {
        "mean_pred_length": mean_pred,
        "mean_ref_length": mean_ref,
        "length_ratio": float(ratio),
    }


def compute_metrics(
    hyps: list[str],
    refs: list[str],
    *,
    pred_lengths: list[int] | None = None,
    ref_lengths: list[int] | None = None,
    cut_flags: list[bool] | None = None,
    timed_times: list[float] | None = None,
    timed_audio_durations: list[float] | None = None,
    timed_tokens: int | None = None,
) -> dict[str, float]:
    """Compute the full evaluation metric dictionary for English outputs.

    Args:
        hyps: Decoded hypothesis strings.
        refs: Ground-truth reference strings.
        pred_lengths: Per-sample predicted token lengths.
        ref_lengths: Per-sample reference token lengths.
        cut_flags: Per-sample booleans for canvas truncation.
        timed_times: Per-sample inference durations in seconds (post warm-up).
        timed_audio_durations: Per-sample audio durations in seconds (post warm-up).
        timed_tokens: Total generated tokens across timed samples.

    Returns:
        Dictionary of BLEU (normalized & raw), chrF++, speed, length, and
        quality flag metrics.
    """
    norm_hyps = [normalize_text(h) for h in hyps]
    norm_refs = [normalize_text(r) for r in refs]

    norm_bleu = compute_bleu_scores(norm_hyps, norm_refs, tokenize="13a")
    raw_bleu = compute_bleu_scores(hyps, refs, tokenize="13a")
    chrfpp = compute_chrfpp(norm_hyps, norm_refs)
    chrfpp_raw = compute_chrfpp(hyps, refs)

    metrics: dict[str, float] = {
        "bleu-1": norm_bleu["bleu-1"],
        "bleu-2": norm_bleu["bleu-2"],
        "bleu-3": norm_bleu["bleu-3"],
        "bleu-4": norm_bleu["bleu-4"],
        "bleu-1-raw": raw_bleu["bleu-1"],
        "bleu-2-raw": raw_bleu["bleu-2"],
        "bleu-3-raw": raw_bleu["bleu-3"],
        "bleu-4-raw": raw_bleu["bleu-4"],
        "chrf++": chrfpp,
        "chrf++-raw": chrfpp_raw,
        "repeat_1gram_adj_rate": compute_adjacent_repeat_rate(hyps),
        "repeat_2gram_rate": compute_repeat_rate(hyps, n=2),
        "repeat_3gram_rate": compute_repeat_rate(hyps, n=3),
        "non_latin_rate": compute_non_latin_rate(hyps),
    }

    if pred_lengths is not None and ref_lengths is not None:
        metrics.update(compute_length_stats(pred_lengths, ref_lengths))
    else:
        metrics.update(
            {
                "mean_pred_length": 0.0,
                "mean_ref_length": 0.0,
                "length_ratio": 0.0,
            }
        )

    metrics["cut_rate"] = compute_cut_rate(cut_flags) if cut_flags is not None else 0.0

    if timed_times:
        total_time = float(sum(timed_times))
        avg_time = float(np.mean(timed_times))
        p50_ms = float(np.percentile(timed_times, 50) * 1000.0)
        p95_ms = float(np.percentile(timed_times, 95) * 1000.0)
        total_audio = float(sum(timed_audio_durations or []))
        rtf = (total_time / total_audio) if total_audio > 0 else 0.0
        total_tok = (
            timed_tokens if timed_tokens is not None else int(sum(pred_lengths or []))
        )
        tokens_per_sec = (total_tok / total_time) if total_time > 0 else 0.0
    else:
        avg_time = 0.0
        p50_ms = 0.0
        p95_ms = 0.0
        rtf = 0.0
        tokens_per_sec = 0.0

    metrics.update(
        {
            "avg_time_per_sample_sec": avg_time,
            "latency_p50_ms": p50_ms,
            "latency_p95_ms": p95_ms,
            "rtf": rtf,
            "tokens_per_sec": tokens_per_sec,
        }
    )
    return metrics


def compute_moonshine_num_frames(num_samples: int) -> int:
    """Compute MoonshineStreamingEncoder output frames (50 Hz) for a 16 kHz waveform.

    Matches ``_prepare_audio_batch`` (80-sample padding multiple) and
    ``MoonshineStreamingPreTrainedModel._get_feat_extract_output_lengths``.

    Args:
        num_samples: Raw waveform sample count at 16 kHz.

    Returns:
        Number of encoder output frames (0 when ``num_samples <= 0``).
    """
    if num_samples <= 0:
        return 0
    padded_samples = ((int(num_samples) + 79) // 80) * 80
    frames = padded_samples // 80
    frames = (frames - 1) // 2 + 1
    frames = (frames - 1) // 2 + 1
    return int(frames)


def compute_duration_bucket_metrics(
    hyps: list[str],
    refs: list[str],
    audio_durations: list[float],
    *,
    moonshine_frames: list[int] | None = None,
    pred_lengths: list[int] | None = None,
    ref_lengths: list[int] | None = None,
    cut_flags: list[bool] | None = None,
) -> list[dict[str, Any]]:
    """Compute evaluation metrics partitioned by standard audio duration buckets.

    Args:
        hyps: Decoded hypothesis strings.
        refs: Ground-truth reference strings.
        audio_durations: Per-sample audio durations in seconds.
        moonshine_frames: Optional per-sample Moonshine encoder frame counts.
        pred_lengths: Optional per-sample predicted token lengths.
        ref_lengths: Optional per-sample reference token lengths.
        cut_flags: Optional per-sample canvas truncation booleans.

    Returns:
        Ordered list of bucket summary dictionaries for ``<8s``, ``8-12s``,
        ``12-16s``, and ``>16s``.
    """
    bucket_rows: list[dict[str, Any]] = []
    for label, lo_sec, hi_sec in DURATION_BUCKETS:
        indices = [
            idx
            for idx, dur in enumerate(audio_durations)
            if lo_sec <= float(dur) < hi_sec
        ]
        if not indices:
            bucket_rows.append(
                {
                    "bucket": label,
                    "count": 0,
                    "mean_duration_sec": 0.0,
                    "mean_moonshine_frames": 0.0,
                    "bleu-4": 0.0,
                    "bleu-4-raw": 0.0,
                    "chrf++": 0.0,
                    "chrf++-raw": 0.0,
                    "repeat_1gram_adj_rate": 0.0,
                    "repeat_2gram_rate": 0.0,
                    "repeat_3gram_rate": 0.0,
                    "mean_pred_length": 0.0,
                    "mean_ref_length": 0.0,
                    "length_ratio": 0.0,
                    "cut_rate": 0.0,
                }
            )
            continue

        b_hyps = [hyps[i] for i in indices]
        b_refs = [refs[i] for i in indices]
        b_durs = [float(audio_durations[i]) for i in indices]
        b_frames = (
            [int(moonshine_frames[i]) for i in indices]
            if moonshine_frames is not None
            else [compute_moonshine_num_frames(round(d * 16000)) for d in b_durs]
        )
        b_pred = (
            [pred_lengths[i] for i in indices] if pred_lengths is not None else None
        )
        b_ref = [ref_lengths[i] for i in indices] if ref_lengths is not None else None
        b_cut = [cut_flags[i] for i in indices] if cut_flags is not None else None
        b_metrics = compute_metrics(
            b_hyps,
            b_refs,
            pred_lengths=b_pred,
            ref_lengths=b_ref,
            cut_flags=b_cut,
        )
        bucket_rows.append(
            {
                "bucket": label,
                "count": len(indices),
                "mean_duration_sec": float(np.mean(b_durs)),
                "mean_moonshine_frames": float(np.mean(b_frames)),
                **b_metrics,
            }
        )
    return bucket_rows


def split_audio_at_pauses(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16000,
    chunk_max_sec: float = 0.0,
    chunk_min_sec: float = 2.5,
) -> list[np.ndarray]:
    """Split a long waveform into chunks at lowest-energy pause frames.

    When ``chunk_max_sec <= 0`` or the clip fits inside ``chunk_max_sec``, the
    input waveform is returned untouched in a single-element list.

    Args:
        waveform: 1D float32 audio waveform array.
        sample_rate: Audio sample rate in Hz (default 16000).
        chunk_max_sec: Maximum chunk duration in seconds (``<= 0`` disables splitting).
        chunk_min_sec: Minimum target chunk duration in seconds.

    Returns:
        List of 1D waveform slices covering the original audio without gaps.
    """
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if chunk_max_sec <= 0.0 or arr.size == 0:
        return [arr]

    max_samples = max(2, round(float(chunk_max_sec) * sample_rate))
    if arr.size <= max_samples:
        return [arr]

    min_samples = max(1, round(max(0.0, float(chunk_min_sec)) * sample_rate))
    if min_samples >= max_samples:
        min_samples = max(1, max_samples // 2)

    hop = max(1, round(0.02 * sample_rate))  # 20 ms hop
    win = max(hop, round(0.04 * sample_rate))  # 40 ms window
    n_frames = max(1, 1 + max(0, arr.size - win) // hop)
    sq = np.square(arr, dtype=np.float64)
    cumsum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(n_frames) * hop
    ends = np.minimum(arr.size, starts + win)
    lengths = np.maximum(1, ends - starts)
    rms = np.sqrt(np.maximum(0.0, (cumsum[ends] - cumsum[starts]) / lengths))
    # Smooth over 5 frames (~100 ms) so isolated zero-crossings do not mimic pauses.
    if rms.size >= 5:
        kernel = np.ones(5, dtype=np.float64) / 5.0
        rms = np.convolve(rms, kernel, mode="same")
    frame_centers = (starts + ends) // 2

    chunks: list[np.ndarray] = []
    pos = 0
    total = arr.size
    while total - pos > max_samples:
        lo = pos + min_samples
        hi = min(pos + max_samples, total - min_samples)
        if lo > hi:
            split_idx = pos + (total - pos) // 2
        else:
            mask = (frame_centers >= lo) & (frame_centers <= hi)
            cand_indices = np.nonzero(mask)[0]
            if cand_indices.size == 0:
                split_idx = int(min(hi, max(lo, pos + int(0.75 * max_samples))))
            else:
                cand_rms = rms[cand_indices]
                min_rms = float(np.min(cand_rms))
                # Break ties (e.g. digital silence) near 0.75 * chunk_max_sec.
                tie_tol = min_rms + 1e-9
                best_mask = cand_rms <= tie_tol
                best_centers = frame_centers[cand_indices[best_mask]]
                target_center = pos + int(0.75 * max_samples)
                best_pos = int(np.argmin(np.abs(best_centers - target_center)))
                split_idx = int(best_centers[best_pos])
            split_idx = max(pos + 1, min(split_idx, total - 1))
        chunks.append(arr[pos:split_idx])
        pos = split_idx

    if pos < total:
        chunks.append(arr[pos:])
    return chunks


def compile_model_backbone(
    model: DiscreteDiffusionModel, *, compile_mode: str = "default"
) -> bool:
    """Compile the diffusion backbone with ``torch.compile`` for inference latency.

    Args:
        model: Loaded ``DiscreteDiffusionModel`` instance.
        compile_mode: ``torch.compile`` mode (e.g., ``"default"`` or ``"reduce-overhead"``).

    Returns:
        True when compilation was applied, False if the model exposes no backbone.
    """
    adapter = getattr(model, "backbone_adapter", None)
    if adapter is not None and hasattr(adapter, "compile_backbone"):
        adapter.compile_backbone(mode=compile_mode, dynamic=True)
        return True
    if hasattr(model, "model") and model.model is not None:
        model.model = torch.compile(model.model, mode=compile_mode, dynamic=True)
        return True
    return False


def _extract_fleurs_text(row: dict[str, Any]) -> str:
    """Return canonical non-empty text from a FLEURS row."""
    raw = str(row.get("raw_transcription") or "").strip()
    if raw:
        return raw
    return str(row.get("transcription") or "").strip()


def align_fleurs_vi2en_records(
    vi_rows: Iterable[dict[str, Any]],
    en_rows: Iterable[dict[str, Any]],
    *,
    split: str = "validation",
    decode_audio: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate English FLEURS utterances by sentence ID and join Vietnamese audio.

    Args:
        vi_rows: Iterable of ``vi_vn`` rows with ``id``, ``audio``, and text.
        en_rows: Iterable of ``en_us`` rows with ``id`` and text.
        split: Split name recorded in verification statistics.
        decode_audio: When True, decode every audio clip to verify integrity and
            measure exact duration in seconds.

    Returns:
        Tuple of ``(aligned_rows, verification_stats)``.
    """
    en_by_id: dict[int, str] = {}
    total_en_utterances = 0
    en_conflicting_ids: set[int] = set()
    for row in en_rows:
        total_en_utterances += 1
        utt_id = row.get("id")
        if utt_id is None:
            continue
        utt_id_int = int(utt_id)
        text = _extract_fleurs_text(row)
        if not text:
            continue
        existing = en_by_id.get(utt_id_int)
        if existing is None:
            en_by_id[utt_id_int] = text
        elif existing != text:
            en_conflicting_ids.add(utt_id_int)

    aligned: list[dict[str, Any]] = []
    total_vi_utterances = 0
    vi_ids: set[int] = set()
    retained_ids: set[int] = set()
    empty_audio_rows = 0
    empty_text_rows = 0
    unmatched_rows = 0
    durations: list[float] = []

    for row in vi_rows:
        total_vi_utterances += 1
        utt_id = row.get("id")
        if utt_id is None:
            unmatched_rows += 1
            continue
        utt_id_int = int(utt_id)
        vi_ids.add(utt_id_int)

        en_text = en_by_id.get(utt_id_int, "")
        if not en_text:
            unmatched_rows += 1
            continue

        vi_text = _extract_fleurs_text(row)
        if not vi_text:
            empty_text_rows += 1
            continue

        raw_audio = row.get("audio")
        if not isinstance(raw_audio, dict):
            empty_audio_rows += 1
            continue

        audio_bytes = raw_audio.get("bytes")
        audio_arr = raw_audio.get("array")
        if audio_bytes is not None and len(audio_bytes) > 0:
            if decode_audio:
                try:
                    waveform = load_audio_from_bytes(audio_bytes, target_sr=16000)
                except Exception:  # noqa: BLE001
                    empty_audio_rows += 1
                    continue
                if waveform.size == 0 or not np.isfinite(waveform).all():
                    empty_audio_rows += 1
                    continue
                dur_sec = float(len(waveform) / 16000.0)
            else:
                num_samples = row.get("num_samples")
                dur_sec = float(num_samples) / 16000.0 if num_samples else 0.0
            stored_audio: dict[str, Any] = {
                "bytes": bytes(audio_bytes),
                "path": str(
                    raw_audio.get("path") or row.get("path") or f"{utt_id_int}.wav"
                ),
            }
        elif audio_arr is not None:
            arr_np = np.asarray(audio_arr, dtype=np.float32)
            if arr_np.size == 0 or not np.isfinite(arr_np).all():
                empty_audio_rows += 1
                continue
            dur_sec = float(arr_np.shape[0] / 16000.0)
            stored_audio = {"array": arr_np}
        else:
            empty_audio_rows += 1
            continue

        retained_ids.add(utt_id_int)
        durations.append(dur_sec)
        aligned.append(
            {
                "id": utt_id_int,
                "audio": stored_audio,
                "vietnamese": vi_text,
                "english": en_text,
                "duration_sec": round(dur_sec, 4),
                "vi_syllable_count": count_vi_syllables(vi_text),
            }
        )

    matched_rate_retained = 1.0 if aligned else 0.0
    matched_rate_vi = (
        len(aligned) / total_vi_utterances if total_vi_utterances > 0 else 0.0
    )
    stats: dict[str, Any] = {
        "split": split,
        "total_vi_utterances": total_vi_utterances,
        "total_en_utterances": total_en_utterances,
        "unique_vi_ids": len(vi_ids),
        "unique_en_ids": len(en_by_id),
        "retained_utterances": len(aligned),
        "retained_unique_ids": len(retained_ids),
        "matched_rate_of_retained": matched_rate_retained,
        "matched_rate_of_vi": matched_rate_vi,
        "empty_audio_rows": empty_audio_rows,
        "empty_text_rows": empty_text_rows,
        "unmatched_rows": unmatched_rows,
        "en_conflicting_id_count": len(en_conflicting_ids),
        "audio_duration_min_sec": float(min(durations)) if durations else 0.0,
        "audio_duration_mean_sec": float(np.mean(durations)) if durations else 0.0,
        "audio_duration_max_sec": float(max(durations)) if durations else 0.0,
        "audio_duration_total_sec": float(sum(durations)) if durations else 0.0,
        "spot_check_samples": [
            {
                "id": r["id"],
                "vietnamese": r["vietnamese"],
                "english": r["english"],
                "duration_sec": r["duration_sec"],
            }
            for r in aligned[:5]
        ],
    }
    return aligned, stats


def _read_fleurs_parquet_rows(
    *,
    repo_id: str,
    lang: str,
    split: str,
    columns: list[str],
    revision: str,
) -> list[dict[str, Any]]:
    """Read FLEURS split columns from Hugging Face Parquet conversion revision."""
    rel_path = f"{lang}/{split}/0000.parquet"
    hf_fs_path = f"datasets/{repo_id}@{revision}/{rel_path}"
    try:
        fs = HfFileSystem()
        with fs.open(hf_fs_path, "rb") as f:
            table = pq.read_table(f, columns=columns)
    except Exception:  # noqa: BLE001
        local_parquet = hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset",
            revision=revision,
        )
        table = pq.read_table(local_parquet, columns=columns)
    return table.to_pylist()


def _write_fleurs_cache(
    cache_path: Path,
    stats_path: Path,
    rows: list[dict[str, Any]],
    stats: dict[str, Any],
) -> None:
    """Atomically write aligned FLEURS rows and verification stats to disk."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    audio_struct_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [
            ("id", pa.int32()),
            ("audio", audio_struct_type),
            ("vietnamese", pa.string()),
            ("english", pa.string()),
            ("duration_sec", pa.float32()),
            ("vi_syllable_count", pa.int32()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    tmp_parquet = cache_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_parquet)
    tmp_parquet.replace(cache_path)

    tmp_stats = stats_path.with_suffix(".json.tmp")
    tmp_stats.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp_stats.replace(stats_path)


def load_fleurs_vi2en_split(
    split: str,
    *,
    cache_dir: str | Path | None = None,
    repo_id: str = FLEURS_REPO_ID,
    revision: str = FLEURS_PARQUET_REVISION,
    force_rebuild: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load, align, verify, and optionally cache a Google FLEURS vi-to-en split.

    Args:
        split: Split name (``"validation"`` or ``"test"``).
        cache_dir: Optional directory for cached ``{split}.parquet`` and
            ``{split}_stats.json``.
        repo_id: Hugging Face dataset repository ID (default ``"google/fleurs"``).
        revision: Parquet revision on Hugging Face Hub.
        force_rebuild: Rebuild cache even if ``{split}.parquet`` already exists.

    Returns:
        Tuple of ``(aligned_rows, verification_stats)``.
    """
    cache_root = Path(cache_dir) if cache_dir is not None else None
    if cache_root is not None:
        cache_path = cache_root / f"{split}.parquet"
        stats_path = cache_root / f"{split}_stats.json"
        if cache_path.is_file() and not force_rebuild:
            rows = pq.read_table(cache_path).to_pylist()
            if stats_path.is_file():
                stats = json.loads(stats_path.read_text(encoding="utf-8"))
            else:
                durations = [float(r.get("duration_sec", 0.0)) for r in rows]
                stats = {
                    "split": split,
                    "retained_utterances": len(rows),
                    "retained_unique_ids": len({int(r["id"]) for r in rows}),
                    "matched_rate_of_retained": 1.0 if rows else 0.0,
                    "empty_audio_rows": 0,
                    "empty_text_rows": 0,
                    "audio_duration_min_sec": float(min(durations))
                    if durations
                    else 0.0,
                    "audio_duration_mean_sec": float(np.mean(durations))
                    if durations
                    else 0.0,
                    "audio_duration_max_sec": float(max(durations))
                    if durations
                    else 0.0,
                }
            return rows, stats

    en_rows = _read_fleurs_parquet_rows(
        repo_id=repo_id,
        lang="en_us",
        split=split,
        columns=["id", "raw_transcription", "transcription"],
        revision=revision,
    )
    vi_rows = _read_fleurs_parquet_rows(
        repo_id=repo_id,
        lang="vi_vn",
        split=split,
        columns=[
            "id",
            "audio",
            "raw_transcription",
            "transcription",
            "num_samples",
            "path",
        ],
        revision=revision,
    )
    aligned, stats = align_fleurs_vi2en_records(
        vi_rows, en_rows, split=split, decode_audio=True
    )
    if cache_root is not None:
        _write_fleurs_cache(
            cache_root / f"{split}.parquet",
            cache_root / f"{split}_stats.json",
            aligned,
            stats,
        )
    return aligned, stats


def load_eval_rows(
    dataset_id: str,
    split: str,
    *,
    limit: int = -1,
    fleurs_cache_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Load evaluation rows from cached Parquet, ``google/fleurs``, or HF Hub.

    Args:
        dataset_id: Dataset repo ID (e.g. ``"google/fleurs"``) or local directory
            containing ``{split}.parquet``.
        split: Split name (``"validation"`` or ``"test"``).
        limit: Maximum number of rows to return (``<= 0`` returns all rows).
        fleurs_cache_dir: Optional cache directory for aligned FLEURS splits.

    Returns:
        Tuple of ``(rows, optional_dataset_stats)``.
    """
    local_dir = Path(dataset_id)
    if local_dir.is_dir() and (local_dir / f"{split}.parquet").is_file():
        rows, stats = load_fleurs_vi2en_split(split, cache_dir=local_dir)
    elif dataset_id in (FLEURS_REPO_ID, "fleurs", "fleurs_vi2en"):
        rows, stats = load_fleurs_vi2en_split(split, cache_dir=fleurs_cache_dir)
    else:
        ds = load_dataset(dataset_id)[split]
        total = len(ds)
        eff_limit = total if limit <= 0 else min(limit, total)
        return [ds[i] for i in range(eff_limit)], None

    if limit > 0:
        rows = rows[: min(limit, len(rows))]
    return rows, stats


def _resolve_file(repo_id: str, filename: str) -> str:
    """Resolve a file path from a local directory or download it from HF Hub."""
    local_dir = Path(repo_id)
    if local_dir.is_dir():
        candidate = local_dir / filename
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Expected '{filename}' inside local checkpoint directory '{repo_id}'."
            )
        return str(candidate)
    return hf_hub_download(repo_id=repo_id, filename=filename)


def _has_vocab_map(repo_id: str) -> bool:
    """Check whether ``vocab_map.json`` exists locally or on Hugging Face Hub."""
    local_dir = Path(repo_id)
    if local_dir.is_dir():
        return (local_dir / VOCAB_MAP_FILENAME).is_file()
    try:
        hf_hub_download(repo_id=repo_id, filename=VOCAB_MAP_FILENAME)
        return True
    except Exception:  # noqa: BLE001
        return False


def _load_state_dict(repo_id: str) -> dict[str, torch.Tensor]:
    """Load model weights from safetensors or PyTorch binary checkpoint."""
    try:
        weights_path = _resolve_file(repo_id, "model.safetensors")
        return load_file(weights_path, device="cpu")
    except Exception:  # noqa: BLE001
        weights_path = _resolve_file(repo_id, "pytorch_model.bin")
        return torch.load(weights_path, map_location="cpu", weights_only=True)


def load_model_and_tokenizer(
    repo_id: str, device: str
) -> tuple[DiscreteDiffusionModel, Any, DiscreteDiffusionConfig, bool]:
    """Load a vi-to-en model and tokenizer from a local folder or HF repo.

    Supports both new pruned-tokenizer ModernBERT checkpoints (with
    ``vocab_map.json`` and prefix audio fusion) and legacy v1 XLM-RoBERTa
    checkpoints.

    Args:
        repo_id: Local checkpoint directory path or Hugging Face Hub repo ID.
        device: Target PyTorch device string (e.g., ``"cuda"``, ``"mps"``, ``"cpu"``).

    Returns:
        Tuple of ``(model, tokenizer, config, is_pruned_format)``.
    """
    config_path = _resolve_file(repo_id, "config.json")
    with open(config_path, encoding="utf-8") as f:
        config_dict = json.load(f)

    filtered_config = {
        k: v
        for k, v in config_dict.items()
        if not k.startswith("_")
        and k not in ("model_type", "transformers_version", "auto_map")
    }
    try:
        model_args_path = _resolve_file(repo_id, "model_args.json")
        with open(model_args_path, encoding="utf-8") as f:
            model_args_dict = json.load(f)
        for key in (
            "modernbert_local_attention",
            "audio_downsample_factor",
            "audio_projector_type",
        ):
            if key not in filtered_config and key in model_args_dict:
                filtered_config[key] = model_args_dict[key]
    except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
        _ = exc  # Legacy checkpoints without model_args.json use config.json defaults.
    except Exception as exc:  # noqa: BLE001
        print(f"[load_model_and_tokenizer] Warning reading model_args.json: {exc}")
    # Raw-audio evaluation always requires the audio encoder module to be loaded.
    if not filtered_config.get("load_audio_encoder", True):
        filtered_config["load_audio_encoder"] = True
        if not filtered_config.get("pretrained_audio_encoder", False):
            filtered_config["pretrained_audio_encoder"] = True
    config = DiscreteDiffusionConfig(**filtered_config)

    is_pruned = (
        getattr(config, "tokenizer_type", "auto") == "pruned"
        or (config.backbone_config or {}).get("model_type") == "modernbert"
        or _has_vocab_map(repo_id)
    )

    if is_pruned:
        tokenizer: Any = PrunedTokenizer.from_pretrained(repo_id)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            repo_id, trust_remote_code=True, use_fast=False
        )

    model = DiscreteDiffusionModel(config)
    state_dict = _load_state_dict(repo_id)
    if hasattr(model, "backbone_adapter") and model.backbone_adapter is not None:
        model.backbone_adapter.fix_tied_weights_in_state_dict(
            state_dict, prefix="model."
        )
    model.load_state_dict(state_dict, strict=False)
    if hasattr(model, "backbone_adapter") and model.backbone_adapter is not None:
        model.backbone_adapter.tie_weights()

    model = model.eval().to(device)
    if device.startswith("cuda"):
        model = model.to(torch.bfloat16)

    return model, tokenizer, config, is_pruned


def resolve_prefix_tokens(model: DiscreteDiffusionModel, tokenizer: Any) -> list[int]:
    """Resolve prompt prefix token IDs matching the model's training layout.

    ``StreamingVi2EnMmBertDataset`` places ``<vi_en>`` before ``BOS``
    (``[<vi_en>, BOS]``) for pruned ModernBERT / ``vi2en_mmbert`` models,
    whereas legacy XLM-RoBERTa multitask checkpoints (``v1``) place ``BOS``
    before ``<vi_en>`` (``[BOS, <vi_en>]``).

    Args:
        model: Loaded ``DiscreteDiffusionModel`` instance.
        tokenizer: Tokenizer (standard HF or ``PrunedTokenizer``).

    Returns:
        Two-element list of prefix token IDs ``[pos0_id, pos1_id]``.

    Raises:
        RuntimeError: If ``bos_token_id`` or ``<vi_en>`` is missing from ``tokenizer``.
    """
    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        raise RuntimeError("Tokenizer is missing bos_token_id.")
    task_id = tokenizer.convert_tokens_to_ids(ENGLISH_TASK_TOKEN)
    if task_id is None or task_id == tokenizer.unk_token_id:
        raise RuntimeError(
            f"Task token '{ENGLISH_TASK_TOKEN}' was not found in tokenizer vocab."
        )

    cfg = getattr(model, "config", None)
    adapter = getattr(model, "backbone_adapter", None)
    is_mmbert_vi2en = (
        isinstance(tokenizer, PrunedTokenizer)
        or getattr(cfg, "tokenizer_type", "auto") == "pruned"
        or getattr(cfg, "dataset_type", "") == "vi2en_mmbert"
        or (adapter is not None and getattr(adapter, "model_type", "") == "modernbert")
    )
    return (
        [int(task_id), int(bos_id)] if is_mmbert_vi2en else [int(bos_id), int(task_id)]
    )


def _build_canvases(
    *,
    model: DiscreteDiffusionModel,
    tokenizer: Any,
    batch_rows: list[dict[str, Any]],
    batch_durations: list[float],
    prefix: list[int],
    length_mode: str,
    length_beam: int,
    max_length: int,
    device: str,
    audio_features: torch.Tensor | None = None,
    audio_attention_mask: torch.Tensor | None = None,
    precomputed_audio_embeds: torch.Tensor | None = None,
    precomputed_audio_mask: torch.Tensor | None = None,
    mbr: int = 1,
    infer_buffer_ratio: float | None = None,
    infer_buffer_min: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Construct padded initial diffusion canvases and masks for a batch.

    Args:
        model: Loaded ``DiscreteDiffusionModel``.
        tokenizer: Tokenizer (standard HF or ``PrunedTokenizer``).
        batch_rows: Sample rows containing ``"english"`` references.
        batch_durations: Audio durations in seconds for each row.
        prefix: Prompt prefix token IDs (e.g., ``[task_id, bos_id]`` for mmBERT
            or ``[bos_id, task_id]`` for legacy v1).
        length_mode: One of ``"oracle"``, ``"predicted"``, or ``"syllable"``.
        length_beam: Beam size when ``length_mode == "predicted"``.
        max_length: Maximum canvas length for ``"syllable"`` mode.
        device: Target PyTorch device string.
        audio_features: Optional raw audio feature tensor ``[B, L]`` passed to
            ``initialize_decode_samples`` for syllable length prediction.
        audio_attention_mask: Optional raw audio attention mask ``[B, L]``.
        precomputed_audio_embeds: Optional precomputed audio encoder states.
        precomputed_audio_mask: Optional precomputed audio frame mask.
        mbr: Minimum Bayes Risk sample multiplicity per beam.
        infer_buffer_ratio: Optional override for multiplicative buffer ratio.
        infer_buffer_min: Optional override for additive minimum buffer slots.

    Returns:
        Tuple of ``(canvas, partial_mask, active_lengths, ref_token_lengths)``.
    """
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    use_buffer = model._is_train_buffer_enabled()
    mbr_count = max(1, int(mbr))

    ref_token_lengths = [
        len(tokenizer.encode(row["english"].strip(), add_special_tokens=False))
        for row in batch_rows
    ]

    if length_mode == "predicted":
        src_tokens = torch.tensor(
            [prefix for _ in batch_rows], dtype=torch.long, device=device
        )
        prefix_masks = torch.ones_like(src_tokens, dtype=torch.bool)
        partial_mask, init_state = model.initialize_decode_samples(
            src_tokens,
            prefix_masks,
            prefix_masks,
            oracle_length=False,
            length_beam=length_beam,
            mbr=mbr_count,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
            precomputed_audio_embeds=precomputed_audio_embeds,
            precomputed_audio_mask=precomputed_audio_mask,
            infer_buffer_ratio=infer_buffer_ratio,
            infer_buffer_min=infer_buffer_min,
        )
        canvas = init_state.output_tokens
        active_lengths = [
            int((canvas[i].ne(pad_id) | partial_mask[i]).sum().item())
            for i in range(canvas.size(0))
        ]
        # Replicate ref_token_lengths across length_beam * mbr candidates.
        expanded_refs: list[int] = []
        repeat_factor = max(1, int(length_beam)) * mbr_count
        for ref_len in ref_token_lengths:
            expanded_refs.extend([ref_len] * repeat_factor)
        return canvas, partial_mask, active_lengths, expanded_refs

    sequences: list[torch.Tensor] = []
    prefix_lengths: list[int] = []
    active_lengths = []
    expanded_refs = []
    for idx, ref_len in enumerate(ref_token_lengths):
        if length_mode == "oracle":
            given_len = max(1, ref_len)
        elif length_mode == "syllable":
            given_len = max(5, min(max_length, int(batch_durations[idx] * 4.0)))
        else:
            raise ValueError(f"Unsupported length_mode: {length_mode}")

        if use_buffer:
            if infer_buffer_ratio is not None or infer_buffer_min is not None:
                ratio, buf_min, max_tgt = resolve_infer_buffer_params(
                    model,
                    infer_buffer_ratio=infer_buffer_ratio,
                    infer_buffer_min=infer_buffer_min,
                )
                total_len = compute_canvas_length(
                    given_len,
                    infer_buffer_ratio=ratio,
                    infer_buffer_min=buf_min,
                    max_target_len=max_tgt,
                )
                seq = prefix + [mask_id] * total_len
            else:
                buf_len = model._compute_buffer_length(given_len)
                seq = prefix + [mask_id] * (given_len + buf_len)
        else:
            seq = prefix + [mask_id] * given_len + [eos_id]

        for _ in range(mbr_count):
            sequences.append(torch.tensor(seq, dtype=torch.long))
            prefix_lengths.append(len(prefix))
            active_lengths.append(len(seq))
            expanded_refs.append(ref_len)

    canvas = torch.nn.utils.rnn.pad_sequence(
        sequences, batch_first=True, padding_value=pad_id
    ).to(device)
    prefix_len_tensor = torch.tensor(prefix_lengths, dtype=torch.long, device=device)
    position_ids = (
        torch.arange(canvas.size(1), device=device)
        .unsqueeze(0)
        .expand(canvas.size(0), -1)
    )
    partial_mask = position_ids < prefix_len_tensor.unsqueeze(1)
    # Keep prefix tokens unmasked explicitly (pad_id never appears in prefix).
    _ = bos_id
    return canvas, partial_mask, active_lengths, expanded_refs


def _score_candidate(
    out_tokens: torch.Tensor,
    out_scores: torch.Tensor,
    partial_mask: torch.Tensor,
    active_len: int,
    tokenizer: Any,
) -> float:
    """Compute mean log-probability over generated content tokens before EOS/PAD."""
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    seq = out_tokens[:active_len]
    sc = out_scores[:active_len]
    p_mask = partial_mask[:active_len]
    stop_mask = (~p_mask) & ((seq == eos_id) | (seq == pad_id))
    stop_positions = stop_mask.nonzero(as_tuple=True)[0]
    if len(stop_positions) > 0:
        first_stop = int(stop_positions[0].item())
        seq = seq[:first_stop]
        sc = sc[:first_stop]
        p_mask = p_mask[:first_stop]
    keep_mask = seq.ne(pad_id) & seq.ne(bos_id) & seq.ne(eos_id) & (~p_mask)
    cand_scores = sc[keep_mask]
    finite_scores = cand_scores[torch.isfinite(cand_scores)]
    if finite_scores.numel() == 0:
        return -float("inf")
    return float(finite_scores.mean().item())


def _select_candidate_index(
    *,
    decoder_out: decoder_out_t,
    partial_mask: torch.Tensor,
    active_lengths: list[int],
    base: int,
    beam_factor: int,
    tokenizer: Any,
    mbr_mode: str = "score",
) -> int:
    """Select the winning candidate index among ``[base, base + beam_factor)``."""
    cand_scores = [
        _score_candidate(
            decoder_out.output_tokens[base + j],
            decoder_out.output_scores[base + j],
            partial_mask[base + j],
            active_lengths[base + j],
            tokenizer,
        )
        for j in range(beam_factor)
    ]
    if mbr_mode == "consensus" and beam_factor > 1:
        cand_texts = [
            _finalize_output(
                decoder_out.output_tokens[base + j],
                partial_mask[base + j],
                active_lengths[base + j],
                tokenizer,
            )[0]
            for j in range(beam_factor)
        ]
        chrf = sacrebleu.metrics.CHRF(word_order=2)
        best_j = 0
        best_key = (-float("inf"), -float("inf"))
        for j in range(beam_factor):
            if not cand_texts[j]:
                avg_sim = 0.0
            else:
                sims = [
                    float(chrf.sentence_score(cand_texts[j], [cand_texts[k]]).score)
                    for k in range(beam_factor)
                    if k != j and cand_texts[k]
                ]
                avg_sim = float(np.mean(sims)) if sims else 0.0
            key = (avg_sim, cand_scores[j])
            if key > best_key:
                best_key = key
                best_j = j
        return base + best_j

    best_j = int(np.argmax(cand_scores))
    return base + best_j


def _finalize_output(
    out_tokens: torch.Tensor,
    partial_mask: torch.Tensor,
    active_len: int,
    tokenizer: Any,
) -> tuple[str, int, bool]:
    """Extract decoded text, token length, and truncation flag for one sample.

    Args:
        out_tokens: 1D tensor of generated token IDs for one sequence.
        partial_mask: 1D boolean mask marking prefix tokens.
        active_len: Number of active slots (prefix + canvas) before batch padding.
        tokenizer: Tokenizer used for decoding.

    Returns:
        Tuple of ``(decoded_text, gen_token_count, is_cut)``.
    """
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    seq = out_tokens[:active_len]
    p_mask = partial_mask[:active_len]

    # Truncated if the last active canvas slot is neither EOS nor PAD.
    is_cut = False
    if active_len > int(p_mask.sum().item()):
        last_tok = int(seq[-1].item())
        is_cut = last_tok not in (eos_id, pad_id)

    # Cut at the first EOS or PAD among non-prefix positions (matches PR #6).
    stop_mask = (~p_mask) & ((seq == eos_id) | (seq == pad_id))
    stop_positions = stop_mask.nonzero(as_tuple=True)[0]
    if len(stop_positions) > 0:
        first_stop = int(stop_positions[0].item())
        seq = seq[:first_stop]
        p_mask = p_mask[:first_stop]

    keep_mask = seq.ne(pad_id) & seq.ne(bos_id) & seq.ne(eos_id) & (~p_mask)
    gen_tokens = seq[keep_mask]
    pred_text = tokenizer.decode(gen_tokens.cpu(), skip_special_tokens=True).strip()
    return pred_text, len(gen_tokens), is_cut


def _sync_device(device: str) -> None:
    """Synchronize CUDA device before/after timing measurements."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _prepare_audio_batch(
    *,
    batch_rows: list[dict[str, Any]],
    feature_extractor: Any,
    device: str,
    batch_start: int = 0,
) -> tuple[list[dict[str, Any]], list[float], torch.Tensor | None, torch.Tensor | None]:
    """Decode raw audio waveforms and collate padded input tensors for a batch."""
    batch_waveforms: list[np.ndarray] = []
    batch_durations: list[float] = []
    valid_rows: list[dict[str, Any]] = []

    for row in batch_rows:
        try:
            raw_audio = row["audio"]
            if isinstance(raw_audio, dict) and raw_audio.get("bytes") is not None:
                waveform = load_audio_from_bytes(raw_audio["bytes"], target_sr=16000)
            elif isinstance(raw_audio, dict) and raw_audio.get("array") is not None:
                waveform = np.asarray(raw_audio["array"], dtype=np.float32)
            else:
                raise ValueError("Unsupported audio format in dataset row.")
            batch_waveforms.append(waveform)
            batch_durations.append(len(waveform) / 16000.0)
            valid_rows.append(row)
        except Exception as exc:  # noqa: BLE001
            print(f"\nFailed to load audio near index {batch_start}: {exc}. Skipping.")

    if not valid_rows:
        return [], [], None, None

    max_audio_len = max(w.shape[0] for w in batch_waveforms)
    padded_audio_len = ((max_audio_len + 79) // 80) * 80
    audio_values = torch.zeros(len(batch_waveforms), padded_audio_len, device=device)
    audio_attention_mask = torch.zeros(
        len(batch_waveforms), padded_audio_len, dtype=torch.long, device=device
    )
    for idx, waveform in enumerate(batch_waveforms):
        audio_inputs = feature_extractor(
            waveform, sampling_rate=16000, return_tensors="pt"
        )
        raw_val = audio_inputs.input_values.to(device)[0]
        audio_values[idx, : raw_val.size(0)] = raw_val
        audio_attention_mask[idx, : raw_val.size(0)] = 1

    if device.startswith("cuda"):
        audio_values = audio_values.to(torch.bfloat16)

    return valid_rows, batch_durations, audio_values, audio_attention_mask


def evaluate_syllable_length_on_rows(
    *,
    model: DiscreteDiffusionModel,
    tokenizer: Any,
    feature_extractor: Any,
    rows: list[dict[str, Any]],
    device: str,
    batch_size: int = 32,
    infer_buffer_ratio: float | None = None,
    infer_buffer_min: int | None = None,
) -> dict[str, Any] | None:
    """Evaluate ``SyllableLengthPredictor`` accuracy and canvas coverage on raw audio rows."""
    predictor = getattr(model, "syllable_length_predictor", None)
    if predictor is None or not rows:
        return None

    ratio, buf_min, max_tgt = resolve_infer_buffer_params(
        model,
        infer_buffer_ratio=infer_buffer_ratio,
        infer_buffer_min=infer_buffer_min,
    )
    pred_param = next(predictor.parameters())
    pred_syl_list: list[int] = []
    true_syl_list: list[int] = []
    pred_en_list: list[int] = []
    true_en_list: list[int] = []
    durations_list: list[float] = []
    frames_list: list[int] = []

    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : min(start + batch_size, len(rows))]
            valid_rows, batch_durations, audio_values, audio_attention_mask = (
                _prepare_audio_batch(
                    batch_rows=batch_rows,
                    feature_extractor=feature_extractor,
                    device=device,
                    batch_start=start,
                )
            )
            if not valid_rows or audio_values is None:
                continue
            audio_embeds, audio_mask = model.encode_audio_for_length(
                audio_features=audio_values,
                audio_attention_mask=audio_attention_mask,
            )
            outputs = predictor(
                audio_embeds.to(device=pred_param.device, dtype=pred_param.dtype),
                audio_mask.to(device=pred_param.device),
                true_syllable_count=None,
            )
            pred_syl_list.extend(outputs["pred_syllable_count"].detach().cpu().tolist())
            pred_en_list.extend(outputs["pred_en_len"].detach().cpu().tolist())
            durations_list.extend(batch_durations)
            frames_list.extend(audio_mask.sum(dim=-1).detach().cpu().tolist())
            for r in valid_rows:
                true_en_list.append(
                    len(
                        tokenizer.encode(r["english"].strip(), add_special_tokens=False)
                    )
                )
                if r.get("vi_syllable_count") is not None:
                    true_syl_list.append(int(r["vi_syllable_count"]))
                elif r.get("vietnamese") or r.get("vi_text"):
                    vi_txt = str(r.get("vietnamese") or r.get("vi_text") or "")
                    true_syl_list.append(count_vi_syllables(vi_txt))

    if not pred_en_list:
        return None

    pred_en_arr = np.asarray(pred_en_list, dtype=np.int64)
    true_en_arr = np.asarray(true_en_list, dtype=np.int64)
    required = true_en_arr + 1

    def _cov_and_waste(r: float, m: int) -> tuple[float, float]:
        canvas = np.array(
            [
                compute_canvas_length(
                    int(p),
                    infer_buffer_ratio=r,
                    infer_buffer_min=m,
                    max_target_len=max_tgt,
                )
                for p in pred_en_arr
            ],
            dtype=np.int64,
        )
        return float(np.mean(canvas >= required)), float(np.mean(canvas - required))

    raw_cov, raw_waste = _cov_and_waste(0.0, 1)
    def_cov, def_waste = _cov_and_waste(0.1, 2)
    cal_cov, cal_waste = _cov_and_waste(ratio, buf_min)

    result: dict[str, Any] = {
        "num_samples": int(pred_en_arr.size),
        "en_mae": float(np.mean(np.abs(pred_en_arr - true_en_arr))),
        "mean_pred_en_len": float(np.mean(pred_en_arr)),
        "mean_true_en_len": float(np.mean(true_en_arr)),
        "raw_coverage": raw_cov,
        "raw_mean_wasted_slots": raw_waste,
        "default_ratio": 0.1,
        "default_min": 2,
        "default_coverage": def_cov,
        "default_mean_wasted_slots": def_waste,
        "infer_buffer_ratio": float(ratio),
        "infer_buffer_min": int(buf_min),
        "calibrated_coverage": cal_cov,
        "calibrated_mean_wasted_slots": cal_waste,
    }
    if len(true_syl_list) == len(pred_syl_list):
        pred_syl_arr = np.asarray(pred_syl_list, dtype=np.int64)
        true_syl_arr = np.asarray(true_syl_list, dtype=np.int64)
        syl_err = np.abs(pred_syl_arr - true_syl_arr)
        result.update(
            {
                "syl_mae": float(np.mean(syl_err)),
                "syl_exact_acc": float(np.mean(syl_err == 0)),
                "syl_acc_pm1": float(np.mean(syl_err <= 1)),
                "syl_acc_pm2": float(np.mean(syl_err <= 2)),
            }
        )

    duration_buckets: list[dict[str, Any]] = []
    has_syl = len(true_syl_list) == len(pred_syl_list)
    for label, lo_sec, hi_sec in DURATION_BUCKETS:
        b_idx = [
            idx
            for idx, dur in enumerate(durations_list)
            if lo_sec <= float(dur) < hi_sec
        ]
        if not b_idx:
            duration_buckets.append(
                {
                    "bucket": label,
                    "count": 0,
                    "mean_duration_sec": 0.0,
                    "mean_moonshine_frames": 0.0,
                    "en_mae": 0.0,
                    "mean_pred_en_len": 0.0,
                    "mean_true_en_len": 0.0,
                    "raw_coverage": 0.0,
                    "calibrated_coverage": 0.0,
                    "calibrated_mean_wasted_slots": 0.0,
                    **({"syl_mae": 0.0} if has_syl else {}),
                }
            )
            continue
        b_pred = pred_en_arr[b_idx]
        b_true = true_en_arr[b_idx]
        b_req = b_true + 1
        b_raw_canvas = np.array(
            [
                compute_canvas_length(
                    int(p),
                    infer_buffer_ratio=0.0,
                    infer_buffer_min=1,
                    max_target_len=max_tgt,
                )
                for p in b_pred
            ],
            dtype=np.int64,
        )
        b_cal_canvas = np.array(
            [
                compute_canvas_length(
                    int(p),
                    infer_buffer_ratio=ratio,
                    infer_buffer_min=buf_min,
                    max_target_len=max_tgt,
                )
                for p in b_pred
            ],
            dtype=np.int64,
        )
        b_entry: dict[str, Any] = {
            "bucket": label,
            "count": len(b_idx),
            "mean_duration_sec": float(np.mean([durations_list[i] for i in b_idx])),
            "mean_moonshine_frames": float(np.mean([frames_list[i] for i in b_idx])),
            "en_mae": float(np.mean(np.abs(b_pred - b_true))),
            "mean_pred_en_len": float(np.mean(b_pred)),
            "mean_true_en_len": float(np.mean(b_true)),
            "raw_coverage": float(np.mean(b_raw_canvas >= b_req)),
            "calibrated_coverage": float(np.mean(b_cal_canvas >= b_req)),
            "calibrated_mean_wasted_slots": float(np.mean(b_cal_canvas - b_req)),
        }
        if has_syl:
            b_syl_err = np.abs(
                np.asarray([pred_syl_list[i] for i in b_idx], dtype=np.int64)
                - np.asarray([true_syl_list[i] for i in b_idx], dtype=np.int64)
            )
            b_entry["syl_mae"] = float(np.mean(b_syl_err))
        duration_buckets.append(b_entry)
    result["duration_buckets"] = duration_buckets
    return result


def _extract_waveform(raw_audio: Any) -> np.ndarray:
    """Decode raw dataset audio dict into a 16 kHz float32 mono waveform."""
    if isinstance(raw_audio, dict) and raw_audio.get("bytes") is not None:
        return load_audio_from_bytes(raw_audio["bytes"], target_sr=16000)
    if isinstance(raw_audio, dict) and raw_audio.get("array") is not None:
        return np.asarray(raw_audio["array"], dtype=np.float32)
    raise ValueError("Unsupported audio format in dataset row.")


def _decode_audio_batch(
    *,
    model: DiscreteDiffusionModel,
    tokenizer: Any,
    valid_rows: list[dict[str, Any]],
    batch_durations: list[float],
    audio_values: torch.Tensor,
    audio_attention_mask: torch.Tensor,
    prefix: list[int],
    length_mode: str,
    length_beam: int,
    max_length: int,
    device: str,
    iterations: int,
    strategy: str,
    temperature: float,
    argmax_decoding: bool | None,
    dedup_adjacent: bool,
    dedup_prob_gap: float,
    adjacent_rep_penalty: float,
    ngram_rep_penalty: float,
    ngram_size: int,
    window_rep_penalty: float,
    rep_window_size: int,
    window_rep_exempt_ids: set[int] | None,
    polish_steps: int,
    polish_ratio: float,
    mbr: int,
    mbr_mode: str,
    infer_buffer_ratio: float | None,
    infer_buffer_min: int | None,
    cache_audio_embeds: bool,
    extra_denoise_kwargs: dict[str, Any],
) -> tuple[list[str], list[int], list[bool], list[int], list[int], float]:
    """Encode audio and run iterative diffusion decoding for one prepared batch."""
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id

    use_cached_audio = (
        cache_audio_embeds
        and getattr(model, "audio_encoder", None) is not None
        and getattr(model, "has_audio_encoder", False)
    )

    _sync_device(device)
    start_time = time.perf_counter()

    precomp_embeds = None
    precomp_mask = None
    if use_cached_audio:
        with torch.no_grad():
            audio_outputs = model.audio_encoder(
                audio_values, attention_mask=audio_attention_mask
            )
            precomp_embeds = audio_outputs.last_hidden_state
            if (
                hasattr(audio_outputs, "attention_mask")
                and audio_outputs.attention_mask is not None
            ):
                precomp_mask = audio_outputs.attention_mask.int()
            elif audio_attention_mask is not None:
                precomp_mask = model.audio_encoder._get_feature_vector_attention_mask(
                    precomp_embeds.size(1), audio_attention_mask
                ).int()
            else:
                precomp_mask = torch.ones(
                    precomp_embeds.size(0),
                    precomp_embeds.size(1),
                    dtype=torch.int,
                    device=precomp_embeds.device,
                )

    canvas, partial_mask, active_lengths, batch_ref_lens = _build_canvases(
        model=model,
        tokenizer=tokenizer,
        batch_rows=valid_rows,
        batch_durations=batch_durations,
        prefix=prefix,
        length_mode=length_mode,
        length_beam=length_beam,
        max_length=max_length,
        device=device,
        audio_features=None if use_cached_audio else audio_values,
        audio_attention_mask=None if use_cached_audio else audio_attention_mask,
        precomputed_audio_embeds=precomp_embeds,
        precomputed_audio_mask=precomp_mask,
        mbr=mbr,
        infer_buffer_ratio=infer_buffer_ratio,
        infer_buffer_min=infer_buffer_min,
    )

    beam_factor = (
        length_beam if (length_mode == "predicted" and length_beam > 1) else 1
    ) * max(1, int(mbr))
    if beam_factor > 1:
        if use_cached_audio and precomp_embeds is not None:
            precomp_embeds = precomp_embeds.repeat_interleave(beam_factor, dim=0)
            if precomp_mask is not None:
                precomp_mask = precomp_mask.repeat_interleave(beam_factor, dim=0)
        else:
            audio_values = audio_values.repeat_interleave(beam_factor, dim=0)
            if audio_attention_mask is not None:
                audio_attention_mask = audio_attention_mask.repeat_interleave(
                    beam_factor, dim=0
                )

    non_fixed_sym_masks = (
        canvas.ne(pad_id) & canvas.ne(bos_id) & canvas.ne(eos_id) & ~partial_mask
    )
    output_scores = torch.zeros_like(canvas, dtype=torch.float32)
    output_mask = canvas.eq(mask_id)

    if not use_cached_audio:
        _sync_device(device)
        start_time = time.perf_counter()

    decoder_out = decoder_out_t(
        output_tokens=canvas.clone(),
        output_scores=output_scores,
        output_masks=output_mask,
        non_fixed_sym_masks=non_fixed_sym_masks,
        attn=None,
        step=0,
        max_step=iterations,
        history=None,
    )
    audio_kw = (
        {
            "precomputed_audio_embeds": precomp_embeds,
            "precomputed_audio_mask": precomp_mask,
        }
        if use_cached_audio
        else {
            "audio_features": audio_values,
            "audio_attention_mask": audio_attention_mask,
        }
    )
    with torch.no_grad():
        for _ in range(iterations):
            decoder_out = model.denoise_step(
                decoder_out,
                partial_mask,
                temperature=temperature,
                strategy=strategy,
                **audio_kw,
                **extra_denoise_kwargs,
            )
        if polish_steps > 0 and getattr(model, "remask_head", None) is None:
            polish_extra = (
                {
                    "window_rep_penalty": window_rep_penalty,
                    "rep_window_size": rep_window_size,
                    "window_rep_exempt_ids": window_rep_exempt_ids,
                }
                if window_rep_penalty > 1.0
                else {}
            )
            decoder_out = model.polish_decode_state(
                decoder_out,
                partial_mask,
                polish_steps=polish_steps,
                polish_ratio=polish_ratio,
                temperature=temperature,
                argmax_decoding=argmax_decoding,
                dedup_adjacent=dedup_adjacent,
                dedup_prob_gap=dedup_prob_gap,
                adjacent_rep_penalty=adjacent_rep_penalty,
                ngram_rep_penalty=ngram_rep_penalty,
                ngram_size=ngram_size,
                **polish_extra,
                **audio_kw,
            )

    _sync_device(device)
    elapsed_time = time.perf_counter() - start_time

    pred_texts: list[str] = []
    gen_lens: list[int] = []
    cuts: list[bool] = []
    picked_refs: list[int] = []
    for i in range(len(valid_rows)):
        if beam_factor > 1:
            pick = _select_candidate_index(
                decoder_out=decoder_out,
                partial_mask=partial_mask,
                active_lengths=active_lengths,
                base=i * beam_factor,
                beam_factor=beam_factor,
                tokenizer=tokenizer,
                mbr_mode=mbr_mode,
            )
        else:
            pick = i
        pred_text, gen_len, is_cut = _finalize_output(
            decoder_out.output_tokens[pick],
            partial_mask[pick],
            active_lengths[pick],
            tokenizer,
        )
        pred_texts.append(pred_text)
        gen_lens.append(gen_len)
        cuts.append(is_cut)
        picked_refs.append(batch_ref_lens[pick])

    return pred_texts, gen_lens, cuts, picked_refs, elapsed_time


def run_evaluation(
    *,
    model: DiscreteDiffusionModel,
    tokenizer: Any,
    feature_extractor: Any,
    rows: list[dict[str, Any]],
    device: str,
    batch_size: int = 16,
    iterations: int = 10,
    strategy: str = "reparam-uncond-deterministic-cosine",
    length_mode: str = "predicted",
    length_beam: int = 1,
    max_length: int = 64,
    warmup_batches: int = 1,
    show_progress: bool = True,
    temperature: float = 1.0,
    confidence_criterion: str = "log_prob",
    argmax_decoding: bool | None = None,
    temperature_annealing: bool = False,
    remask_ratio: float = 0.0,
    dedup_adjacent: bool = False,
    dedup_prob_gap: float = 0.5,
    adjacent_rep_penalty: float = 1.0,
    ngram_rep_penalty: float = 1.0,
    ngram_size: int = 2,
    window_rep_penalty: float = 1.0,
    rep_window_size: int = 8,
    polish_steps: int = 0,
    polish_ratio: float = 0.15,
    mbr: int = 1,
    mbr_mode: str = "score",
    infer_buffer_ratio: float | None = None,
    infer_buffer_min: int | None = None,
    cache_audio_embeds: bool = False,
    chunk_max_sec: float = 0.0,
    chunk_min_sec: float = 2.5,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run batched English vi-to-en evaluation over dataset rows.

    Args:
        model: Loaded ``DiscreteDiffusionModel`` in eval mode on ``device``.
        tokenizer: Tokenizer (standard HF or ``PrunedTokenizer``).
        feature_extractor: Audio feature extractor returning ``input_values``.
        rows: Ordered list of sample dicts containing ``"audio"`` (bytes) and
            ``"english"`` reference text.
        device: Target PyTorch device string.
        batch_size: Evaluation batch size.
        iterations: Number of diffusion denoising steps.
        strategy: Decoding strategy string.
        length_mode: One of ``"oracle"``, ``"predicted"``, or ``"syllable"``.
        length_beam: Beam count for ``length_mode == "predicted"``.
        max_length: Max target canvas length for ``"syllable"`` mode.
        warmup_batches: Number of initial batches excluded from speed metrics.
        show_progress: Whether to display a tqdm progress bar.
        temperature: Sampling temperature (used when ``argmax_decoding=False``).
        confidence_criterion: Unmasking confidence criterion (``"log_prob"``,
            ``"margin"``, or ``"neg_entropy"``).
        argmax_decoding: Optional override for ``model.config.argmax_decoding``.
        temperature_annealing: Linearly anneal sampling temperature across steps.
        remask_ratio: ReMDM-style active remasking ratio at intermediate steps.
        dedup_adjacent: Re-mask adjacent duplicate tokens during denoising and
            resolve collisions on the final step.
        dedup_prob_gap: Max probability gap for final-step adjacent dedup.
        adjacent_rep_penalty: Logit repetition penalty against immediate neighbors.
        ngram_rep_penalty: Logit repetition penalty against repeated n-grams.
        ngram_size: N-gram order for ``ngram_rep_penalty``.
        window_rep_penalty: Logit repetition penalty (>1.0) against repeated
            non-stopword content tokens within ``rep_window_size`` positions.
        rep_window_size: Half-window radius (tokens) for ``window_rep_penalty``.
        polish_steps: Post-unmasking low-confidence refinement rounds.
        polish_ratio: Fraction of active tokens re-masked per polish round.
        mbr: Minimum Bayes Risk sample multiplicity per length beam.
        mbr_mode: Candidate selection mode (``"score"`` or ``"consensus"``).
        infer_buffer_ratio: Optional override for syllable length buffer ratio.
        infer_buffer_min: Optional override for syllable length buffer minimum.
        cache_audio_embeds: Encode audio once per batch and reuse embeddings across
            diffusion steps (faster multi-step decoding with identical logits).
        chunk_max_sec: Optional max chunk duration in seconds for pause-based
            long-audio splitting (``<= 0`` disables chunking).
        chunk_min_sec: Minimum target chunk duration in seconds when chunking.

    Returns:
        Tuple of ``(summary_metrics, details_dict)``.
    """
    prefix = resolve_prefix_tokens(model, tokenizer)

    extra_denoise_kwargs: dict[str, Any] = {}
    if confidence_criterion != "log_prob":
        extra_denoise_kwargs["confidence_criterion"] = confidence_criterion
    if argmax_decoding is not None:
        extra_denoise_kwargs["argmax_decoding"] = argmax_decoding
    if temperature_annealing:
        extra_denoise_kwargs["temperature_annealing"] = True
    if remask_ratio > 0.0:
        extra_denoise_kwargs["remask_ratio"] = remask_ratio
    if dedup_adjacent:
        extra_denoise_kwargs["dedup_adjacent"] = True
        extra_denoise_kwargs["dedup_prob_gap"] = dedup_prob_gap
    if adjacent_rep_penalty > 1.0:
        extra_denoise_kwargs["adjacent_rep_penalty"] = adjacent_rep_penalty
    if ngram_rep_penalty > 1.0:
        extra_denoise_kwargs["ngram_rep_penalty"] = ngram_rep_penalty
        extra_denoise_kwargs["ngram_size"] = ngram_size

    window_rep_exempt_ids: set[int] | None = None
    if window_rep_penalty > 1.0:
        window_rep_exempt_ids = build_window_rep_exempt_ids(tokenizer)
        extra_denoise_kwargs["window_rep_penalty"] = window_rep_penalty
        extra_denoise_kwargs["rep_window_size"] = rep_window_size
        extra_denoise_kwargs["window_rep_exempt_ids"] = window_rep_exempt_ids

    refs: list[str] = []
    hyps: list[str] = []
    times: list[float] = []
    pred_lengths: list[int] = []
    ref_lengths: list[int] = []
    cut_flags: list[bool] = []
    audio_durations: list[float] = []
    moonshine_frames: list[int] = []
    num_chunks_list: list[int] = []

    timed_times: list[float] = []
    timed_audio_durations: list[float] = []
    timed_tokens = 0

    total_samples = len(rows)
    batch_starts = list(range(0, total_samples, batch_size))
    num_batches = len(batch_starts)
    effective_warmup = warmup_batches if num_batches > warmup_batches else 0

    iterator = (
        tqdm(enumerate(batch_starts), total=num_batches, desc="Evaluating batches")
        if show_progress
        else enumerate(batch_starts)
    )

    decode_common_kwargs = {
        "model": model,
        "tokenizer": tokenizer,
        "prefix": prefix,
        "length_mode": length_mode,
        "length_beam": length_beam,
        "max_length": max_length,
        "device": device,
        "iterations": iterations,
        "strategy": strategy,
        "temperature": temperature,
        "argmax_decoding": argmax_decoding,
        "dedup_adjacent": dedup_adjacent,
        "dedup_prob_gap": dedup_prob_gap,
        "adjacent_rep_penalty": adjacent_rep_penalty,
        "ngram_rep_penalty": ngram_rep_penalty,
        "ngram_size": ngram_size,
        "window_rep_penalty": window_rep_penalty,
        "rep_window_size": rep_window_size,
        "window_rep_exempt_ids": window_rep_exempt_ids,
        "polish_steps": polish_steps,
        "polish_ratio": polish_ratio,
        "mbr": mbr,
        "mbr_mode": mbr_mode,
        "infer_buffer_ratio": infer_buffer_ratio,
        "infer_buffer_min": infer_buffer_min,
        "cache_audio_embeds": cache_audio_embeds,
        "extra_denoise_kwargs": extra_denoise_kwargs,
    }

    for b_idx, batch_start in iterator:
        batch_rows = rows[batch_start : min(batch_start + batch_size, total_samples)]
        is_timed = b_idx >= effective_warmup

        if chunk_max_sec <= 0.0:
            valid_rows, batch_durations, audio_values, audio_attention_mask = (
                _prepare_audio_batch(
                    batch_rows=batch_rows,
                    feature_extractor=feature_extractor,
                    device=device,
                    batch_start=batch_start,
                )
            )
            if not valid_rows or audio_values is None:
                continue

            batch_frames = [
                compute_moonshine_num_frames(round(dur * 16000))
                for dur in batch_durations
            ]
            pred_texts, gen_lens, cuts, picked_refs, elapsed_time = _decode_audio_batch(
                valid_rows=valid_rows,
                batch_durations=batch_durations,
                audio_values=audio_values,
                audio_attention_mask=audio_attention_mask,
                **decode_common_kwargs,
            )
            per_sample_time = elapsed_time / len(valid_rows)
            for i, row in enumerate(valid_rows):
                refs.append(row["english"].strip())
                hyps.append(pred_texts[i])
                times.append(per_sample_time)
                pred_lengths.append(gen_lens[i])
                ref_lengths.append(picked_refs[i])
                cut_flags.append(cuts[i])
                audio_durations.append(batch_durations[i])
                moonshine_frames.append(batch_frames[i])
                num_chunks_list.append(1)
                if is_timed:
                    timed_times.append(per_sample_time)
                    timed_audio_durations.append(batch_durations[i])
                    timed_tokens += gen_lens[i]
            continue

        # Opt-in pause/energy chunking path for long audio.
        valid_parent_rows: list[dict[str, Any]] = []
        parent_durations: list[float] = []
        parent_frames: list[int] = []
        chunk_rows: list[dict[str, Any]] = []
        chunk_parents: list[int] = []

        for row in batch_rows:
            try:
                waveform = _extract_waveform(row["audio"])
            except Exception as exc:  # noqa: BLE001
                print(
                    f"\nFailed to load audio near index {batch_start}: {exc}. Skipping."
                )
                continue
            p_idx = len(valid_parent_rows)
            valid_parent_rows.append(row)
            parent_durations.append(len(waveform) / 16000.0)
            parent_frames.append(compute_moonshine_num_frames(len(waveform)))
            chunks = split_audio_at_pauses(
                waveform,
                sample_rate=16000,
                chunk_max_sec=chunk_max_sec,
                chunk_min_sec=chunk_min_sec,
            )
            for chunk_arr in chunks:
                chunk_rows.append(
                    {"audio": {"array": chunk_arr}, "english": row["english"]}
                )
                chunk_parents.append(p_idx)

        if not valid_parent_rows or not chunk_rows:
            continue

        sub_bs = len(chunk_rows) if batch_size == 1 else max(1, batch_size)
        per_parent_texts: list[list[str]] = [[] for _ in valid_parent_rows]
        per_parent_lens: list[int] = [0] * len(valid_parent_rows)
        per_parent_cuts: list[bool] = [False] * len(valid_parent_rows)
        per_parent_refs: list[int] = [
            len(tokenizer.encode(r["english"].strip(), add_special_tokens=False))
            for r in valid_parent_rows
        ]
        per_parent_chunks: list[int] = [0] * len(valid_parent_rows)
        total_batch_elapsed = 0.0

        for sub_start in range(0, len(chunk_rows), sub_bs):
            sub_end = min(sub_start + sub_bs, len(chunk_rows))
            sub_rows = chunk_rows[sub_start:sub_end]
            sub_parents = chunk_parents[sub_start:sub_end]
            valid_c_rows, c_durs, c_vals, c_mask = _prepare_audio_batch(
                batch_rows=sub_rows,
                feature_extractor=feature_extractor,
                device=device,
                batch_start=batch_start,
            )
            if not valid_c_rows or c_vals is None:
                continue
            c_texts, c_lens, c_cuts, _, c_elapsed = _decode_audio_batch(
                valid_rows=valid_c_rows,
                batch_durations=c_durs,
                audio_values=c_vals,
                audio_attention_mask=c_mask,
                **decode_common_kwargs,
            )
            total_batch_elapsed += c_elapsed
            for k, p_idx in enumerate(sub_parents):
                per_parent_texts[p_idx].append(c_texts[k])
                per_parent_lens[p_idx] += c_lens[k]
                per_parent_cuts[p_idx] = per_parent_cuts[p_idx] or c_cuts[k]
                per_parent_chunks[p_idx] += 1

        per_sample_time = total_batch_elapsed / len(valid_parent_rows)
        for p_idx, row in enumerate(valid_parent_rows):
            joined = " ".join(
                part.strip() for part in per_parent_texts[p_idx] if part.strip()
            )
            joined = " ".join(joined.split())
            refs.append(row["english"].strip())
            hyps.append(joined)
            times.append(per_sample_time)
            pred_lengths.append(per_parent_lens[p_idx])
            ref_lengths.append(per_parent_refs[p_idx])
            cut_flags.append(per_parent_cuts[p_idx])
            audio_durations.append(parent_durations[p_idx])
            moonshine_frames.append(parent_frames[p_idx])
            num_chunks_list.append(max(1, per_parent_chunks[p_idx]))
            if is_timed:
                timed_times.append(per_sample_time)
                timed_audio_durations.append(parent_durations[p_idx])
                timed_tokens += per_parent_lens[p_idx]

    summary = compute_metrics(
        hyps,
        refs,
        pred_lengths=pred_lengths,
        ref_lengths=ref_lengths,
        cut_flags=cut_flags,
        timed_times=timed_times,
        timed_audio_durations=timed_audio_durations,
        timed_tokens=timed_tokens,
    )
    details = {
        "refs": refs,
        "hyps": hyps,
        "times": times,
        "lengths": pred_lengths,
        "ref_lengths": ref_lengths,
        "cut_flags": cut_flags,
        "audio_durations": audio_durations,
        "moonshine_frames": moonshine_frames,
        "num_chunks": num_chunks_list,
    }
    return summary, details


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for vi-to-en evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate vi-to-en Discrete Diffusion Speech Translation models."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help="Local checkpoint directory or Hugging Face Hub model repo ID.",
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default=DEFAULT_DATASET_ID,
        help="Hugging Face validation dataset repo ID.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        help="Dataset split name (default: validation).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of samples to evaluate (-1 for full split).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for evaluation.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of diffusion denoising iterations.",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="reparam-uncond-deterministic-cosine",
        help="Diffusion decoding strategy.",
    )
    parser.add_argument(
        "--length-mode",
        type=str,
        choices=["oracle", "predicted", "syllable"],
        default="predicted",
        help="Target canvas length mode: oracle, predicted, or syllable.",
    )
    parser.add_argument(
        "--length-beam",
        type=int,
        default=1,
        help="Number of length candidates when --length-mode is predicted.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=64,
        help="Maximum canvas length for syllable length mode.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible evaluation.",
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=1,
        help="Number of initial batches excluded from speed timing.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="evaluation_results_vi2en.json",
        help="Output path for evaluation JSON.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device (cuda, mps, or cpu). Auto-selects cuda or cpu if omitted.",
    )
    parser.add_argument(
        "--fleurs-cache-dir",
        type=str,
        default=None,
        help="Optional cache directory for aligned FLEURS Parquet splits.",
    )
    parser.add_argument(
        "--confidence-criterion",
        type=str,
        choices=["log_prob", "margin", "neg_entropy"],
        default="log_prob",
        help="Unmasking confidence criterion (default: log_prob).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature when --sample is set.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Enable categorical sampling instead of deterministic argmax.",
    )
    parser.add_argument(
        "--temperature-annealing",
        action="store_true",
        help="Linearly anneal temperature across denoising steps when sampling.",
    )
    parser.add_argument(
        "--remask-ratio",
        type=float,
        default=0.0,
        help="ReMDM active remasking fraction at intermediate steps.",
    )
    parser.add_argument(
        "--dedup-adjacent",
        action="store_true",
        help="Re-mask adjacent duplicate tokens during denoising and tie-break on final step.",
    )
    parser.add_argument(
        "--dedup-prob-gap",
        type=float,
        default=0.5,
        help="Max top1-alt probability gap for final-step adjacent dedup replacement.",
    )
    parser.add_argument(
        "--adjacent-rep-penalty",
        type=float,
        default=1.0,
        help="Multiplicative repetition penalty (>1.0) on immediate neighbor tokens.",
    )
    parser.add_argument(
        "--ngram-rep-penalty",
        type=float,
        default=1.0,
        help="Multiplicative repetition penalty (>1.0) on repeated n-grams.",
    )
    parser.add_argument(
        "--polish-steps",
        type=int,
        default=0,
        help="Post-unmasking low-confidence refinement steps.",
    )
    parser.add_argument(
        "--polish-ratio",
        type=float,
        default=0.15,
        help="Fraction of active tokens re-masked per polish step.",
    )
    parser.add_argument(
        "--mbr",
        type=int,
        default=1,
        help="Minimum Bayes Risk candidate multiplicity per beam.",
    )
    parser.add_argument(
        "--mbr-mode",
        type=str,
        choices=["score", "consensus"],
        default="score",
        help="Candidate selection rule when length_beam*mbr > 1.",
    )
    parser.add_argument(
        "--infer-buffer-ratio",
        type=float,
        default=None,
        help="Optional override for syllable length buffer ratio.",
    )
    parser.add_argument(
        "--infer-buffer-min",
        type=int,
        default=None,
        help="Optional override for syllable length buffer min slots.",
    )
    parser.add_argument(
        "--cache-audio-embeds",
        action="store_true",
        help="Encode audio once per batch and reuse embeddings across denoising steps.",
    )
    parser.add_argument(
        "--chunk-max-sec",
        type=float,
        default=0.0,
        help="Optional max chunk duration in seconds for pause-based splitting (0 disables).",
    )
    parser.add_argument(
        "--chunk-min-sec",
        type=float,
        default=2.5,
        help="Minimum target chunk duration in seconds when --chunk-max-sec > 0.",
    )
    parser.add_argument(
        "--window-rep-penalty",
        type=float,
        default=1.0,
        help="Multiplicative repetition penalty (>1.0) on non-stopword repeats in a local window.",
    )
    parser.add_argument(
        "--rep-window-size",
        type=int,
        default=8,
        help="Half-window radius (tokens) for --window-rep-penalty.",
    )
    parser.add_argument(
        "--compile-inference",
        action="store_true",
        help="Compile diffusion backbone with torch.compile before inference.",
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        help="torch.compile mode when --compile-inference is set.",
    )
    return parser.parse_args()


def main() -> None:
    """Load model and dataset, run English vi-to-en evaluation, and save JSON."""
    args = parse_args()
    set_seed(args.seed)

    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Loading model and tokenizer from {args.repo_id} on {device}...")
    model, tokenizer, config, is_pruned = load_model_and_tokenizer(args.repo_id, device)
    fmt_label = "pruned/mmBERT" if is_pruned else "legacy/v1"
    print(f"Detected checkpoint format: {fmt_label}")

    if args.compile_inference:
        compiled = compile_model_backbone(model, compile_mode=args.compile_mode)
        print(f"Backbone torch.compile (mode={args.compile_mode}): {compiled}")

    audio_encoder_name = getattr(config, "audio_encoder_name", "facebook/mms-300m")
    print(f"Loading feature extractor from {audio_encoder_name}...")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(audio_encoder_name)

    print(f"Loading dataset {args.dataset_id} (split={args.split})...")
    rows, dataset_stats = load_eval_rows(
        args.dataset_id,
        args.split,
        limit=args.limit,
        fleurs_cache_dir=args.fleurs_cache_dir,
    )
    print(f"Evaluating {len(rows)} samples (split={args.split}).")

    summary, details = run_evaluation(
        model=model,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        rows=rows,
        device=device,
        batch_size=args.batch_size,
        iterations=args.iterations,
        strategy=args.strategy,
        length_mode=args.length_mode,
        length_beam=args.length_beam,
        max_length=args.max_length,
        warmup_batches=args.warmup_batches,
        temperature=args.temperature,
        confidence_criterion=args.confidence_criterion,
        argmax_decoding=(False if args.sample else None),
        temperature_annealing=args.temperature_annealing,
        remask_ratio=args.remask_ratio,
        dedup_adjacent=args.dedup_adjacent,
        dedup_prob_gap=args.dedup_prob_gap,
        adjacent_rep_penalty=args.adjacent_rep_penalty,
        ngram_rep_penalty=args.ngram_rep_penalty,
        window_rep_penalty=args.window_rep_penalty,
        rep_window_size=args.rep_window_size,
        polish_steps=args.polish_steps,
        polish_ratio=args.polish_ratio,
        mbr=args.mbr,
        mbr_mode=args.mbr_mode,
        infer_buffer_ratio=args.infer_buffer_ratio,
        infer_buffer_min=args.infer_buffer_min,
        cache_audio_embeds=args.cache_audio_embeds,
        chunk_max_sec=args.chunk_max_sec,
        chunk_min_sec=args.chunk_min_sec,
    )
    duration_buckets = compute_duration_bucket_metrics(
        details["hyps"],
        details["refs"],
        details["audio_durations"],
        moonshine_frames=details.get("moonshine_frames"),
        pred_lengths=details["lengths"],
        ref_lengths=details["ref_lengths"],
        cut_flags=details["cut_flags"],
    )
    length_predictor_stats = evaluate_syllable_length_on_rows(
        model=model,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        rows=rows,
        device=device,
        batch_size=max(1, min(64, args.batch_size)),
        infer_buffer_ratio=args.infer_buffer_ratio,
        infer_buffer_min=args.infer_buffer_min,
    )

    print("\n" + "=" * 60)
    print(" VI -> EN EVALUATION SUMMARY")
    print("=" * 60)
    print(
        f"BLEU (norm): B1={summary['bleu-1']:.2f} | B2={summary['bleu-2']:.2f} "
        f"| B3={summary['bleu-3']:.2f} | B4={summary['bleu-4']:.2f}"
    )
    print(
        f"BLEU (raw):  B1={summary['bleu-1-raw']:.2f} | B2={summary['bleu-2-raw']:.2f} "
        f"| B3={summary['bleu-3-raw']:.2f} | B4={summary['bleu-4-raw']:.2f}"
    )
    print(f"chrF++ (norm / raw): {summary['chrf++']:.2f} / {summary['chrf++-raw']:.2f}")
    print(
        f"Length (pred / ref / ratio): {summary['mean_pred_length']:.2f} / "
        f"{summary['mean_ref_length']:.2f} / {summary['length_ratio']:.3f}"
    )
    print(
        f"Flags: cut_rate={summary['cut_rate']:.3f} | "
        f"adj_1gram={summary['repeat_1gram_adj_rate']:.3f} | "
        f"2gram={summary['repeat_2gram_rate']:.3f} | "
        f"3gram={summary['repeat_3gram_rate']:.3f} | "
        f"non_latin={summary['non_latin_rate']:.3f}"
    )
    print(
        f"Speed: {summary['avg_time_per_sample_sec']:.3f}s/sample "
        f"(p50={summary['latency_p50_ms']:.1f}ms, p95={summary['latency_p95_ms']:.1f}ms) | "
        f"RTF={summary['rtf']:.3f} | {summary['tokens_per_sec']:.1f} tok/s"
    )
    for b_row in duration_buckets:
        if b_row["count"] > 0:
            print(
                f"  Bucket {b_row['bucket']:>6s} (n={b_row['count']:>3d}, "
                f"frames={b_row['mean_moonshine_frames']:.0f}): "
                f"B4={b_row['bleu-4']:.2f} chrF++={b_row['chrf++']:.2f} "
                f"adj1={b_row['repeat_1gram_adj_rate']:.3f} len_ratio={b_row['length_ratio']:.3f}"
            )
    print("=" * 60)

    output_data = {
        "config": {
            **vars(args),
            "resolved_device": device,
            "checkpoint_format": fmt_label,
            "model_length_mode": getattr(config, "length_mode", "legacy"),
            "infer_buffer_ratio": (
                args.infer_buffer_ratio
                if args.infer_buffer_ratio is not None
                else getattr(config, "infer_buffer_ratio", None)
            ),
            "infer_buffer_min": (
                args.infer_buffer_min
                if args.infer_buffer_min is not None
                else getattr(config, "infer_buffer_min", None)
            ),
            "num_samples": len(details["refs"]),
        },
        "dataset_stats": dataset_stats,
        "length_predictor": length_predictor_stats,
        "duration_buckets": duration_buckets,
        "summary": {"english": summary},
        "details": {"english": details},
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
