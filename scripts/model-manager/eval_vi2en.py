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
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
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
from model.modeling_dlm import DiscreteDiffusionModel, decoder_out_t
from model.pruned_tokenizer import VOCAB_MAP_FILENAME, PrunedTokenizer

DEFAULT_REPO_ID = "aiai-laboratory/diffusion-speech-translation-from-vi-v1"
DEFAULT_DATASET_ID = "aiai-laboratory/vietspeech-validation-translated"
ENGLISH_TASK_TOKEN = "<vi_en>"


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
        total_audio = float(sum(timed_audio_durations or []))
        rtf = (total_time / total_audio) if total_audio > 0 else 0.0
        total_tok = (
            timed_tokens if timed_tokens is not None else int(sum(pred_lengths or []))
        )
        tokens_per_sec = (total_tok / total_time) if total_time > 0 else 0.0
    else:
        avg_time = 0.0
        rtf = 0.0
        tokens_per_sec = 0.0

    metrics.update(
        {
            "avg_time_per_sample_sec": avg_time,
            "rtf": rtf,
            "tokens_per_sec": tokens_per_sec,
        }
    )
    return metrics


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

    Returns:
        Tuple of ``(canvas, partial_mask, active_lengths, ref_token_lengths)``.
    """
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    use_buffer = model._is_train_buffer_enabled()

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
            mbr=1,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
        )
        canvas = init_state.output_tokens
        active_lengths = [
            int((canvas[i].ne(pad_id) | partial_mask[i]).sum().item())
            for i in range(canvas.size(0))
        ]
        # Replicate ref_token_lengths across length_beam candidates.
        expanded_refs: list[int] = []
        for ref_len in ref_token_lengths:
            expanded_refs.extend([ref_len] * length_beam)
        return canvas, partial_mask, active_lengths, expanded_refs

    sequences: list[torch.Tensor] = []
    prefix_lengths: list[int] = []
    active_lengths = []
    for idx, ref_len in enumerate(ref_token_lengths):
        if length_mode == "oracle":
            given_len = max(1, ref_len)
        elif length_mode == "syllable":
            given_len = max(5, min(max_length, int(batch_durations[idx] * 4.0)))
        else:
            raise ValueError(f"Unsupported length_mode: {length_mode}")

        if use_buffer:
            buf_len = model._compute_buffer_length(given_len)
            seq = prefix + [mask_id] * (given_len + buf_len)
        else:
            seq = prefix + [mask_id] * given_len + [eos_id]

        sequences.append(torch.tensor(seq, dtype=torch.long))
        prefix_lengths.append(len(prefix))
        active_lengths.append(len(seq))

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
    return canvas, partial_mask, active_lengths, ref_token_lengths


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

    Returns:
        Tuple of ``(summary_metrics, details_dict)``.
    """
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    prefix = resolve_prefix_tokens(model, tokenizer)

    refs: list[str] = []
    hyps: list[str] = []
    times: list[float] = []
    pred_lengths: list[int] = []
    ref_lengths: list[int] = []
    cut_flags: list[bool] = []
    audio_durations: list[float] = []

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

    for b_idx, batch_start in iterator:
        batch_rows = rows[batch_start : min(batch_start + batch_size, total_samples)]
        batch_waveforms: list[np.ndarray] = []
        batch_durations: list[float] = []
        valid_rows: list[dict[str, Any]] = []

        for row in batch_rows:
            try:
                raw_audio = row["audio"]
                if isinstance(raw_audio, dict) and "bytes" in raw_audio:
                    waveform = load_audio_from_bytes(
                        raw_audio["bytes"], target_sr=16000
                    )
                elif isinstance(raw_audio, dict) and "array" in raw_audio:
                    waveform = np.asarray(raw_audio["array"], dtype=np.float32)
                else:
                    raise ValueError("Unsupported audio format in dataset row.")
                batch_waveforms.append(waveform)
                batch_durations.append(len(waveform) / 16000.0)
                valid_rows.append(row)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"\nFailed to load audio near index {batch_start}: {exc}. Skipping."
                )

        if not valid_rows:
            continue

        audio_durations.extend(batch_durations)

        max_audio_len = max(w.shape[0] for w in batch_waveforms)
        padded_audio_len = ((max_audio_len + 79) // 80) * 80
        audio_values = torch.zeros(
            len(batch_waveforms), padded_audio_len, device=device
        )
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
            audio_features=audio_values,
            audio_attention_mask=audio_attention_mask,
        )

        # If length_beam > 1 in predicted mode, expand audio features to match.
        beam_factor = (
            length_beam if (length_mode == "predicted" and length_beam > 1) else 1
        )
        if beam_factor > 1:
            audio_values = audio_values.repeat_interleave(beam_factor, dim=0)
            audio_attention_mask = audio_attention_mask.repeat_interleave(
                beam_factor, dim=0
            )

        non_fixed_sym_masks = (
            canvas.ne(pad_id) & canvas.ne(bos_id) & canvas.ne(eos_id) & ~partial_mask
        )
        output_scores = torch.zeros_like(canvas, dtype=torch.float32)
        output_mask = canvas.eq(mask_id)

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
        with torch.no_grad():
            for _ in range(iterations):
                decoder_out = model.denoise_step(
                    decoder_out,
                    partial_mask,
                    temperature=1.0,
                    strategy=strategy,
                    audio_features=audio_values,
                    audio_attention_mask=audio_attention_mask,
                )

        _sync_device(device)
        elapsed_time = time.perf_counter() - start_time
        per_sample_time = elapsed_time / len(valid_rows)

        is_timed = b_idx >= effective_warmup
        for i, row in enumerate(valid_rows):
            if beam_factor > 1:
                best_j = 0
                best_score = -float("inf")
                base = i * beam_factor
                for j in range(beam_factor):
                    cand_scores = decoder_out.output_scores[base + j][
                        ~partial_mask[base + j]
                    ]
                    finite_scores = cand_scores[torch.isfinite(cand_scores)]
                    mean_score = (
                        float(finite_scores.mean().item())
                        if finite_scores.numel() > 0
                        else -float("inf")
                    )
                    if mean_score > best_score:
                        best_score = mean_score
                        best_j = j
                pick = base + best_j
            else:
                pick = i

            pred_text, gen_len, is_cut = _finalize_output(
                decoder_out.output_tokens[pick],
                partial_mask[pick],
                active_lengths[pick],
                tokenizer,
            )
            refs.append(row["english"].strip())
            hyps.append(pred_text)
            times.append(per_sample_time)
            pred_lengths.append(gen_len)
            ref_lengths.append(batch_ref_lens[pick])
            cut_flags.append(is_cut)
            if is_timed:
                timed_times.append(per_sample_time)
                timed_audio_durations.append(batch_durations[i])
                timed_tokens += gen_len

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

    audio_encoder_name = getattr(config, "audio_encoder_name", "facebook/mms-300m")
    print(f"Loading feature extractor from {audio_encoder_name}...")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(audio_encoder_name)

    print(f"Loading dataset {args.dataset_id} (split={args.split})...")
    ds = load_dataset(args.dataset_id)[args.split]
    total_samples = len(ds)
    limit = total_samples if args.limit <= 0 else min(args.limit, total_samples)
    rows = [ds[i] for i in range(limit)]
    print(f"Loaded {total_samples} samples. Evaluating first {limit} samples.")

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
        f"repeat_3gram_rate={summary['repeat_3gram_rate']:.3f} | "
        f"non_latin_rate={summary['non_latin_rate']:.3f}"
    )
    print(
        f"Speed: {summary['avg_time_per_sample_sec']:.3f}s/sample | "
        f"RTF={summary['rtf']:.3f} | {summary['tokens_per_sec']:.1f} tok/s"
    )
    print("=" * 60)

    output_data = {
        "config": {
            **vars(args),
            "resolved_device": device,
            "checkpoint_format": fmt_label,
            "model_length_mode": getattr(config, "length_mode", "legacy"),
            "infer_buffer_ratio": getattr(config, "infer_buffer_ratio", None),
            "infer_buffer_min": getattr(config, "infer_buffer_min", None),
            "num_samples": len(details["refs"]),
        },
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
