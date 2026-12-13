"""Prune jhu-clsp/mmBERT-small vocabulary and weights to Vietnamese and English.

Reads Vietnamese transcripts and English translations from
``aiai-laboratory/vietspeech-train-translated`` (text-only, without downloading
audio), keeps special tokens, byte-fallback tokens, and frequent tokens, adds
the ``<vi_en>`` task token, slices the embeddings and MLM decoder weights, saves
the pruned model and ``PrunedTokenizer`` to ``artifacts/mmbert-small-vien/``,
runs validation ``<unk>``-rate, round-trip, and logit-equality checks, and
optionally pushes to Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi, HfFileSystem
from torch import nn
from tqdm import tqdm
from transformers import AutoModelForMaskedLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model.pruned_tokenizer import DEFAULT_TASK_TOKEN, PrunedTokenizer

DEFAULT_BASE_MODEL = "jhu-clsp/mmBERT-small"
DEFAULT_TRAIN_DATASET = "aiai-laboratory/vietspeech-train-translated"
DEFAULT_VAL_DATASET = "aiai-laboratory/vietspeech-validation-translated"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "mmbert-small-vien"
DEFAULT_HUB_REPO = "aiai-laboratory/mmBERT-small-vien"
DEFAULT_VAL_SAMPLE_PATH = (
    PROJECT_ROOT / "test" / "test_data" / "vietspeech_val_sample.json"
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for vocabulary and weight pruning."""
    parser = argparse.ArgumentParser(
        description="Prune mmBERT-small vocabulary to Vietnamese and English."
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base HF model/tokenizer ID (default: {DEFAULT_BASE_MODEL}).",
    )
    parser.add_argument(
        "--train-dataset",
        default=DEFAULT_TRAIN_DATASET,
        help=f"Training text corpus repo ID (default: {DEFAULT_TRAIN_DATASET}).",
    )
    parser.add_argument(
        "--val-dataset",
        default=DEFAULT_VAL_DATASET,
        help=f"Validation dataset repo ID (default: {DEFAULT_VAL_DATASET}).",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=1,
        help="Minimum token frequency in VietSpeech train corpus to keep (default: 1).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save pruned artifacts (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--hub-repo",
        default=DEFAULT_HUB_REPO,
        help=f"Target Hugging Face Hub repo ID (default: {DEFAULT_HUB_REPO}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Batch size for corpus tokenization (default: 4096).",
    )
    parser.add_argument(
        "--val-roundtrip-limit",
        type=int,
        default=1000,
        help="Number of validation sentences (per language or total) for round-trip check (default: 1000).",
    )
    parser.add_argument(
        "--sample-cache-path",
        type=Path,
        default=DEFAULT_VAL_SAMPLE_PATH,
        help="Where to write a small cached validation text sample for unit tests.",
    )
    parser.add_argument(
        "--skip-push",
        action="store_true",
        help="Skip pushing pruned model and tokenizer to Hugging Face Hub.",
    )
    return parser.parse_args()


def collect_mandatory_token_ids(tokenizer: Any) -> tuple[set[int], set[int], set[int]]:
    """Collect special token IDs and byte-fallback token IDs from a tokenizer.

    Args:
        tokenizer: Original Hugging Face tokenizer instance.

    Returns:
        Tuple of ``(all_mandatory_ids, special_ids, byte_fallback_ids)``.
    """
    special_ids: set[int] = {int(i) for i in tokenizer.all_special_ids}
    for attr in (
        "pad_token_id",
        "unk_token_id",
        "mask_token_id",
        "bos_token_id",
        "cls_token_id",
        "eos_token_id",
        "sep_token_id",
    ):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            special_ids.add(int(val))

    vocab = tokenizer.get_vocab()
    byte_fallback_ids: set[int] = set()
    for byte_val in range(256):
        for fmt in (f"<0x{byte_val:02X}>", f"<0x{byte_val:02x}>"):
            if fmt in vocab:
                byte_fallback_ids.add(int(vocab[fmt]))

    mandatory_ids = special_ids | byte_fallback_ids
    return mandatory_ids, special_ids, byte_fallback_ids


def count_corpus_token_frequencies(
    tokenizer: Any,
    dataset_repo: str,
    hf_token: str | None,
    batch_size: int = 4096,
) -> tuple[Counter[int], int]:
    """Tokenize Vietnamese and English text from the training corpus and count IDs.

    Args:
        tokenizer: Original Hugging Face tokenizer.
        dataset_repo: Hugging Face dataset repository ID (text-only split).
        hf_token: Optional Hugging Face token.
        batch_size: Number of rows per tokenization batch.

    Returns:
        Tuple of ``(token_id_counter, total_rows_processed)``.
    """
    print(f"[vocab] Loading text corpus from {dataset_repo} (train split)...")
    dataset = load_dataset(dataset_repo, split="train", token=hf_token)
    total_rows = len(dataset)
    print(f"[vocab] Loaded {total_rows:,} rows. Counting token frequencies...")

    counts: Counter[int] = Counter()
    for start in tqdm(range(0, total_rows, batch_size), desc="Tokenizing train corpus"):
        batch = dataset[start : start + batch_size]
        texts: list[str] = []
        for field in ("vietnamese", "english"):
            for item in batch[field]:
                if item:
                    texts.append(item)
        if not texts:
            continue
        encoded = tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        for seq in encoded:
            counts.update(seq)

    return counts, total_rows


def build_kept_old_ids(
    tokenizer: Any, token_counts: Counter[int], min_freq: int
) -> tuple[list[int], dict[str, int]]:
    """Select sorted original token IDs to retain in the pruned vocabulary.

    Args:
        tokenizer: Original Hugging Face tokenizer.
        token_counts: Counter mapping original token IDs to corpus frequencies.
        min_freq: Minimum frequency threshold for corpus tokens.

    Returns:
        Tuple of ``(kept_old_ids_sorted, stats_dict)``.
    """
    mandatory_ids, special_ids, byte_ids = collect_mandatory_token_ids(tokenizer)
    freq_kept_ids = {
        int(tok_id) for tok_id, freq in token_counts.items() if freq >= min_freq
    }
    kept_set = mandatory_ids | freq_kept_ids
    kept_old_ids = sorted(kept_set)

    stats = {
        "original_vocab_size": len(tokenizer),
        "special_tokens_kept": len(special_ids),
        "byte_fallback_tokens_kept": len(byte_ids),
        "corpus_unique_tokens_seen": len(token_counts),
        "freq_kept_tokens": len(freq_kept_ids),
        "kept_old_ids_count": len(kept_old_ids),
    }
    return kept_old_ids, stats


def prune_model_weights(
    base_model_name: str,
    pruned_tokenizer: PrunedTokenizer,
    kept_old_ids: list[int],
) -> tuple[Any, Any, dict[str, Any]]:
    """Slice mmBERT embeddings and MLM decoder weights to the pruned vocabulary.

    Args:
        base_model_name: Pretrained Hugging Face model ID.
        pruned_tokenizer: Initialized ``PrunedTokenizer`` including ``<vi_en>``.
        kept_old_ids: Sorted list of original vocabulary IDs to keep.

    Returns:
        Tuple of ``(original_model, pruned_model, param_stats)``.
    """
    print(f"[model] Loading {base_model_name}...")
    orig_model = AutoModelForMaskedLM.from_pretrained(base_model_name)
    orig_model.eval()
    orig_params = sum(p.numel() for p in orig_model.parameters())

    pruned_model = AutoModelForMaskedLM.from_pretrained(base_model_name)
    pruned_model.eval()

    old_input_emb = pruned_model.get_input_embeddings()
    old_weight = old_input_emb.weight.detach()
    hidden_size = old_weight.size(1)
    kept_idx = torch.tensor(kept_old_ids, dtype=torch.long)

    kept_emb_rows = old_weight[kept_idx]
    vi_en_row = kept_emb_rows.mean(dim=0, keepdim=True)
    new_weight = torch.cat([kept_emb_rows, vi_en_row], dim=0)
    new_vocab_size = new_weight.size(0)
    assert new_vocab_size == len(pruned_tokenizer), (
        f"Expected {len(pruned_tokenizer)} rows, got {new_vocab_size}."
    )

    new_input_emb = nn.Embedding(
        new_vocab_size,
        hidden_size,
        padding_idx=pruned_tokenizer.pad_token_id,
        dtype=old_weight.dtype,
    )
    with torch.no_grad():
        new_input_emb.weight.copy_(new_weight)
    pruned_model.set_input_embeddings(new_input_emb)

    old_decoder = pruned_model.get_output_embeddings()
    has_bias = old_decoder.bias is not None
    new_decoder = nn.Linear(
        old_decoder.in_features,
        new_vocab_size,
        bias=has_bias,
        dtype=old_decoder.weight.dtype,
    )
    if has_bias:
        old_bias = old_decoder.bias.detach()
        kept_bias = old_bias[kept_idx]
        vi_en_bias = torch.zeros(1, dtype=old_bias.dtype)
        with torch.no_grad():
            new_decoder.bias.copy_(torch.cat([kept_bias, vi_en_bias], dim=0))

    if pruned_model.config.tie_word_embeddings:
        pruned_model.set_output_embeddings(new_decoder)
        pruned_model.tie_weights()
    else:
        old_dec_weight = old_decoder.weight.detach()
        kept_dec_rows = old_dec_weight[kept_idx]
        vi_en_dec_row = kept_dec_rows.mean(dim=0, keepdim=True)
        with torch.no_grad():
            new_decoder.weight.copy_(torch.cat([kept_dec_rows, vi_en_dec_row], dim=0))
        pruned_model.set_output_embeddings(new_decoder)

    # Update config vocabulary size and special-token IDs.
    pruned_model.config.vocab_size = new_vocab_size
    pruned_model.config.pad_token_id = pruned_tokenizer.pad_token_id
    pruned_model.config.unk_token_id = pruned_tokenizer.unk_token_id
    pruned_model.config.mask_token_id = pruned_tokenizer.mask_token_id
    pruned_model.config.bos_token_id = pruned_tokenizer.bos_token_id
    pruned_model.config.eos_token_id = pruned_tokenizer.eos_token_id
    pruned_model.config.cls_token_id = pruned_tokenizer.cls_token_id
    pruned_model.config.sep_token_id = pruned_tokenizer.sep_token_id

    if pruned_model.config.tie_word_embeddings:
        assert (
            pruned_model.get_input_embeddings().weight
            is pruned_model.get_output_embeddings().weight
        ), "Weight tying between input embeddings and MLM decoder was lost."

    pruned_params = sum(p.numel() for p in pruned_model.parameters())
    param_stats = {
        "params_before_pruning": orig_params,
        "params_after_pruning": pruned_params,
        "params_removed": orig_params - pruned_params,
        "param_reduction_pct": round(
            100.0 * (orig_params - pruned_params) / orig_params, 2
        ),
        "tie_word_embeddings": bool(pruned_model.config.tie_word_embeddings),
    }
    return orig_model, pruned_model, param_stats


def read_validation_texts_without_audio(
    val_dataset_repo: str, hf_token: str | None
) -> tuple[list[str], list[str]]:
    """Read Vietnamese and English columns from validation parquet without audio.

    Args:
        val_dataset_repo: Validation dataset repository ID.
        hf_token: Optional Hugging Face token.

    Returns:
        Tuple of ``(vietnamese_texts, english_texts)``.
    """
    print(
        f"[eval] Reading validation text columns from {val_dataset_repo} (skipping audio)..."
    )
    fs = HfFileSystem(token=hf_token)
    parquet_path = f"datasets/{val_dataset_repo}/validation.parquet"
    with fs.open(parquet_path, "rb") as f:
        pf = pq.ParquetFile(f)
        table = pf.read(columns=["vietnamese", "english"])

    vi_texts = [t for t in table["vietnamese"].to_pylist() if t]
    en_texts = [t for t in table["english"].to_pylist() if t]
    print(
        f"[eval] Loaded {len(vi_texts):,} VI and {len(en_texts):,} EN validation sentences."
    )
    return vi_texts, en_texts


def evaluate_validation_metrics(
    orig_tokenizer: Any,
    pruned_tokenizer: PrunedTokenizer,
    vi_texts: list[str],
    en_texts: list[str],
    roundtrip_limit: int = 1000,
    batch_size: int = 2048,
) -> dict[str, Any]:
    """Compute full-validation <unk> rates and 1,000-sentence round-trip equality.

    Args:
        orig_tokenizer: Base Hugging Face tokenizer.
        pruned_tokenizer: Pruned tokenizer wrapper.
        vi_texts: Full validation Vietnamese sentences.
        en_texts: Full validation English sentences.
        roundtrip_limit: Number of validation sentences to check for round trip.
        batch_size: Batch size for encoding validation sentences.

    Returns:
        Dictionary of ``<unk>`` rates and round-trip equality statistics.
    """

    def _compute_unk_stats(texts: list[str]) -> dict[str, Any]:
        total_tokens = 0
        unk_tokens = 0
        unk_id = pruned_tokenizer.unk_token_id
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            ids_batch = pruned_tokenizer(
                batch,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]
            for seq in ids_batch:
                total_tokens += len(seq)
                unk_tokens += sum(1 for tid in seq if tid == unk_id)
        unk_rate_pct = (100.0 * unk_tokens / total_tokens) if total_tokens > 0 else 0.0
        return {
            "num_sentences": len(texts),
            "total_tokens": total_tokens,
            "unk_tokens": unk_tokens,
            "unk_rate_pct": unk_rate_pct,
        }

    vi_unk = _compute_unk_stats(vi_texts)
    en_unk = _compute_unk_stats(en_texts)

    # Check 1,000 validation sentences (500 Vietnamese + 500 English).
    per_lang = max(1, roundtrip_limit // 2)
    sample_vi = vi_texts[:per_lang]
    sample_en = en_texts[: roundtrip_limit - len(sample_vi)]
    sample_sentences = sample_vi + sample_en

    orig_parity_matches = 0
    stripped_text_matches = 0
    exact_text_matches = 0

    for text in sample_sentences:
        pruned_ids = pruned_tokenizer.encode(text, add_special_tokens=True)
        pruned_decoded = pruned_tokenizer.decode(pruned_ids, skip_special_tokens=True)

        orig_ids = orig_tokenizer.encode(text, add_special_tokens=True)
        orig_decoded = orig_tokenizer.decode(orig_ids, skip_special_tokens=True)

        if pruned_decoded == orig_decoded:
            orig_parity_matches += 1
        if pruned_decoded.strip() == text.strip():
            stripped_text_matches += 1
        if pruned_decoded == text:
            exact_text_matches += 1

    n_checked = len(sample_sentences)
    return {
        "validation_unk_vi": vi_unk,
        "validation_unk_en": en_unk,
        "roundtrip_checked": n_checked,
        "roundtrip_vi_checked": len(sample_vi),
        "roundtrip_en_checked": len(sample_en),
        "roundtrip_orig_tokenizer_parity_matches": orig_parity_matches,
        "roundtrip_orig_tokenizer_parity_rate_pct": 100.0
        * orig_parity_matches
        / n_checked,
        "roundtrip_stripped_matches": stripped_text_matches,
        "roundtrip_stripped_rate_pct": 100.0 * stripped_text_matches / n_checked,
        "roundtrip_exact_raw_matches": exact_text_matches,
        "roundtrip_exact_raw_rate_pct": 100.0 * exact_text_matches / n_checked,
    }


def verify_logit_equality(
    orig_model: Any,
    pruned_model: Any,
    orig_tokenizer: Any,
    pruned_tokenizer: PrunedTokenizer,
    kept_old_ids: list[int],
    sample_text: str = "Xin chào, today is a good day.",
    atol: float = 1e-4,
) -> float:
    """Verify pruned MLM logits match gathered original logits within tolerance.

    Args:
        orig_model: Original unpruned ``AutoModelForMaskedLM``.
        pruned_model: Pruned ``AutoModelForMaskedLM``.
        orig_tokenizer: Original tokenizer.
        pruned_tokenizer: Pruned tokenizer wrapper.
        kept_old_ids: Kept original vocabulary indices corresponding to rows ``0..K-1``.
        sample_text: Sample sentence used to compare logits.
        atol: Absolute tolerance threshold.

    Returns:
        Maximum absolute logit difference across all positions and kept tokens.

    Raises:
        AssertionError: If max absolute difference exceeds ``atol``.
    """
    orig_inputs = orig_tokenizer(sample_text, return_tensors="pt")
    pruned_inputs = pruned_tokenizer(sample_text, return_tensors="pt")

    assert torch.equal(orig_inputs["attention_mask"], pruned_inputs["attention_mask"])

    with torch.no_grad():
        orig_logits = orig_model(**orig_inputs).logits
        pruned_logits = pruned_model(**pruned_inputs).logits

    kept_idx = torch.tensor(kept_old_ids, dtype=torch.long)
    gathered_orig = orig_logits[:, :, kept_idx]
    pruned_kept = pruned_logits[:, :, : len(kept_old_ids)]

    max_diff = float((gathered_orig - pruned_kept).abs().max().item())
    assert max_diff <= atol, (
        f"Logit equality check failed: max_diff={max_diff:.6e} > atol={atol:.6e}"
    )
    return max_diff


def save_validation_sample_cache(
    sample_path: Path,
    vi_texts: list[str],
    en_texts: list[str],
    count_per_lang: int = 20,
) -> None:
    """Save a small validation text sample for offline unit tests."""
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": DEFAULT_VAL_DATASET,
        "vietnamese": vi_texts[:count_per_lang],
        "english": en_texts[:count_per_lang],
    }
    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def push_to_hub(
    output_dir: Path, hub_repo: str, hf_token: str | None
) -> dict[str, Any]:
    """Push pruned model and tokenizer artifacts to Hugging Face Hub.

    Args:
        output_dir: Local artifact directory to upload.
        hub_repo: Destination Hugging Face model repo ID.
        hf_token: Hugging Face authentication token.

    Returns:
        Dictionary describing upload status, repo URL, or failure error.
    """
    repo_url = f"https://huggingface.co/{hub_repo}"
    if not hf_token:
        return {
            "status": "failed",
            "repo_url": repo_url,
            "error": "HF_TOKEN not found in .env or environment.",
        }

    try:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=hub_repo, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(output_dir),
            repo_id=hub_repo,
            repo_type="model",
            commit_message="Upload pruned mmBERT-small Vietnamese/English vocabulary and weights",
        )
        return {"status": "succeeded", "repo_url": repo_url, "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "repo_url": repo_url, "error": str(exc)}


def main() -> None:
    """Run vocabulary pruning, model weight slicing, evaluation, and Hub upload."""
    load_dotenv(PROJECT_ROOT / ".env")
    hf_token = os.getenv("HF_TOKEN")
    args = parse_args()

    print(f"[vocab] Loading base tokenizer {args.base_model}...")
    orig_tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    token_counts, train_rows = count_corpus_token_frequencies(
        orig_tokenizer, args.train_dataset, hf_token, batch_size=args.batch_size
    )
    kept_old_ids, vocab_stats = build_kept_old_ids(
        orig_tokenizer, token_counts, min_freq=args.min_freq
    )

    pruned_tokenizer = PrunedTokenizer(
        base_tokenizer=AutoTokenizer.from_pretrained(args.base_model),
        kept_old_ids=kept_old_ids,
        added_special_tokens=[DEFAULT_TASK_TOKEN],
    )
    vocab_stats["pruned_vocab_size"] = len(pruned_tokenizer)
    vocab_stats["vi_en_token_id"] = pruned_tokenizer.convert_tokens_to_ids(
        DEFAULT_TASK_TOKEN
    )
    vocab_stats["train_rows_processed"] = train_rows
    vocab_stats["min_freq"] = args.min_freq

    orig_model, pruned_model, param_stats = prune_model_weights(
        args.base_model, pruned_tokenizer, kept_old_ids
    )
    max_logit_diff = verify_logit_equality(
        orig_model, pruned_model, orig_tokenizer, pruned_tokenizer, kept_old_ids
    )
    print(f"[model] Logit equality passed (max abs diff = {max_logit_diff:.6e})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[save] Saving pruned model and tokenizer to {args.output_dir}...")
    pruned_model.save_pretrained(str(args.output_dir))
    pruned_tokenizer.save_pretrained(str(args.output_dir))

    # Reload from disk to verify saved artifacts round-trip cleanly.
    reloaded_tokenizer = PrunedTokenizer.from_pretrained(str(args.output_dir))
    reloaded_model = AutoModelForMaskedLM.from_pretrained(str(args.output_dir))
    reloaded_model.eval()
    reloaded_diff = verify_logit_equality(
        orig_model, reloaded_model, orig_tokenizer, reloaded_tokenizer, kept_old_ids
    )
    print(
        f"[save] Reloaded model logit equality passed (max abs diff = {reloaded_diff:.6e})"
    )

    vi_texts, en_texts = read_validation_texts_without_audio(args.val_dataset, hf_token)
    save_validation_sample_cache(args.sample_cache_path, vi_texts, en_texts)
    eval_stats = evaluate_validation_metrics(
        orig_tokenizer,
        reloaded_tokenizer,
        vi_texts,
        en_texts,
        roundtrip_limit=args.val_roundtrip_limit,
    )

    if args.skip_push:
        push_status = {
            "status": "skipped",
            "repo_url": f"https://huggingface.co/{args.hub_repo}",
            "error": None,
        }
    else:
        print(f"[hub] Pushing pruned artifacts to {args.hub_repo}...")
        push_status = push_to_hub(args.output_dir, args.hub_repo, hf_token)
        if push_status["status"] == "failed":
            print(f"[hub] Push failed (continuing): {push_status['error']}")
        else:
            print(f"[hub] Successfully pushed to {push_status['repo_url']}")

    report = {
        "vocab": vocab_stats,
        "model": {
            **param_stats,
            "logit_max_abs_diff": max_logit_diff,
            "reloaded_logit_max_abs_diff": reloaded_diff,
        },
        "validation": eval_stats,
        "hub": push_status,
    }
    report_path = args.output_dir / "pruning_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== PRUNING REPORT ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
