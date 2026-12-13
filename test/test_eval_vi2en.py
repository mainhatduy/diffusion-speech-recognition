"""Unit and integration tests for vi-to-en evaluation and report scripts."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import ModernBertConfig, PreTrainedTokenizerFast

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "model-manager"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_vi2en import (
    compute_bleu_scores,
    compute_chrfpp,
    compute_cut_rate,
    compute_length_stats,
    compute_metrics,
    compute_non_latin_rate,
    compute_repeat_rate,
    has_non_latin_char,
    has_repeated_ngram,
    load_model_and_tokenizer,
    normalize_text,
    run_evaluation,
)
from make_vi2en_report import _load_run, build_report_markdown

from model.configuration_dlm import DiscreteDiffusionConfig
from model.modeling_dlm import DiscreteDiffusionModel
from model.pruned_tokenizer import DEFAULT_TASK_TOKEN, PrunedTokenizer


class _TinyAudioConfig:
    """Minimal mock audio encoder config."""

    def __init__(self, hidden_size: int = 16) -> None:
        self.hidden_size = hidden_size

    def to_dict(self) -> dict[str, int]:
        return {"hidden_size": self.hidden_size}


class _TinyAudioEncoder(nn.Module):
    """Minimal offline audio encoder for integration testing."""

    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = _TinyAudioConfig(hidden_size=hidden_size)
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None):
        batch_size = x.size(0)

        class _Out:
            last_hidden_state = torch.zeros(batch_size, 4, 16, device=x.device)

        return _Out()

    def _get_feature_vector_attention_mask(
        self, feature_vector_length: int, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        return torch.ones(
            attention_mask.size(0),
            feature_vector_length,
            dtype=torch.int,
            device=attention_mask.device,
        )


class _TinyMoonshineModel:
    """Mock Moonshine wrapper exposing ``encoder``."""

    def __init__(self) -> None:
        self.encoder = _TinyAudioEncoder(hidden_size=16)


class _DummyFeatureExtractor:
    """Minimal feature extractor returning float32 waveform tensors."""

    def __call__(
        self,
        waveform: np.ndarray,
        sampling_rate: int = 16000,
        return_tensors: str = "pt",
    ) -> SimpleNamespace:
        assert sampling_rate == 16000
        assert return_tensors == "pt"
        return SimpleNamespace(
            input_values=torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)
        )


def _build_offline_pruned_tokenizer(extra_words: list[str]) -> PrunedTokenizer:
    """Build a download-free ``PrunedTokenizer`` with ``<vi_en>``."""
    special_tokens = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "<mask>",
    ]
    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(special_tokens)}
    for word in extra_words:
        if word not in vocab:
            vocab[word] = len(vocab)
    vocab["<unused_pruned_0>"] = len(vocab)

    payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": idx,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for idx, tok in enumerate(special_tokens)
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as tmp:
        json.dump(payload, tmp)
        tmp.flush()
        base_tok = PreTrainedTokenizerFast(
            tokenizer_file=tmp.name,
            bos_token="<bos>",
            eos_token="<eos>",
            unk_token="<unk>",
            pad_token="<pad>",
            mask_token="<mask>",
        )
    kept_old_ids = [
        idx
        for tok, idx in sorted(base_tok.get_vocab().items(), key=lambda x: x[1])
        if tok != "<unused_pruned_0>"
    ]
    return PrunedTokenizer(
        base_tokenizer=base_tok,
        kept_old_ids=kept_old_ids,
        added_special_tokens=[DEFAULT_TASK_TOKEN],
    )


def test_normalize_text():
    """Verify lowercase, curly-quote handling, and punctuation stripping."""
    assert normalize_text("Hello, world! It\u2019s 2026.") == "hello world it s 2026"
    assert normalize_text("  a \u2014 b  ") == "a b"


def test_bleu_and_chrfpp_exact_and_partial():
    """Verify BLEU-1..4 and chrF++ on exact matches and mismatches."""
    refs = ["the cat sat on the mat", "she went to the market"]
    hyps_exact = list(refs)
    bleu_exact = compute_bleu_scores(hyps_exact, refs)
    assert bleu_exact["bleu-1"] == pytest.approx(100.0, abs=1e-4)
    assert bleu_exact["bleu-4"] == pytest.approx(100.0, abs=1e-4)
    assert compute_chrfpp(hyps_exact, refs) == pytest.approx(100.0, abs=1e-4)

    hyps_partial = ["the cat sat on a mat", "he went to market"]
    bleu_partial = compute_bleu_scores(hyps_partial, refs)
    assert 0.0 < bleu_partial["bleu-4"] < bleu_partial["bleu-1"] < 100.0
    assert 0.0 < compute_chrfpp(hyps_partial, refs) < 100.0

    assert compute_bleu_scores([], [])["bleu-4"] == 0.0
    assert compute_chrfpp([], []) == 0.0


def test_repeat_rate():
    """Verify 3-gram repetition detection inside single outputs."""
    assert has_repeated_ngram("a b c a b c", n=3) is True
    assert has_repeated_ngram("the quick brown fox", n=3) is False
    assert has_repeated_ngram("yes yes", n=3) is False

    hyps = ["one two three one two three", "no repeats here at all", "a b c d"]
    assert compute_repeat_rate(hyps, n=3) == pytest.approx(1.0 / 3.0)
    assert compute_repeat_rate([]) == 0.0


def test_non_latin_rate():
    """Verify non-Latin detection allows accented Latin and flags other scripts."""
    assert has_non_latin_char("Hello world from Hu\u1ebf, 1929!") is False
    assert has_non_latin_char("T\u1ea3 Kh\u00e2u Minh") is False
    assert has_non_latin_char("hello \u4f60\u597d") is True
    assert has_non_latin_char("test \uc548\ub155") is True
    assert has_non_latin_char("privet \u043f\u0440\u0438\u0432\u0435\u0442") is True

    hyps = [
        "clean english",
        "mixed \u4e2d\u6587 text",
        "also \u0442\u0435\u0441\u0442",
        "ok!",
    ]
    assert compute_non_latin_rate(hyps) == pytest.approx(0.5)
    assert compute_non_latin_rate([]) == 0.0


def test_cut_rate_and_length_stats():
    """Verify canvas cut rate and length ratio calculations."""
    assert compute_cut_rate([True, False, True, False]) == pytest.approx(0.5)
    assert compute_cut_rate([]) == 0.0

    stats = compute_length_stats([8, 12], [10, 10])
    assert stats["mean_pred_length"] == pytest.approx(10.0)
    assert stats["mean_ref_length"] == pytest.approx(10.0)
    assert stats["length_ratio"] == pytest.approx(1.0)


def test_compute_metrics_and_report_generation(tmp_path: Path):
    """Verify combined metrics computation and Markdown report generation."""
    refs = ["Mir Tobacco Company, 1929", "They may try to exert more control."]
    hyps = ["mir tobacco company 1929", "they may try to exert control"]
    metrics = compute_metrics(
        hyps,
        refs,
        pred_lengths=[5, 6],
        ref_lengths=[5, 7],
        cut_flags=[False, True],
        timed_times=[0.1, 0.2],
        timed_audio_durations=[2.0, 4.0],
        timed_tokens=11,
    )
    assert metrics["bleu-4"] > metrics["bleu-4-raw"]
    assert metrics["cut_rate"] == pytest.approx(0.5)
    assert metrics["rtf"] == pytest.approx(0.3 / 6.0)
    assert metrics["tokens_per_sec"] == pytest.approx(11 / 0.3)

    json_path = tmp_path / "run.json"
    json_path.write_text(
        json.dumps(
            {
                "config": {
                    "repo_id": "aiai-laboratory/diffusion-speech-translation-from-vi-v1",
                    "dataset_id": "test",
                    "limit": 2,
                    "batch_size": 2,
                    "iterations": 4,
                    "length_mode": "predicted",
                },
                "summary": {"english": metrics},
                "details": {
                    "english": {
                        "refs": refs,
                        "hyps": hyps,
                        "lengths": [5, 6],
                        "ref_lengths": [5, 7],
                        "cut_flags": [False, True],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    run = _load_run(str(json_path), 0)
    report = build_report_markdown([run], num_samples=2)
    assert "## Comparison Table" in report
    assert "## Metric Definitions" in report
    assert "## Qualitative Samples" in report
    assert "## Run Settings" in report
    assert "TBD" in report


def test_eval_vi2en_tiny_pruned_checkpoint_on_test_data(tmp_path: Path):
    """Save a tiny random pruned ModernBERT checkpoint and evaluate 4 test samples."""
    val_json = PROJECT_ROOT / "test" / "test_data" / "vietspeech_val_sample.json"
    sample_mp3 = PROJECT_ROOT / "test" / "test_data" / "test_sample.mp3"
    val_data = json.loads(val_json.read_text(encoding="utf-8"))
    raw_mp3 = sample_mp3.read_bytes()

    rows = [
        {"audio": {"bytes": raw_mp3}, "english": val_data["english"][i]}
        for i in range(4)
    ]

    extra_words = sorted(
        {tok for ref in val_data["english"][:4] for tok in ref.split()}
    )
    tok = _build_offline_pruned_tokenizer(extra_words)

    mb_cfg = ModernBertConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        mask_token_id=tok.mask_token_id,
        unk_token_id=tok.unk_token_id,
        cls_token_id=tok.bos_token_id,
        sep_token_id=tok.eos_token_id,
        tie_word_embeddings=True,
        max_position_embeddings=128,
        embedding_dropout=0.0,
        attention_dropout=0.0,
        mlp_dropout=0.0,
    )
    config = DiscreteDiffusionConfig(
        backbone_config=mb_cfg.to_dict(),
        dataset_type="vi2en_mmbert",
        audio_encoder_name="UsefulSensors/moonshine-streaming-tiny",
        pretrained_audio_encoder=False,
        audio_fusion_strategy="prefix",
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        train_buffer_ratio=0.25,
        train_buffer_min=4,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )

    ckpt_dir = tmp_path / "tiny_mmbert_ckpt"
    ckpt_dir.mkdir()
    tok.save_pretrained(ckpt_dir)
    (ckpt_dir / "config.json").write_text(
        json.dumps(config.to_dict(), indent=2), encoding="utf-8"
    )

    with patch(
        "transformers.MoonshineStreamingModel",
        side_effect=lambda *a, **kw: _TinyMoonshineModel(),
    ):
        model = DiscreteDiffusionModel(config)
        state_dict = {k: v.clone() for k, v in model.state_dict().items()}
        save_file(state_dict, str(ckpt_dir / "model.safetensors"))

        loaded_model, loaded_tok, _, is_pruned = load_model_and_tokenizer(
            str(ckpt_dir), device="cpu"
        )

    assert is_pruned is True
    assert isinstance(loaded_tok, PrunedTokenizer)
    assert loaded_model.backbone_adapter.model_type == "modernbert"

    for length_mode in ("oracle", "predicted", "syllable"):
        summary, details = run_evaluation(
            model=loaded_model,
            tokenizer=loaded_tok,
            feature_extractor=_DummyFeatureExtractor(),
            rows=rows,
            device="cpu",
            batch_size=2,
            iterations=2,
            length_mode=length_mode,
            length_beam=1,
            max_length=16,
            warmup_batches=1,
            show_progress=False,
        )
        assert len(details["refs"]) == 4
        assert len(details["hyps"]) == 4
        assert len(details["cut_flags"]) == 4
        assert 0.0 <= summary["bleu-4"] <= 100.0
        assert 0.0 <= summary["chrf++"] <= 100.0
        assert 0.0 <= summary["cut_rate"] <= 1.0
        assert 0.0 <= summary["repeat_3gram_rate"] <= 1.0
        assert 0.0 <= summary["non_latin_rate"] <= 1.0
        assert summary["avg_time_per_sample_sec"] >= 0.0
