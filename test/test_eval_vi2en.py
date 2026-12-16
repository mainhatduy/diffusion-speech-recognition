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
from transformers import ModernBertConfig, PreTrainedTokenizerFast, XLMRobertaConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "model-manager"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_vi2en import (
    _finalize_output,
    align_fleurs_vi2en_records,
    compute_adjacent_repeat_rate,
    compute_bleu_scores,
    compute_chrfpp,
    compute_cut_rate,
    compute_duration_bucket_metrics,
    compute_length_stats,
    compute_metrics,
    compute_moonshine_num_frames,
    compute_non_latin_rate,
    compute_repeat_rate,
    count_vi_syllables,
    evaluate_syllable_length_on_rows,
    has_adjacent_repeat,
    has_non_latin_char,
    has_repeated_ngram,
    load_fleurs_vi2en_split,
    load_model_and_tokenizer,
    normalize_text,
    resolve_prefix_tokens,
    run_evaluation,
    split_audio_at_pauses,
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


def _build_offline_xlmr_tokenizer(extra_words: list[str]) -> PreTrainedTokenizerFast:
    """Build a download-free legacy-style WordLevel tokenizer with ``<vi_en>``."""
    special_tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", DEFAULT_TASK_TOKEN]
    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(special_tokens)}
    for word in extra_words:
        if word not in vocab:
            vocab[word] = len(vocab)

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
        return PreTrainedTokenizerFast(
            tokenizer_file=tmp.name,
            bos_token="<bos>",
            eos_token="<eos>",
            unk_token="<unk>",
            pad_token="<pad>",
            mask_token="<mask>",
            additional_special_tokens=[DEFAULT_TASK_TOKEN],
        )


def _make_tiny_mmbert_model(tok: PrunedTokenizer) -> DiscreteDiffusionModel:
    """Instantiate a tiny offline ModernBERT DiscreteDiffusionModel."""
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
    with patch(
        "transformers.MoonshineStreamingModel",
        side_effect=lambda *a, **kw: _TinyMoonshineModel(),
    ):
        return DiscreteDiffusionModel(config).eval()


def _make_tiny_legacy_xlmr_model(
    tok: PreTrainedTokenizerFast,
) -> DiscreteDiffusionModel:
    """Instantiate a tiny offline legacy XLM-R DiscreteDiffusionModel."""
    xlmr_cfg = XLMRobertaConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        type_vocab_size=1,
        max_position_embeddings=128,
    )
    config = DiscreteDiffusionConfig(
        backbone_config=xlmr_cfg.to_dict(),
        dataset_type="speech_translation_multitask",
        audio_encoder_name="UsefulSensors/moonshine-streaming-tiny",
        pretrained_audio_encoder=False,
        audio_fusion_strategy="prefix",
        tokenizer_type="auto",
        use_modality_embedding=False,
        use_train_buffer=False,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    with patch(
        "transformers.MoonshineStreamingModel",
        side_effect=lambda *a, **kw: _TinyMoonshineModel(),
    ):
        return DiscreteDiffusionModel(config).eval()


def test_resolve_prefix_tokens_mmbert_vs_legacy_xlmr():
    """Verify mmBERT uses [<vi_en>, BOS] matching training while legacy v1 uses [BOS, <vi_en>]."""
    import random

    from data.vi2en_mmbert import StreamingVi2EnMmBertDataset

    words = ["Therefore", "divide", "the", "land"]
    pruned_tok = _build_offline_pruned_tokenizer(words)
    mmbert_model = _make_tiny_mmbert_model(pruned_tok)
    vi_en_id = pruned_tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)

    assert resolve_prefix_tokens(mmbert_model, pruned_tok) == [
        vi_en_id,
        pruned_tok.bos_token_id,
    ]

    # Confirm exact parity with StreamingVi2EnMmBertDataset._process_row prefix layout.
    ds = StreamingVi2EnMmBertDataset(
        args=SimpleNamespace(max_length=64),
        hf_dataset=[],
        tokenizer=pruned_tok,
        vi_en_token_id=vi_en_id,
        is_train=False,
        use_train_buffer=False,
    )
    sample = ds._process_row(
        {
            "embedding_bytes": np.ones((4, 16), dtype=np.float16).tobytes(),
            "shape": [4, 16],
            "audio_length": 4,
            "en_input_ids": pruned_tok.encode(
                "Therefore divide the land", add_special_tokens=False
            ),
            "vi_text": "vi",
            "vi_syllable_count": 1,
        },
        sample_counter=1,
        rng=random.Random(0),
    )
    assert sample is not None
    assert sample["source"][:2].tolist() == resolve_prefix_tokens(
        mmbert_model, pruned_tok
    )

    # Legacy XLM-R v1 must retain [BOS, <vi_en>].
    xlmr_tok = _build_offline_xlmr_tokenizer(words)
    xlmr_model = _make_tiny_legacy_xlmr_model(xlmr_tok)
    assert resolve_prefix_tokens(xlmr_model, xlmr_tok) == [
        xlmr_tok.bos_token_id,
        xlmr_tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN),
    ]


def test_eval_vi2en_canvas_indexing_and_leading_token_alignment():
    """Verify slot-0/1 prefix alignment and slot-2 leading-token decoding in run_evaluation."""
    words = ["Therefore", "divide", "the", "land"]
    pruned_tok = _build_offline_pruned_tokenizer(words)
    mmbert_model = _make_tiny_mmbert_model(pruned_tok)
    vi_en_id = pruned_tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    expected_ids = pruned_tok.encode(
        "Therefore divide the land", add_special_tokens=False
    )

    captured: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _scripted_denoise(decoder_out, partial_mask, **kwargs):
        captured.append((decoder_out.output_tokens.clone(), partial_mask.clone()))
        out = decoder_out.output_tokens.clone()
        # Fill generated slots starting at index 2, preserving prefix at [0, 1].
        out[0, 2 : 2 + len(expected_ids)] = torch.tensor(expected_ids, dtype=out.dtype)
        out[0, 2 + len(expected_ids)] = pruned_tok.eos_token_id
        return decoder_out._replace(
            output_tokens=out,
            output_masks=torch.zeros_like(out, dtype=torch.bool),
            step=decoder_out.max_step,
        )

    rows = [
        {
            "audio": {"array": np.zeros(1600, dtype=np.float32)},
            "english": "Therefore divide the land",
        }
    ]
    with patch.object(mmbert_model, "denoise_step", side_effect=_scripted_denoise):
        _, details = run_evaluation(
            model=mmbert_model,
            tokenizer=pruned_tok,
            feature_extractor=_DummyFeatureExtractor(),
            rows=rows,
            device="cpu",
            batch_size=1,
            iterations=1,
            length_mode="oracle",
            show_progress=False,
        )

    init_canvas, init_partial = captured[0]
    assert init_canvas[0, :2].tolist() == [vi_en_id, pruned_tok.bos_token_id]
    assert init_partial[0, :2].tolist() == [True, True]
    assert not init_partial[0, 2:].any()
    assert init_canvas[0, 2:].eq(pruned_tok.mask_token_id).all()
    assert details["hyps"] == ["Therefore divide the land"]
    assert details["lengths"] == [len(expected_ids)]

    # Verify _finalize_output preserves slot 2 and stops at first EOS.
    text, gen_len, is_cut = _finalize_output(
        torch.tensor(
            [vi_en_id, pruned_tok.bos_token_id, *expected_ids, pruned_tok.eos_token_id]
        ),
        torch.tensor([True, True, False, False, False, False, False]),
        active_len=7,
        tokenizer=pruned_tok,
    )
    assert text == "Therefore divide the land"
    assert gen_len == len(expected_ids)
    assert is_cut is False

    # Verify legacy XLM-R v1 still uses [BOS, <vi_en>] and keeps slot 2.
    xlmr_tok = _build_offline_xlmr_tokenizer(words)
    xlmr_model = _make_tiny_legacy_xlmr_model(xlmr_tok)
    xlmr_ids = xlmr_tok.encode("Therefore divide the land", add_special_tokens=False)
    xlmr_captured: list[torch.Tensor] = []

    def _scripted_xlmr_denoise(decoder_out, partial_mask, **kwargs):
        xlmr_captured.append(decoder_out.output_tokens.clone())
        out = decoder_out.output_tokens.clone()
        out[0, 2 : 2 + len(xlmr_ids)] = torch.tensor(xlmr_ids, dtype=out.dtype)
        return decoder_out._replace(
            output_tokens=out,
            output_masks=torch.zeros_like(out, dtype=torch.bool),
            step=decoder_out.max_step,
        )

    with patch.object(xlmr_model, "denoise_step", side_effect=_scripted_xlmr_denoise):
        _, xlmr_details = run_evaluation(
            model=xlmr_model,
            tokenizer=xlmr_tok,
            feature_extractor=_DummyFeatureExtractor(),
            rows=rows,
            device="cpu",
            batch_size=1,
            iterations=1,
            length_mode="oracle",
            show_progress=False,
        )
    assert xlmr_captured[0][0, :2].tolist() == [
        xlmr_tok.bos_token_id,
        xlmr_tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN),
    ]
    assert xlmr_details["hyps"] == ["Therefore divide the land"]


def test_precomputed_vs_live_audio_feature_parity():
    """Verify live Moonshine encoding and precomputed audio embeddings yield matching logits."""

    class _DeterministicMoonshineEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _TinyAudioConfig(hidden_size=16)
            self.conv = nn.Conv1d(1, 16, kernel_size=80, stride=80, bias=False)
            with torch.no_grad():
                nn.init.ones_(self.conv.weight)
                self.conv.weight.mul_(0.01)

        def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None):
            feats = self.conv(x.unsqueeze(1)).transpose(1, 2)
            if attention_mask is None:
                attn = torch.ones(feats.size(0), feats.size(1), dtype=torch.long)
            else:
                attn = (
                    attention_mask.view(x.size(0), feats.size(1), 80).any(dim=-1).long()
                )

            class _Out:
                last_hidden_state = feats
                attention_mask = attn

            return _Out()

    class _DeterministicMoonshineWrapper:
        def __init__(self) -> None:
            self.encoder = _DeterministicMoonshineEncoder()

    tok = _build_offline_pruned_tokenizer(["hello", "world"])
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
    dlm_cfg = DiscreteDiffusionConfig(
        backbone_config=mb_cfg.to_dict(),
        dataset_type="vi2en_mmbert",
        audio_encoder_name="UsefulSensors/moonshine-streaming-tiny",
        pretrained_audio_encoder=False,
        audio_fusion_strategy="prefix",
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    with patch(
        "transformers.MoonshineStreamingModel",
        side_effect=lambda *a, **kw: _DeterministicMoonshineWrapper(),
    ):
        model = DiscreteDiffusionModel(dlm_cfg).eval()

    # Build variable-length raw audio padded to a multiple of 80 as in eval_vi2en.py.
    wav_a = torch.linspace(-0.5, 0.5, 240)
    wav_b = torch.linspace(-0.2, 0.2, 160)
    raw_audio = torch.zeros(2, 240)
    raw_mask = torch.zeros(2, 240, dtype=torch.long)
    raw_audio[0, :240] = wav_a
    raw_audio[1, :160] = wav_b
    raw_mask[0, :240] = 1
    raw_mask[1, :160] = 1

    with torch.no_grad():
        enc_out = model.audio_encoder(raw_audio, attention_mask=raw_mask)
        precomp_embeds = enc_out.last_hidden_state
        precomp_mask = enc_out.attention_mask

    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    canvas = torch.tensor(
        [
            [vi_en_id, tok.bos_token_id, tok.mask_token_id, tok.mask_token_id],
            [vi_en_id, tok.bos_token_id, tok.mask_token_id, tok.pad_token_id],
        ],
        dtype=torch.long,
    )
    partial_mask = torch.tensor(
        [[True, True, False, False], [True, True, False, False]]
    )
    text_attn = canvas.ne(tok.pad_token_id).int()

    with torch.no_grad():
        logits_live = model(
            canvas,
            partial_mask,
            attention_mask=text_attn,
            audio_features=raw_audio,
            audio_attention_mask=raw_mask,
        )
        logits_precomp = model(
            canvas,
            partial_mask,
            attention_mask=text_attn,
            precomputed_audio_embeds=precomp_embeds,
            precomputed_audio_mask=precomp_mask,
        )

    assert logits_live.shape == logits_precomp.shape
    torch.testing.assert_close(logits_live, logits_precomp, atol=1e-5, rtol=1e-5)


def test_eval_vi2en_predicted_syllable_length_mode_end_to_end():
    """Verify eval_vi2en passes raw audio to SyllableLengthPredictor with [<vi_en>, BOS] and buffer."""
    words = ["Therefore", "divide", "the", "land"]
    tok = _build_offline_pruned_tokenizer(words)
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    expected_ids = tok.encode("Therefore divide the land", add_special_tokens=False)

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
        skip_legacy_length_head=True,
        length_mode="syllable",
        max_syllables=16,
        max_target_len=16,
        syllable_length_nhead=4,
        syllable_length_dropout=0.0,
        infer_buffer_ratio=0.2,
        infer_buffer_min=3,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    with patch(
        "transformers.MoonshineStreamingModel",
        side_effect=lambda *a, **kw: _TinyMoonshineModel(),
    ):
        model = DiscreteDiffusionModel(config).eval()

    # Force SyllableLengthPredictor top-2 English length logits to [4, 6].
    # With ratio=0.2, min=3:
    #   beam 0: pred=4 -> ceil(4 * 1.2) + 3 = 5 + 3 = 8 canvas slots -> total 2 + 8 = 10
    #   beam 1: pred=6 -> ceil(6 * 1.2) + 3 = 8 + 3 = 11 canvas slots -> total 2 + 11 = 13
    with torch.no_grad():
        model.syllable_length_predictor.en_length_head[-1].weight.zero_()
        model.syllable_length_predictor.en_length_head[-1].bias.fill_(-20.0)
        model.syllable_length_predictor.en_length_head[-1].bias[4] = 20.0
        model.syllable_length_predictor.en_length_head[-1].bias[6] = 10.0

    captured: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _scripted_denoise(decoder_out, partial_mask, **kwargs):
        captured.append((decoder_out.output_tokens.clone(), partial_mask.clone()))
        assert kwargs.get("audio_features") is not None
        assert kwargs.get("audio_attention_mask") is not None
        out = decoder_out.output_tokens.clone()
        scores = torch.zeros_like(out, dtype=torch.float32)
        for row_idx in range(out.size(0)):
            out[row_idx, 2 : 2 + len(expected_ids)] = torch.tensor(
                expected_ids, dtype=out.dtype
            )
            out[row_idx, 2 + len(expected_ids) :] = tok.eos_token_id
            scores[row_idx] = -0.5 if row_idx % 2 == 0 else -0.1
        return decoder_out._replace(
            output_tokens=out,
            output_scores=scores,
            output_masks=torch.zeros_like(out, dtype=torch.bool),
            step=decoder_out.max_step,
        )

    rows = [
        {
            "audio": {"array": np.zeros(1600, dtype=np.float32)},
            "english": "Therefore divide the land",
        }
    ]
    # 1. length_beam=1 -> 2 prefix + 8 canvas = 10
    with patch.object(model, "denoise_step", side_effect=_scripted_denoise):
        summary, details = run_evaluation(
            model=model,
            tokenizer=tok,
            feature_extractor=_DummyFeatureExtractor(),
            rows=rows,
            device="cpu",
            batch_size=1,
            iterations=1,
            length_mode="predicted",
            length_beam=1,
            show_progress=False,
        )

    init_tokens, init_partial = captured[0]
    assert init_tokens.shape == (1, 2 + 8)
    assert init_tokens[0, :2].tolist() == [vi_en_id, tok.bos_token_id]
    assert init_partial[0, :2].tolist() == [True, True]
    assert not init_partial[0, 2:].any()
    assert init_tokens[0, 2:].eq(tok.mask_token_id).all()
    assert details["hyps"] == ["Therefore divide the land"]
    assert details["cut_flags"] == [False]
    assert summary["cut_rate"] == 0.0

    # 2. length_beam=2 -> beams of length 10 (padded to 13) and 13
    captured.clear()
    with patch.object(model, "denoise_step", side_effect=_scripted_denoise):
        _, beam_details = run_evaluation(
            model=model,
            tokenizer=tok,
            feature_extractor=_DummyFeatureExtractor(),
            rows=rows,
            device="cpu",
            batch_size=1,
            iterations=1,
            length_mode="predicted",
            length_beam=2,
            show_progress=False,
        )
    beam_tokens, beam_partial = captured[0]
    assert beam_tokens.shape == (2, 2 + 11)
    assert beam_tokens[0, :2].tolist() == [vi_en_id, tok.bos_token_id]
    assert beam_tokens[0, 2:10].eq(tok.mask_token_id).all()
    assert beam_tokens[0, 10:].eq(tok.pad_token_id).all()
    assert beam_partial[0].tolist() == [True, True] + [False] * 11
    assert beam_details["hyps"] == ["Therefore divide the land"]
    assert beam_details["cut_flags"] == [False]


def test_adjacent_and_2gram_repeat_metrics():
    """Verify repeat_1gram_adj_rate and repeat_2gram_rate edge cases."""
    assert has_adjacent_repeat("and and") is True
    assert has_adjacent_repeat("Continue the dance and and watch.") is True
    assert has_adjacent_repeat("The tobacco company,, etc.") is True
    assert has_adjacent_repeat("Dad won't eat eat; Mom") is True
    assert has_adjacent_repeat("Yes, yes! Wait... really?") is False
    assert has_adjacent_repeat("Clean English sentence.") is False

    hyps = [
        "the the quick fox",
        "company,, 1929",
        "one two one two",
        "no repeats here",
    ]
    assert compute_adjacent_repeat_rate(hyps) == pytest.approx(0.5)
    assert compute_repeat_rate(hyps, n=2) == pytest.approx(0.25)
    assert compute_adjacent_repeat_rate([]) == 0.0

    metrics = compute_metrics(
        hyps,
        ["the quick fox", "company 1929", "one two", "no repeats here"],
        timed_times=[0.01, 0.02, 0.03, 0.04],
        timed_audio_durations=[1.0, 1.0, 1.0, 1.0],
    )
    assert metrics["repeat_1gram_adj_rate"] == pytest.approx(0.5)
    assert metrics["repeat_2gram_rate"] == pytest.approx(0.25)
    assert metrics["latency_p50_ms"] == pytest.approx(25.0)
    assert metrics["latency_p95_ms"] > metrics["latency_p50_ms"]


def test_fleurs_vi2en_alignment_dedup_and_cache(tmp_path: Path):
    """Verify FLEURS en_us deduplication, vi_vn join, integrity stats, and cache roundtrip."""
    sample_mp3 = PROJECT_ROOT / "test" / "test_data" / "test_sample.mp3"
    raw_mp3 = sample_mp3.read_bytes()

    # Duplicate en_us ID=10 across speakers, plus ID=20; unmatched ID=99 in vi_vn; empty audio row ID=30.
    en_rows = [
        {"id": 10, "raw_transcription": "Hello world.", "transcription": "hello world"},
        {"id": 10, "raw_transcription": "Hello world.", "transcription": "hello world"},
        {
            "id": 20,
            "raw_transcription": "Good morning!",
            "transcription": "good morning",
        },
        {
            "id": 30,
            "raw_transcription": "Empty audio row.",
            "transcription": "empty audio row",
        },
    ]
    vi_rows = [
        {
            "id": 10,
            "audio": {"bytes": raw_mp3, "path": "10_a.wav"},
            "raw_transcription": "Xin chào thế giới.",
            "transcription": "xin chào thế giới",
        },
        {
            "id": 10,
            "audio": {"bytes": raw_mp3, "path": "10_b.wav"},
            "raw_transcription": "Xin chào thế giới.",
            "transcription": "xin chào thế giới",
        },
        {
            "id": 20,
            "audio": {"bytes": raw_mp3, "path": "20_a.wav"},
            "raw_transcription": "",
            "transcription": "chào buổi sáng",
        },
        {
            "id": 30,
            "audio": {"bytes": b"", "path": "30.wav"},
            "raw_transcription": "Không có âm thanh",
            "transcription": "",
        },
        {
            "id": 99,
            "audio": {"bytes": raw_mp3, "path": "99.wav"},
            "raw_transcription": "Không khớp",
            "transcription": "",
        },
    ]

    aligned, stats = align_fleurs_vi2en_records(
        vi_rows, en_rows, split="validation", decode_audio=True
    )
    assert len(aligned) == 3
    assert [r["id"] for r in aligned] == [10, 10, 20]
    assert aligned[0]["english"] == "Hello world."
    assert aligned[0]["vietnamese"] == "Xin chào thế giới."
    assert (
        aligned[0]["vi_syllable_count"] == count_vi_syllables("Xin chào thế giới.") == 4
    )
    assert aligned[2]["vietnamese"] == "chào buổi sáng"

    assert stats["unique_en_ids"] == 3
    assert stats["retained_utterances"] == 3
    assert stats["retained_unique_ids"] == 2
    assert stats["matched_rate_of_retained"] == pytest.approx(1.0)
    assert stats["empty_audio_rows"] == 1
    assert stats["unmatched_rows"] == 1
    assert stats["audio_duration_min_sec"] > 0.0
    assert len(stats["spot_check_samples"]) == 3

    # Write cache and verify reload works without any network access.
    from eval_vi2en import _write_fleurs_cache

    _write_fleurs_cache(
        tmp_path / "validation.parquet",
        tmp_path / "validation_stats.json",
        aligned,
        stats,
    )
    cached_rows, cached_stats = load_fleurs_vi2en_split(
        "validation", cache_dir=tmp_path
    )
    assert len(cached_rows) == 3
    assert cached_rows[0]["english"] == "Hello world."
    assert cached_stats["retained_utterances"] == 3


def test_evaluate_syllable_length_on_rows():
    """Verify SyllableLengthPredictor evaluation reports MAE and buffer coverage."""
    words = ["Therefore", "divide", "the", "land"]
    tok = _build_offline_pruned_tokenizer(words)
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
    cfg = DiscreteDiffusionConfig(
        backbone_config=mb_cfg.to_dict(),
        dataset_type="vi2en_mmbert",
        audio_encoder_name="UsefulSensors/moonshine-streaming-tiny",
        pretrained_audio_encoder=False,
        audio_fusion_strategy="prefix",
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        length_mode="syllable",
        max_syllables=16,
        max_target_len=16,
        syllable_length_nhead=4,
        syllable_length_dropout=0.0,
        infer_buffer_ratio=0.2,
        infer_buffer_min=3,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    with patch(
        "transformers.MoonshineStreamingModel",
        side_effect=lambda *a, **kw: _TinyMoonshineModel(),
    ):
        model = DiscreteDiffusionModel(cfg).eval()

    with torch.no_grad():
        model.syllable_length_predictor.syllable_cls_head.weight.zero_()
        model.syllable_length_predictor.syllable_cls_head.bias.fill_(-20.0)
        model.syllable_length_predictor.syllable_cls_head.bias[3] = 20.0
        model.syllable_length_predictor.en_length_head[-1].weight.zero_()
        model.syllable_length_predictor.en_length_head[-1].bias.fill_(-20.0)
        model.syllable_length_predictor.en_length_head[-1].bias[4] = 20.0

    rows = [
        {
            "audio": {"array": np.zeros(1600, dtype=np.float32)},
            "vietnamese": "Do đó chia đất",
            "english": "Therefore divide the land",
        },
        {
            "audio": {"array": np.zeros(1600, dtype=np.float32)},
            "vietnamese": "chia đất",
            "english": "divide land",
        },
    ]
    lp_stats = evaluate_syllable_length_on_rows(
        model=model,
        tokenizer=tok,
        feature_extractor=_DummyFeatureExtractor(),
        rows=rows,
        device="cpu",
        batch_size=2,
    )
    assert lp_stats is not None
    assert lp_stats["num_samples"] == 2
    assert lp_stats["syl_mae"] == pytest.approx(1.0)
    assert lp_stats["en_mae"] == pytest.approx(1.0)
    assert lp_stats["calibrated_coverage"] == pytest.approx(1.0)
    assert lp_stats["calibrated_mean_wasted_slots"] == pytest.approx(4.0)
    assert "duration_buckets" in lp_stats
    assert lp_stats["duration_buckets"][0]["bucket"] == "<8s"
    assert lp_stats["duration_buckets"][0]["count"] == 2


def test_duration_bucket_metrics_and_moonshine_frames():
    """Verify Moonshine frame rate (50 Hz) and duration-bucket metric aggregation."""
    # 16,000 samples (1.0s) -> 50 frames; 128,000 samples (8.0s) -> 400 frames.
    assert compute_moonshine_num_frames(0) == 0
    assert compute_moonshine_num_frames(16000) == 50
    assert compute_moonshine_num_frames(128000) == 400

    hyps = ["hello world", "the cat sat", "big house on hill", "far away sea"]
    refs = ["hello world", "the cat sat", "big house on hill", "far away sea"]
    durs = [5.0, 9.5, 13.0, 18.0]
    buckets = compute_duration_bucket_metrics(
        hyps,
        refs,
        durs,
        pred_lengths=[2, 3, 4, 3],
        ref_lengths=[2, 3, 4, 3],
        cut_flags=[False, False, False, False],
    )
    assert [b["bucket"] for b in buckets] == ["<8s", "8-12s", "12-16s", ">16s"]
    for b in buckets:
        assert b["count"] == 1
        assert b["bleu-1"] == pytest.approx(100.0, abs=1e-4)
        assert b["chrf++"] == pytest.approx(100.0, abs=1e-4)
        assert b["mean_moonshine_frames"] == pytest.approx(
            compute_moonshine_num_frames(round(b["mean_duration_sec"] * 16000))
        )


def test_split_audio_at_pauses_boundaries_and_eval_joining():
    """Verify pause chunking leaves short/empty audio untouched, splits at silence, and joins text."""
    sr = 16000
    # Empty and silent arrays remain safe.
    empty = np.zeros(0, dtype=np.float32)
    assert len(split_audio_at_pauses(empty, sample_rate=sr, chunk_max_sec=8.0)) == 1

    silent_long = np.zeros(14 * sr, dtype=np.float32)
    silent_chunks = split_audio_at_pauses(
        silent_long, sample_rate=sr, chunk_max_sec=8.0, chunk_min_sec=2.5
    )
    assert len(silent_chunks) == 2
    assert sum(len(c) for c in silent_chunks) == len(silent_long)
    assert all(len(c) <= 8 * sr for c in silent_chunks)

    # Short audio <= chunk_max_sec is untouched.
    short_wav = np.ones(5 * sr, dtype=np.float32)
    short_chunks = split_audio_at_pauses(
        short_wav, sample_rate=sr, chunk_max_sec=8.0, chunk_min_sec=2.5
    )
    assert len(short_chunks) == 1
    np.testing.assert_array_equal(short_chunks[0], short_wav)

    # Long audio (12s) with an explicit silence pause centered at 6.0s splits inside [5.5s, 6.5s].
    wav = np.ones(12 * sr, dtype=np.float32) * 0.5
    wav[int(5.6 * sr) : int(6.4 * sr)] = 0.0
    chunks = split_audio_at_pauses(
        wav, sample_rate=sr, chunk_max_sec=8.0, chunk_min_sec=2.5
    )
    assert len(chunks) == 2
    assert int(5.5 * sr) <= len(chunks[0]) <= int(6.5 * sr)
    assert sum(len(c) for c in chunks) == len(wav)

    # Verify run_evaluation with chunk_max_sec > 0 decodes chunks and joins outputs.
    words = ["hello", "world"]
    tok = _build_offline_pruned_tokenizer(words)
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
    cfg = DiscreteDiffusionConfig(
        backbone_config=mb_cfg.to_dict(),
        dataset_type="vi2en_mmbert",
        audio_encoder_name="UsefulSensors/moonshine-streaming-tiny",
        pretrained_audio_encoder=False,
        audio_fusion_strategy="prefix",
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    with patch(
        "transformers.MoonshineStreamingModel",
        side_effect=lambda *a, **kw: _TinyMoonshineModel(),
    ):
        model = DiscreteDiffusionModel(cfg).eval()

    hello_id = tok.convert_tokens_to_ids("hello")

    def _const_logits(prev_tokens, *args, **kwargs):
        out = torch.full((prev_tokens.size(0), prev_tokens.size(1), len(tok)), -10.0)
        out[:, :, hello_id] = 5.0
        return out

    rows = [{"audio": {"array": wav}, "english": "hello hello"}]
    with patch.object(model, "forward", side_effect=_const_logits):
        _, details = run_evaluation(
            model=model,
            tokenizer=tok,
            feature_extractor=_DummyFeatureExtractor(),
            rows=rows,
            device="cpu",
            batch_size=1,
            iterations=2,
            length_mode="oracle",
            show_progress=False,
            chunk_max_sec=8.0,
            chunk_min_sec=2.5,
        )
    assert details["num_chunks"] == [2]
    assert len(details["hyps"][0].split()) >= 2
