"""Tests for SyllableLengthPredictor, separate length training stage, inference, and metrics."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from test_mmbert_backbone import (
    _make_pruned_tokenizer,
    _make_tiny_modernbert_config,
    _TinyAudioConfig,
    _TinyMoonshineModel,
)
from transformers import AutoModelForMaskedLM

from data.collator import DiscreteDiffusionDataCollator
from data.vi2en_mmbert import StreamingVi2EnMmBertDataset
from dd_generator import DiscreteDiffusionGenerator, DiscreteDiffusionGeneratorArguments
from model.configuration_dlm import DiscreteDiffusionConfig
from model.dd_model import (
    DiscreteDiffusionModelArguments,
    DiscreteDiffusionXLMRModel,
)
from model.modeling_dlm import DiscreteDiffusionModel
from model.syllable_length_predictor import (
    SyllableLengthPredictor,
    calibrate_inference_buffer,
    compute_canvas_length,
    snapshot_generator_checksums,
    verify_generator_unchanged,
    verify_length_stage_wiring,
)
from trainer.dd_trainer import (
    DiscreteDiffusionTrainingArguments,
    SyllableLengthTrainer,
    compute_length_metrics,
)
from utils import load_ckpt


def _build_tiny_xlmr_model(
    tok,
    length_mode: str = "syllable",
    max_syllables: int = 16,
    max_target_len: int = 16,
    infer_buffer_ratio: float = 0.1,
    infer_buffer_min: int = 2,
):
    """Build a tiny download-free DiscreteDiffusionXLMRModel for tests."""
    mb_cfg = _make_tiny_modernbert_config(tok)
    hf_model = AutoModelForMaskedLM.from_config(mb_cfg)
    args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=6,
        diffusion_type="absorbing",
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        train_buffer_ratio=0.25,
        train_buffer_min=4,
        length_mode=length_mode,
        max_syllables=max_syllables,
        max_target_len=max_target_len,
        syllable_length_nhead=4,
        syllable_length_dropout=0.0,
    )
    args.dataset_type = "vi2en_mmbert"
    args.audio_encoder_name = "UsefulSensors/moonshine-streaming-medium"
    args.infer_buffer_ratio = infer_buffer_ratio
    args.infer_buffer_min = infer_buffer_min

    with (
        patch(
            "transformers.MoonshineStreamingModel", return_value=_TinyMoonshineModel()
        ),
        patch(
            "transformers.AutoConfig.from_pretrained", return_value=_TinyAudioConfig(16)
        ),
    ):
        return DiscreteDiffusionXLMRModel(args, tok, hf_model)


def _build_tiny_hf_dlm_model(
    tok,
    length_mode: str = "syllable",
    max_syllables: int = 16,
    max_target_len: int = 16,
    infer_buffer_ratio: float = 0.1,
    infer_buffer_min: int = 2,
):
    """Build a tiny download-free HuggingFace DiscreteDiffusionModel for tests."""
    mb_cfg = _make_tiny_modernbert_config(tok)
    dlm_cfg = DiscreteDiffusionConfig(
        backbone_config=mb_cfg.to_dict(),
        num_diffusion_timesteps=6,
        diffusion_type="absorbing",
        dataset_type="vi2en_mmbert",
        audio_encoder_name="UsefulSensors/moonshine-streaming-medium",
        audio_fusion_strategy="prefix",
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        train_buffer_ratio=0.25,
        train_buffer_min=4,
        length_mode=length_mode,
        max_syllables=max_syllables,
        max_target_len=max_target_len,
        syllable_length_nhead=4,
        syllable_length_dropout=0.0,
        infer_buffer_ratio=infer_buffer_ratio,
        infer_buffer_min=infer_buffer_min,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        pretrained_audio_encoder=False,
    )
    with (
        patch(
            "transformers.MoonshineStreamingModel", return_value=_TinyMoonshineModel()
        ),
        patch(
            "transformers.AutoConfig.from_pretrained", return_value=_TinyAudioConfig(16)
        ),
    ):
        return DiscreteDiffusionModel(dlm_cfg)


def test_syllable_length_predictor_shapes_masks_and_teacher_forcing():
    """Verify output shapes, padding invariance, duration sensitivity, and teacher forcing."""
    torch.manual_seed(0)
    predictor = SyllableLengthPredictor(
        hidden_size=32,
        max_syllables=20,
        max_target_len=24,
        nhead=4,
        dropout=0.0,
    ).eval()

    audio = torch.randn(2, 6, 32)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.int)
    true_syl = torch.tensor([5, 11], dtype=torch.long)
    true_en = torch.tensor([7, 13], dtype=torch.long)

    out_tf = predictor(audio, mask, true_syllable_count=true_syl)
    assert out_tf["syllable_logits"].shape == (2, 21)
    assert out_tf["syllable_reg"].shape == (2,)
    assert out_tf["en_logits"].shape == (2, 25)
    assert out_tf["pred_syllable_count"].shape == (2,)
    assert out_tf["pred_en_len"].shape == (2,)

    # Corrupting masked-out frames must not change sample 0 predictions.
    audio_perturbed = audio.clone()
    audio_perturbed[0, 4:, :] = 1e4
    out_perturbed = predictor(audio_perturbed, mask, true_syllable_count=true_syl)
    torch.testing.assert_close(
        out_tf["syllable_logits"], out_perturbed["syllable_logits"]
    )
    torch.testing.assert_close(out_tf["syllable_reg"], out_perturbed["syllable_reg"])
    torch.testing.assert_close(out_tf["en_logits"], out_perturbed["en_logits"])

    # Inference (true_syllable_count=None) uses predicted syllable count.
    out_infer = predictor(audio, mask, true_syllable_count=None)
    out_forced_pred = predictor(
        audio, mask, true_syllable_count=out_infer["pred_syllable_count"]
    )
    torch.testing.assert_close(out_infer["en_logits"], out_forced_pred["en_logits"])

    # Changing teacher-forced syllable count alters English length logits.
    out_other_syl = predictor(audio, mask, true_syllable_count=torch.tensor([18, 2]))
    assert not torch.allclose(out_tf["en_logits"], out_other_syl["en_logits"])

    # Verify loss formula CE_syl + CE_en + 0.1 * SmoothL1_syl.
    loss, parts = predictor.compute_loss(out_tf, true_syl, true_en)
    expected = parts["ce_syl"] + parts["ce_en"] + 0.1 * parts["smooth_l1_syl"]
    torch.testing.assert_close(loss, expected)

    # All-masked row must remain finite without NaNs.
    zero_mask = torch.tensor([[0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    out_zero = predictor(audio, zero_mask)
    assert torch.isfinite(out_zero["syllable_logits"]).all()
    assert torch.isfinite(out_zero["en_logits"]).all()


def test_length_stage_only_updates_predictor_and_skips_diffusion(tmp_path):
    """Verify frozen generator params stay unchanged and diffusion backbone is skipped."""
    tok = _make_pruned_tokenizer()
    model = _build_tiny_xlmr_model(tok, length_mode="syllable")
    model.configure_length_training(True)
    model.train()

    # Frozen generator submodules stay in eval mode while predictor is in train mode.
    assert model.syllable_length_predictor.training
    assert not model.model.training
    assert not model.audio_projector.training

    for name, param in model.named_parameters():
        if name.startswith("syllable_length_predictor."):
            assert param.requires_grad
        else:
            assert not param.requires_grad

    # Register hook on backbone encoder to guarantee diffusion forward is never called.
    def _forbid_backbone(*_args, **_kwargs):
        raise AssertionError(
            "Backbone encoder must not run during length_training_stage"
        )

    hook = model.model.model.register_forward_pre_hook(_forbid_backbone)

    gen_snapshot = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("syllable_length_predictor.")
    }
    pred_snapshot = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name.startswith("syllable_length_predictor.")
    }

    batch = {
        "net_input": {
            "src_tokens": torch.tensor(
                [[tok.bos_token_id, 5, 6, tok.eos_token_id]], dtype=torch.long
            ),
            "partial_masks": torch.tensor([[True, False, False, False]]),
            "precomputed_audio_embeds": torch.randn(1, 5, 16),
            "precomputed_audio_mask": torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.long),
            "vi_syllable_count": torch.tensor([4], dtype=torch.long),
            "en_token_count": torch.tensor([6], dtype=torch.long),
        },
        "target": torch.tensor(
            [[tok.bos_token_id, 5, 6, 7, 8, 9, 10, tok.eos_token_id]], dtype=torch.long
        ),
    }

    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=1,
        report_to="none",
        use_cpu=True,
        length_training_stage=True,
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=False), tokenizer=tok
    )
    trainer = SyllableLengthTrainer(model=model, args=train_args, generator=gen)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2
    )
    optimizer.zero_grad()
    loss = trainer.compute_loss(model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    hook.remove()

    # Check gradients exist ONLY on syllable_length_predictor.
    has_pred_grad = False
    for name, param in model.named_parameters():
        if name.startswith("syllable_length_predictor."):
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_pred_grad = True
        else:
            assert param.grad is None, f"Frozen param {name} received gradient!"
    assert has_pred_grad

    optimizer.step()

    for name, old_val in gen_snapshot.items():
        torch.testing.assert_close(model.state_dict()[name], old_val)

    assert any(
        not torch.equal(model.state_dict()[name], old_val)
        for name, old_val in pred_snapshot.items()
    )


def test_canvas_construction_with_buffer_clipping_and_legacy_fallback():
    """Verify buffered canvas sizing, max_target_len clipping, and legacy length_trm path."""
    assert (
        compute_canvas_length(
            14, infer_buffer_ratio=0.1, infer_buffer_min=2, max_target_len=128
        )
        == 18
    )
    assert (
        compute_canvas_length(
            0, infer_buffer_ratio=0.1, infer_buffer_min=2, max_target_len=128
        )
        == 2
    )
    assert (
        compute_canvas_length(
            125, infer_buffer_ratio=0.1, infer_buffer_min=2, max_target_len=128
        )
        == 128
    )
    with pytest.raises(ValueError):
        compute_canvas_length(10, max_target_len=0)

    tok = _make_pruned_tokenizer()
    vi_en_id = tok.convert_tokens_to_ids("<vi_en>")
    prefix = torch.tensor([[vi_en_id, tok.bos_token_id]], dtype=torch.long)
    prefix_mask = torch.tensor([[True, True]])
    audio_embeds = torch.randn(1, 5, 16)
    audio_mask = torch.ones(1, 5, dtype=torch.int)

    for model in (
        _build_tiny_xlmr_model(tok, length_mode="syllable", max_target_len=16),
        _build_tiny_hf_dlm_model(tok, length_mode="syllable", max_target_len=16),
    ):
        model.eval()
        # Force predictor to predict en_len = 5 -> ceil(5 * 1.1) + 2 = 8.
        with torch.no_grad():
            model.syllable_length_predictor.en_length_head[-1].weight.zero_()
            model.syllable_length_predictor.en_length_head[-1].bias.fill_(-10.0)
            model.syllable_length_predictor.en_length_head[-1].bias[5] = 10.0

        partial_masks, dec_out = model.initialize_decode_samples(
            prefix,
            prefix_mask,
            prefix_mask,
            oracle_length=False,
            length_beam=1,
            precomputed_audio_embeds=audio_embeds,
            precomputed_audio_mask=audio_mask,
        )
        assert dec_out.output_tokens.shape == (1, 2 + 8)
        assert dec_out.output_tokens[0, :2].tolist() == [vi_en_id, tok.bos_token_id]
        assert dec_out.output_tokens[0, 2:].eq(tok.mask_token_id).all()
        assert partial_masks[0, :2].all()
        assert (~partial_masks[0, 2:]).all()

        # Test clipping at max_target_len=16 when predicted length is 15 -> ceil(16.5)+2=19 -> 16.
        with torch.no_grad():
            model.syllable_length_predictor.en_length_head[-1].bias.fill_(-10.0)
            model.syllable_length_predictor.en_length_head[-1].bias[15] = 10.0
        _, dec_clipped = model.initialize_decode_samples(
            prefix,
            prefix_mask,
            prefix_mask,
            oracle_length=False,
            length_beam=1,
            precomputed_audio_embeds=audio_embeds,
            precomputed_audio_mask=audio_mask,
        )
        assert dec_clipped.output_tokens.shape == (1, 2 + 16)

    # Legacy length_mode must still route through forward_length (length_trm).
    legacy_model = _build_tiny_xlmr_model(tok, length_mode="legacy")
    assert legacy_model.syllable_length_predictor is None
    with patch.object(
        legacy_model,
        "forward_length",
        return_value=torch.zeros(1, 128),
    ) as mock_fwd_len:
        legacy_model.initialize_decode_samples(
            prefix,
            prefix_mask,
            prefix_mask,
            oracle_length=False,
            length_beam=1,
        )
        assert mock_fwd_len.called


def test_length_beam_selection_and_eos_pad_cutoff():
    """Verify length_beam=3 picks highest mean log-prob hypothesis and cuts at EOS/PAD."""
    tok = _make_pruned_tokenizer()
    vi_en_id = tok.convert_tokens_to_ids("<vi_en>")
    prefix = torch.tensor([[vi_en_id, tok.bos_token_id]], dtype=torch.long)
    prefix_mask = torch.tensor([[True, True]])
    audio_embeds = torch.randn(1, 4, 16)
    audio_mask = torch.ones(1, 4, dtype=torch.int)

    for is_hf, model in (
        (False, _build_tiny_xlmr_model(tok, length_mode="syllable", max_target_len=16)),
        (
            True,
            _build_tiny_hf_dlm_model(tok, length_mode="syllable", max_target_len=16),
        ),
    ):
        model.eval()
        # Top-3 predicted English lengths: 2 (canvas=5), 5 (canvas=8), 8 (canvas=11).
        with torch.no_grad():
            model.syllable_length_predictor.en_length_head[-1].weight.zero_()
            model.syllable_length_predictor.en_length_head[-1].bias.fill_(-20.0)
            model.syllable_length_predictor.en_length_head[-1].bias[2] = 10.0
            model.syllable_length_predictor.en_length_head[-1].bias[5] = 9.0
            model.syllable_length_predictor.en_length_head[-1].bias[8] = 8.0

        # Scripted forward returning distinct log-probs depending on active canvas length:
        # beam 0 (canvas=5, seq_len=7): lower confidence on token 7
        # beam 1 (canvas=8, seq_len=10): highest confidence on tokens [8, 9, EOS, PAD...]
        # beam 2 (canvas=11, seq_len=13): medium confidence on token 10
        def _scripted_forward(
            prev_output_tokens, partial_mask, attention_mask=None, **_kw
        ):
            bsz, seq_len = prev_output_tokens.shape
            vocab = len(tok)
            logits = torch.full((bsz, seq_len, vocab), -10.0)
            for b in range(bsz):
                active_len = (
                    int(attention_mask[b].sum().item())
                    if attention_mask is not None
                    else int(prev_output_tokens[b].ne(tok.pad_token_id).sum().item())
                )
                if active_len == 7:
                    # Low confidence (~ -2.3 log-prob -> logit gap ~ 0)
                    logits[b, 2:, :] = 0.0
                    logits[b, 2:4, 7] = 0.5
                    logits[b, 4:, tok.eos_token_id] = 0.5
                elif active_len == 10:
                    # Very high confidence (~ 0.0 log-prob) on [8, 9, EOS, 11, PAD]
                    logits[b, 2, 8] = 20.0
                    logits[b, 3, 9] = 20.0
                    logits[b, 4, tok.eos_token_id] = 20.0
                    logits[b, 5, 11] = 20.0  # Must be cut off after EOS!
                    logits[b, 6:, tok.pad_token_id] = 20.0
                else:
                    # Medium confidence (~ -1.0 log-prob)
                    logits[b, 2:6, 10] = 1.0
                    logits[b, 6:, tok.pad_token_id] = 1.0
            return logits

        with patch.object(model, "forward", side_effect=_scripted_forward):
            if is_hf:
                hyps = model.generate(
                    input_ids=prefix,
                    max_iterations=2,
                    length_beam=3,
                    mbr=1,
                    precomputed_audio_embeds=audio_embeds,
                    precomputed_audio_mask=audio_mask,
                )
            else:
                gen = DiscreteDiffusionGenerator(
                    DiscreteDiffusionGeneratorArguments(
                        oracle_length=False,
                        length_beam=3,
                        mbr=1,
                        max_iterations=2,
                        argmax_decoding=True,
                    ),
                    tokenizer=tok,
                )
                hyps, _ = gen.generate(
                    model,
                    {
                        "net_input": {
                            "src_tokens": prefix,
                            "partial_masks": prefix_mask,
                            "precomputed_audio_embeds": audio_embeds,
                            "precomputed_audio_mask": audio_mask,
                        }
                    },
                )
        assert hyps[0].tolist() == [8, 9]


@patch("transformers.MoonshineStreamingModel")
def test_checkpoint_roundtrip_with_generator_and_length_predictor(
    mock_moonshine_cls, tmp_path
):
    """Verify both HF save_pretrained and Trainer pytorch_model.bin preserve both modules."""
    from transformers import AutoConfig as RealAutoConfig

    real_from_pretrained = RealAutoConfig.from_pretrained

    def _autoconfig_side_effect(name, *args, **kwargs):
        if "moonshine" in str(name):
            return _TinyAudioConfig(hidden_size=16)
        return real_from_pretrained(name, *args, **kwargs)

    mock_moonshine_cls.return_value = _TinyMoonshineModel()
    tok = _make_pruned_tokenizer()

    with patch(
        "transformers.AutoConfig.from_pretrained", side_effect=_autoconfig_side_effect
    ):
        # 1. HuggingFace DiscreteDiffusionModel round trip
        hf_model = _build_tiny_hf_dlm_model(tok, length_mode="syllable").eval()
        hf_dir = tmp_path / "hf_ckpt"
        hf_model.save_pretrained(hf_dir)
        tok.save_pretrained(hf_dir)

        restored_hf = DiscreteDiffusionModel.from_pretrained(hf_dir).eval()
        assert restored_hf.config.length_mode == "syllable"
        assert restored_hf.syllable_length_predictor is not None
        for key, value in hf_model.state_dict().items():
            torch.testing.assert_close(restored_hf.state_dict()[key], value)

        vi_en_id = tok.convert_tokens_to_ids("<vi_en>")
        generated = restored_hf.generate(
            input_ids=torch.tensor([[vi_en_id, tok.bos_token_id]]),
            max_iterations=2,
            length_beam=2,
            precomputed_audio_embeds=torch.randn(1, 3, 16),
            precomputed_audio_mask=torch.ones(1, 3, dtype=torch.int),
        )
        assert generated.ndim == 2

        # 2. Trainer _save (pytorch_model.bin) -> load_ckpt round trip
        xlmr_model = _build_tiny_xlmr_model(tok, length_mode="syllable").eval()
        train_args = DiscreteDiffusionTrainingArguments(
            output_dir=str(tmp_path / "trainer_out"),
            per_device_train_batch_size=1,
            report_to="none",
            use_cpu=True,
            length_training_stage=True,
        )
        gen = DiscreteDiffusionGenerator(
            DiscreteDiffusionGeneratorArguments(oracle_length=False), tokenizer=tok
        )
        trainer = SyllableLengthTrainer(
            model=xlmr_model, args=train_args, generator=gen, tokenizer=tok
        )
        ckpt_dir = tmp_path / "trainer_ckpt"
        trainer._save(output_dir=str(ckpt_dir))

        fresh_xlmr = _build_tiny_xlmr_model(tok, length_mode="syllable").eval()
        load_ckpt(fresh_xlmr, str(ckpt_dir), do_train=False)
        for key, value in xlmr_model.state_dict().items():
            torch.testing.assert_close(fresh_xlmr.state_dict()[key], value)


def test_length_stage_metrics_and_dataset_evaluation(tmp_path):
    """Verify length metrics calculation and SyllableLengthTrainer.evaluate()."""
    preds = np.array(
        [
            [5, 6, 9],  # syl err=0, en err=1, req=8 -> covered (wasted=1)
            [8, 7, 10],  # syl err=1, en err=1, req=9 -> covered (wasted=1)
            [6, 5, 8],  # syl err=2, en err=2, req=8 -> covered (wasted=0)
            [3, 4, 7],  # syl err=3, en err=4, req=9 -> NOT covered (wasted=-2)
        ],
        dtype=np.float64,
    )
    labels = np.array(
        [
            [5, 7],
            [7, 8],
            [8, 7],
            [6, 8],
        ],
        dtype=np.float64,
    )
    metrics = compute_length_metrics((preds, labels))
    assert math.isclose(metrics["syl_mae"], (0 + 1 + 2 + 3) / 4.0)
    assert math.isclose(metrics["syl_exact_acc"], 0.25)
    assert math.isclose(metrics["syl_acc_pm1"], 0.50)
    assert math.isclose(metrics["syl_acc_pm2"], 0.75)
    assert math.isclose(metrics["en_mae"], (1 + 1 + 2 + 4) / 4.0)
    assert math.isclose(metrics["coverage_rate"], 0.75)
    assert math.isclose(metrics["mean_wasted_slots"], 0.0)

    # End-to-end dataset -> collator -> SyllableLengthTrainer.evaluate().
    tok = _make_pruned_tokenizer()
    val_dir = tmp_path / "data" / "validation"
    train_dir = tmp_path / "data" / "train"
    val_dir.mkdir(parents=True)
    train_dir.mkdir(parents=True)
    emb = np.ones((4, 16), dtype=np.float16).tobytes()
    en_ids = tok.encode("hello world good morning", add_special_tokens=False)
    rows = [
        {
            "id": "s1.wav",
            "embedding_bytes": emb,
            "shape": [4, 16],
            "audio_length": 4,
            "en_input_ids": en_ids,
            "en_token_count": len(en_ids),
            "vi_text": "xin chào thế giới",
            "vi_syllable_count": 4,
        },
        {
            "id": "s2.wav",
            "embedding_bytes": emb,
            "shape": [4, 16],
            "audio_length": 4,
            "en_input_ids": en_ids[:2],
            "en_token_count": 2,
            "vi_text": "xin chào",
            "vi_syllable_count": 2,
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), train_dir / "shard_00000.parquet")
    pq.write_table(pa.Table.from_pylist(rows), val_dir / "shard_00000.parquet")

    data_args = SimpleNamespace(
        precomputed_data_dir=str(tmp_path),
        max_length=64,
        streaming_buffer_size=0,
        val_streaming_size=2,
        max_dataset_samples=None,
        use_train_buffer=True,
        train_buffer_ratio=0.25,
        train_buffer_min=4,
    )
    _, val_ds, _ = StreamingVi2EnMmBertDataset.load_data(
        data_args, tok, train=True, valid=True, test=False
    )
    collator = DiscreteDiffusionDataCollator(
        bos_id=tok.bos_token_id, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id
    )
    model = _build_tiny_xlmr_model(tok, length_mode="syllable")
    model.configure_length_training(True)
    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "eval_out"),
        per_device_eval_batch_size=2,
        report_to="none",
        use_cpu=True,
        length_training_stage=True,
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(
            oracle_length=False, infer_buffer_ratio=0.1, infer_buffer_min=2
        ),
        tokenizer=tok,
    )
    trainer = SyllableLengthTrainer(
        model=model,
        args=train_args,
        eval_dataset=val_ds,
        generator=gen,
        data_collator=collator,
    )
    eval_out = trainer.evaluate()
    for key in (
        "eval_loss",
        "eval_syl_mae",
        "eval_syl_exact_acc",
        "eval_syl_acc_pm1",
        "eval_syl_acc_pm2",
        "eval_en_mae",
        "eval_coverage_rate",
        "eval_mean_wasted_slots",
    ):
        assert key in eval_out
        assert math.isfinite(eval_out[key])


def test_calibrate_inference_buffer_grid_search_and_fallback():
    """Verify buffer search picks minimal mean waste reaching coverage_target and handles fallback."""
    # Construct 100 samples where pred=5; 90 have true=5 (req=6), 10 have true=8 (req=9).
    # Default (0.1, 2) gives canvas = ceil(5*1.1)+2 = 8 -> 90% coverage (< 97%).
    # Minimum buffer reaching >= 97% has canvas=9 (ratio=0.0, min=4 -> 9, waste=2.7).
    pred = np.full(100, 5, dtype=np.int64)
    true = np.array([5] * 90 + [8] * 10, dtype=np.int64)

    res = calibrate_inference_buffer(
        pred, true, coverage_target=0.97, max_target_len=128
    )
    assert res["target_reached"] is True
    assert res["num_samples"] == 100
    assert math.isclose(res["default_coverage"], 0.90)
    assert math.isclose(res["default_mean_wasted_slots"], 8.0 - (5 * 0.9 + 8 * 0.1 + 1))
    assert res["chosen_coverage"] >= 0.97
    chosen_canvas = compute_canvas_length(
        5,
        infer_buffer_ratio=res["chosen_ratio"],
        infer_buffer_min=res["chosen_min"],
        max_target_len=128,
    )
    assert chosen_canvas == 9
    assert math.isclose(res["chosen_mean_wasted_slots"], 9.0 - 6.3)

    # Lower target (0.85) allows smaller buffer (ratio=0.0, min=1 -> canvas=6, waste=-0.3).
    res_low = calibrate_inference_buffer(
        pred, true, coverage_target=0.85, max_target_len=128
    )
    assert res_low["target_reached"] is True
    assert res_low["chosen_ratio"] == 0.0
    assert res_low["chosen_min"] == 1
    assert math.isclose(res_low["chosen_coverage"], 0.90)

    # Unreachable target when error exceeds max grid buffer (pred=2, true=20 -> max grid canvas=ceil(2*1.5)+8=11 < 21).
    res_unreach = calibrate_inference_buffer(
        np.array([2, 2]), np.array([20, 20]), coverage_target=0.97, max_target_len=128
    )
    assert res_unreach["target_reached"] is False
    assert res_unreach["chosen_coverage"] == 0.0

    # Simulated linear baseline calibration recovers >= 97% coverage over default (0.1, 2).
    rng = np.random.default_rng(42)
    syl = rng.integers(3, 35, size=200)
    noise = rng.integers(-2, 4, size=200)
    true_en = np.maximum(1, np.round(0.98 * syl + 1.8 + noise)).astype(np.int64)
    pred_lin = np.maximum(0, np.round(0.98 * syl + 1.8)).astype(np.int64)
    res_lin = calibrate_inference_buffer(pred_lin, true_en, coverage_target=0.97)
    assert res_lin["target_reached"] is True
    assert res_lin["chosen_coverage"] >= 0.97
    assert res_lin["default_coverage"] < res_lin["chosen_coverage"]

    # Validation checks
    with pytest.raises(ValueError):
        calibrate_inference_buffer([], [], coverage_target=0.97)
    with pytest.raises(ValueError):
        calibrate_inference_buffer([1, 2], [1], coverage_target=0.97)
    with pytest.raises(ValueError):
        calibrate_inference_buffer([1], [1], coverage_target=1.5)


def test_load_dev_data_never_falls_back_to_validation(tmp_path):
    """Verify load_dev_data reads only data/dev and returns None when missing."""
    tok = _make_pruned_tokenizer()
    train_dir = tmp_path / "data" / "train"
    val_dir = tmp_path / "data" / "validation"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    emb = np.ones((4, 16), dtype=np.float16).tobytes()
    en_ids = tok.encode("hello world", add_special_tokens=False)
    row = {
        "id": "val_only.wav",
        "embedding_bytes": emb,
        "shape": [4, 16],
        "audio_length": 4,
        "en_input_ids": en_ids,
        "en_token_count": len(en_ids),
        "vi_text": "xin chào",
        "vi_syllable_count": 2,
    }
    pq.write_table(pa.Table.from_pylist([row]), train_dir / "shard_00000.parquet")
    pq.write_table(pa.Table.from_pylist([row]), val_dir / "shard_00000.parquet")

    data_args = SimpleNamespace(
        precomputed_data_dir=str(tmp_path),
        max_length=64,
        streaming_buffer_size=0,
        val_streaming_size=5,
        dev_streaming_size=None,
        max_dataset_samples=None,
        use_train_buffer=True,
        train_buffer_ratio=0.25,
        train_buffer_min=4,
    )
    assert StreamingVi2EnMmBertDataset.load_dev_data(data_args, tok) is None

    dev_dir = tmp_path / "data" / "dev"
    dev_dir.mkdir(parents=True)
    dev_en_ids = tok.encode("hello world good morning", add_special_tokens=False)
    dev_row = {
        "id": "dev_sample.wav",
        "embedding_bytes": emb,
        "shape": [4, 16],
        "audio_length": 4,
        "en_input_ids": dev_en_ids,
        "en_token_count": len(dev_en_ids),
        "vi_text": "xin chào thế giới",
        "vi_syllable_count": 4,
    }
    pq.write_table(pa.Table.from_pylist([dev_row]), dev_dir / "shard_00000.parquet")

    dev_ds = StreamingVi2EnMmBertDataset.load_dev_data(data_args, tok)
    assert dev_ds is not None
    dev_items = list(dev_ds)
    assert len(dev_items) == 1
    assert dev_items[0]["en_token_count"] == len(dev_en_ids)
    assert dev_items[0]["vi_syllable_count"] == 4


@patch("transformers.MoonshineStreamingModel")
def test_calibrate_buffer_trainer_persists_checkpoint_config_and_auto_inference(
    mock_moonshine_cls, tmp_path
):
    """Verify calibration updates checkpoint config and inference uses it automatically."""
    from transformers import AutoConfig as RealAutoConfig

    real_from_pretrained = RealAutoConfig.from_pretrained

    def _autoconfig_side_effect(name, *args, **kwargs):
        if "moonshine" in str(name):
            return _TinyAudioConfig(hidden_size=16)
        return real_from_pretrained(name, *args, **kwargs)

    mock_moonshine_cls.return_value = _TinyMoonshineModel()

    tok = _make_pruned_tokenizer()
    dev_dir = tmp_path / "data" / "dev"
    dev_dir.mkdir(parents=True)
    emb = np.ones((4, 16), dtype=np.float16).tobytes()
    en_ids = tok.encode(
        "hello world good morning test sentence", add_special_tokens=False
    )
    rows = [
        {
            "id": f"dev_{i}.wav",
            "embedding_bytes": emb,
            "shape": [4, 16],
            "audio_length": 4,
            "en_input_ids": en_ids,  # len=6 -> required canvas = 7
            "en_token_count": len(en_ids),
            "vi_text": "xin chào thế giới",
            "vi_syllable_count": 4,
        }
        for i in range(4)
    ]
    pq.write_table(pa.Table.from_pylist(rows), dev_dir / "shard_00000.parquet")

    data_args = SimpleNamespace(
        precomputed_data_dir=str(tmp_path),
        max_length=64,
        streaming_buffer_size=0,
        val_streaming_size=4,
        dev_streaming_size=None,
        max_dataset_samples=None,
        use_train_buffer=True,
        train_buffer_ratio=0.25,
        train_buffer_min=4,
    )
    dev_ds = StreamingVi2EnMmBertDataset.load_dev_data(data_args, tok)

    out_dir = tmp_path / "calib_out"
    out_dir.mkdir()
    with open(out_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "data": {"dataset_type": "vi2en_mmbert"},
                "generator": {"infer_buffer_ratio": 0.1, "infer_buffer_min": 2},
                "model": {"length_mode": "syllable"},
                "train": {"length_coverage_target": 0.97},
            },
            f,
        )

    model = _build_tiny_xlmr_model(tok, length_mode="syllable", max_target_len=16)
    # Force constant pred_en_len=3: default (0.1, 2) -> ceil(3.3)+2=6 < 7 (0% coverage).
    # Smallest buffer reaching >=97% is (0.0, 4) -> 3+4=7 (100% coverage, waste=0).
    with torch.no_grad():
        model.syllable_length_predictor.en_length_head[-1].weight.zero_()
        model.syllable_length_predictor.en_length_head[-1].bias.fill_(-20.0)
        model.syllable_length_predictor.en_length_head[-1].bias[3] = 20.0
    model.configure_length_training(True)

    collator = DiscreteDiffusionDataCollator(
        bos_id=tok.bos_token_id, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id
    )
    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(out_dir),
        per_device_eval_batch_size=2,
        report_to="none",
        use_cpu=True,
        length_training_stage=True,
        length_coverage_target=0.97,
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=False), tokenizer=tok
    )
    trainer = SyllableLengthTrainer(
        model=model,
        args=train_args,
        eval_dataset=dev_ds,
        generator=gen,
        data_collator=collator,
        tokenizer=tok,
    )

    calib = trainer.calibrate_buffer(dev_ds, coverage_target=0.97, save_checkpoint=True)
    assert calib["target_reached"] is True
    assert calib["default_coverage"] == 0.0
    assert calib["chosen_coverage"] == 1.0
    assert calib["chosen_ratio"] == 0.0
    assert calib["chosen_min"] == 4
    assert calib["chosen_mean_wasted_slots"] == 0.0

    # Verify config.json, length_calibration.json, and args.json were updated.
    with open(out_dir / "config.json", encoding="utf-8") as f:
        saved_cfg = json.load(f)
    assert saved_cfg["infer_buffer_ratio"] == 0.0
    assert saved_cfg["infer_buffer_min"] == 4
    assert saved_cfg["length_coverage_target"] == 0.97

    with open(out_dir / "args.json", encoding="utf-8") as f:
        saved_args = json.load(f)
    assert saved_args["generator"]["infer_buffer_ratio"] == 0.0
    assert saved_args["generator"]["infer_buffer_min"] == 4

    with open(out_dir / "length_calibration.json", encoding="utf-8") as f:
        saved_calib = json.load(f)
    assert saved_calib["chosen_min"] == 4

    # Reload into a fresh model with default args and verify inference uses calibrated buffer automatically.
    fresh_xlmr = _build_tiny_xlmr_model(tok, length_mode="syllable", max_target_len=16)
    load_ckpt(fresh_xlmr, str(out_dir), do_train=False)
    assert fresh_xlmr.args.infer_buffer_ratio == 0.0
    assert fresh_xlmr.args.infer_buffer_min == 4

    vi_en_id = tok.convert_tokens_to_ids("<vi_en>")
    prefix = torch.tensor([[vi_en_id, tok.bos_token_id]], dtype=torch.long)
    prefix_mask = torch.tensor([[True, True]])
    audio_embeds = torch.randn(1, 4, 16)
    audio_mask = torch.ones(1, 4, dtype=torch.int)
    _, dec_out = fresh_xlmr.initialize_decode_samples(
        prefix,
        prefix_mask,
        prefix_mask,
        oracle_length=False,
        precomputed_audio_embeds=audio_embeds,
        precomputed_audio_mask=audio_mask,
    )
    assert dec_out.output_tokens.shape == (1, 2 + 7)

    # Also verify HF DiscreteDiffusionModel.from_pretrained loads calibrated config.json automatically.
    with patch(
        "transformers.AutoConfig.from_pretrained", side_effect=_autoconfig_side_effect
    ):
        hf_model = _build_tiny_hf_dlm_model(
            tok,
            length_mode="syllable",
            max_target_len=16,
            infer_buffer_ratio=0.0,
            infer_buffer_min=4,
        ).eval()
        with torch.no_grad():
            hf_model.syllable_length_predictor.en_length_head[-1].weight.zero_()
            hf_model.syllable_length_predictor.en_length_head[-1].bias.fill_(-20.0)
            hf_model.syllable_length_predictor.en_length_head[-1].bias[3] = 20.0
        hf_dir = tmp_path / "hf_calibrated"
        hf_model.save_pretrained(hf_dir)
        tok.save_pretrained(hf_dir)

        restored_hf = DiscreteDiffusionModel.from_pretrained(hf_dir).eval()
        assert restored_hf.config.infer_buffer_ratio == 0.0
        assert restored_hf.config.infer_buffer_min == 4
        _, hf_dec = restored_hf.initialize_decode_samples(
            prefix,
            prefix_mask,
            prefix_mask,
            oracle_length=False,
            precomputed_audio_embeds=audio_embeds,
            precomputed_audio_mask=audio_mask,
        )
        assert hf_dec.output_tokens.shape == (1, 2 + 7)


def test_frozen_generator_checkpoint_loads_into_length_stage_without_dropped_keys(
    tmp_path,
):
    """Verify skip_legacy_length_head generator checkpoint loads into length stage cleanly."""
    tok = _make_pruned_tokenizer()
    mb_cfg = _make_tiny_modernbert_config(tok)

    # 1. Build and save a pure generator checkpoint (skip_legacy_length_head=True, load_audio_encoder=False).
    gen_hf = AutoModelForMaskedLM.from_config(mb_cfg)
    gen_args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=6,
        diffusion_type="absorbing",
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        load_audio_encoder=False,
        audio_hidden_size=16,
        length_mode="legacy",
    )
    gen_args.dataset_type = "vi2en_mmbert"
    gen_model = DiscreteDiffusionXLMRModel(gen_args, tok, gen_hf)
    ckpt_dir = tmp_path / "base_gen_ckpt"
    ckpt_dir.mkdir()
    torch.save(gen_model.state_dict(), ckpt_dir / "pytorch_model.bin")

    # 2. Build length-stage model with load_audio_encoder=False and SyllableLengthPredictor attached.
    len_hf = AutoModelForMaskedLM.from_config(mb_cfg)
    len_args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=6,
        diffusion_type="absorbing",
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        load_audio_encoder=False,
        audio_hidden_size=16,
        length_mode="syllable",
        max_syllables=16,
        max_target_len=16,
        syllable_length_nhead=4,
        syllable_length_dropout=0.0,
    )
    len_args.dataset_type = "vi2en_mmbert"
    len_model = DiscreteDiffusionXLMRModel(len_args, tok, len_hf)
    assert len_model.audio_encoder is None
    assert len_model.length_trm is None
    assert len_model.length_predictor is None
    assert len_model.syllable_length_predictor is not None

    state_dict = torch.load(
        ckpt_dir / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    len_model.backbone_adapter.fix_tied_weights_in_state_dict(
        state_dict, prefix="model."
    )
    incompatible = len_model.load_state_dict(state_dict, strict=False)
    len_model.backbone_adapter.tie_weights()
    len_model.configure_length_training(True)

    wiring = verify_length_stage_wiring(len_model, incompatible_keys=incompatible)
    assert wiring["audio_encoder_loaded"] is False
    assert wiring["frozen_generator_params"] == sum(
        p.numel() for p in gen_model.parameters()
    )
    assert wiring["trainable_params"] == sum(
        p.numel() for p in len_model.syllable_length_predictor.parameters()
    )

    baseline = snapshot_generator_checksums(len_model)
    # Run one predictor training step and verify generator weights remain byte-identical.
    opt = torch.optim.AdamW(
        [p for p in len_model.parameters() if p.requires_grad], lr=1e-3
    )
    audio_embeds, audio_mask = len_model.encode_audio_for_length(
        precomputed_audio_embeds=torch.randn(2, 4, 16),
        precomputed_audio_mask=torch.ones(2, 4, dtype=torch.int),
    )
    out = len_model.syllable_length_predictor(
        audio_embeds, audio_mask, true_syllable_count=torch.tensor([3, 5])
    )
    loss, _ = len_model.syllable_length_predictor.compute_loss(
        out, torch.tensor([3, 5]), torch.tensor([4, 6])
    )
    loss.backward()
    opt.step()
    opt.zero_grad()

    verify_generator_unchanged(len_model, baseline)
    for name, param in gen_model.named_parameters():
        torch.testing.assert_close(len_model.state_dict()[name], param)


def test_evaluate_length_split_ignores_persistent_eval_dataloader_cache(tmp_path):
    """Verify evaluate_length_split/calibrate_buffer evaluate distinct datasets even with persistent_workers."""
    tok = _make_pruned_tokenizer()
    train_dir = tmp_path / "data" / "train"
    dev_dir = tmp_path / "data" / "dev"
    val_dir = tmp_path / "data" / "validation"
    train_dir.mkdir(parents=True)
    dev_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)
    emb = np.ones((4, 16), dtype=np.float16).tobytes()
    en_ids = tok.encode("hello world good morning", add_special_tokens=False)

    dev_rows = [
        {
            "id": f"dev_{i}.wav",
            "embedding_bytes": emb,
            "shape": [4, 16],
            "audio_length": 4,
            "en_input_ids": en_ids,
            "en_token_count": len(en_ids),
            "vi_text": "xin chào thế giới",
            "vi_syllable_count": 4,
        }
        for i in range(3)
    ]
    val_rows = [
        {
            "id": f"val_{i}.wav",
            "embedding_bytes": emb,
            "shape": [4, 16],
            "audio_length": 4,
            "en_input_ids": en_ids[:2],
            "en_token_count": 2,
            "vi_text": "xin chào",
            "vi_syllable_count": 2,
        }
        for i in range(5)
    ]
    pq.write_table(
        pa.Table.from_pylist(dev_rows[:1]), train_dir / "shard_00000.parquet"
    )
    pq.write_table(pa.Table.from_pylist(dev_rows), dev_dir / "shard_00000.parquet")
    pq.write_table(pa.Table.from_pylist(val_rows), val_dir / "shard_00000.parquet")

    data_args = SimpleNamespace(
        precomputed_data_dir=str(tmp_path),
        max_length=64,
        streaming_buffer_size=0,
        val_streaming_size=10,
        dev_streaming_size=2,
        max_dataset_samples=None,
        use_train_buffer=False,
        train_buffer_ratio=0.25,
        train_buffer_min=4,
    )
    capped_dev = StreamingVi2EnMmBertDataset.load_dev_data(data_args, tok)
    data_args.dev_streaming_size = None
    full_dev = StreamingVi2EnMmBertDataset.load_dev_data(data_args, tok)
    _, full_val, _ = StreamingVi2EnMmBertDataset.load_data(
        data_args, tok, train=False, valid=True, test=False
    )

    model = _build_tiny_xlmr_model(tok, length_mode="syllable", max_target_len=16)
    model.configure_length_training(True)
    collator = DiscreteDiffusionDataCollator(
        bos_id=tok.bos_token_id, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id
    )
    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "out"),
        per_device_eval_batch_size=2,
        dataloader_num_workers=1,
        dataloader_persistent_workers=True,
        report_to="none",
        use_cpu=True,
        length_training_stage=True,
    )
    trainer = SyllableLengthTrainer(
        model=model,
        args=train_args,
        eval_dataset=capped_dev,
        data_collator=collator,
        tokenizer=tok,
    )
    # Prime HF Trainer's persistent _eval_dataloaders cache with capped_dev (2 rows).
    trainer.evaluate()
    assert trainer.evaluate_length_split(full_dev)["num_samples"] == 3
    assert trainer.evaluate_length_split(full_val)["num_samples"] == 5
