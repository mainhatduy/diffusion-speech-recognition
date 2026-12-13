"""Unit tests for the 5 post-smoke vi2en training optimizations."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForMaskedLM, HfArgumentParser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "model-manager"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from data.collator import DiscreteDiffusionDataCollator
from data.dd_data import DiscreteDiffusionDataArguments
from dd_generator import DiscreteDiffusionGenerator, DiscreteDiffusionGeneratorArguments
from model.configuration_dlm import DiscreteDiffusionConfig
from model.dd_model import (
    DiscreteDiffusionModelArguments,
    DiscreteDiffusionXLMRModel,
)
from model.modeling_dlm import DiscreteDiffusionModel
from model.pruned_tokenizer import DEFAULT_TASK_TOKEN
from trainer.dd_trainer import (
    DiscreteDiffusionTrainer,
    DiscreteDiffusionTrainingArguments,
)


def _load_mmbert_helpers():
    """Load offline tokenizer/config helpers from ``test/test_mmbert_backbone.py``."""
    test_path = Path(__file__).resolve().parent / "test_mmbert_backbone.py"
    spec = importlib.util.spec_from_file_location(
        "test_mmbert_backbone", str(test_path)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_precomputed_xlmr_model(
    *,
    skip_legacy_length_head: bool = True,
    train_length: bool = False,
    load_audio_encoder: bool = False,
    audio_hidden_size: int | None = 16,
):
    """Build a tiny offline ``DiscreteDiffusionXLMRModel`` for unit testing."""
    helpers = _load_mmbert_helpers()
    tok = helpers._make_pruned_tokenizer()
    mb_cfg = helpers._make_tiny_modernbert_config(tok)
    hf_model = AutoModelForMaskedLM.from_config(mb_cfg)
    args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=10,
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=skip_legacy_length_head,
        load_audio_encoder=load_audio_encoder,
        audio_hidden_size=audio_hidden_size,
    )
    args.dataset_type = "vi2en_mmbert"
    args.audio_encoder_name = "UsefulSensors/moonshine-streaming-medium"
    args.train_length = train_length
    model = DiscreteDiffusionXLMRModel(args, tok, hf_model)
    return model, tok, mb_cfg


def test_differential_lr_and_weight_decay_groups(tmp_path):
    """Verify audio_projector/modality_embedding get scaled LR and biases/norms get zero weight decay."""
    model, tok, _ = _build_precomputed_xlmr_model(
        skip_legacy_length_head=True, load_audio_encoder=False, audio_hidden_size=16
    )
    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "opt_out"),
        learning_rate=2e-4,
        weight_decay=0.01,
        audio_lr_multiplier=3.0,
        report_to="none",
        use_cpu=True,
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    trainer = DiscreteDiffusionTrainer(model=model, args=train_args, generator=gen)
    optimizer = trainer.create_optimizer()

    assert len(optimizer.param_groups) == 4
    param_to_name = {p: n for n, p in model.named_parameters() if p.requires_grad}

    group_by_key = {}
    for group in optimizer.param_groups:
        names = {param_to_name[p] for p in group["params"]}
        group_by_key[(round(group["lr"], 10), round(group["weight_decay"], 10))] = names

    backbone_decay_names = group_by_key[(2e-4, 0.01)]
    backbone_no_decay_names = group_by_key[(2e-4, 0.0)]
    audio_decay_names = group_by_key[(6e-4, 0.01)]
    audio_no_decay_names = group_by_key[(6e-4, 0.0)]

    assert audio_decay_names == {"audio_projector.weight", "modality_embedding"}
    assert audio_no_decay_names == {"audio_projector.bias"}
    assert any("norm" in n or "bias" in n for n in backbone_no_decay_names)
    assert all("bias" not in n and "norm" not in n for n in backbone_decay_names)
    assert "audio_projector.weight" not in backbone_decay_names
    assert "modality_embedding" not in backbone_decay_names

    # Multiplier=1.0 collapses cleanly into standard 2 groups (decay vs no-decay).
    train_args_1x = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "opt_out_1x"),
        learning_rate=2e-4,
        weight_decay=0.01,
        audio_lr_multiplier=1.0,
        report_to="none",
        use_cpu=True,
    )
    trainer_1x = DiscreteDiffusionTrainer(
        model=model, args=train_args_1x, generator=gen
    )
    opt_1x = trainer_1x.create_optimizer()
    assert len(opt_1x.param_groups) == 2
    assert {round(g["weight_decay"], 10) for g in opt_1x.param_groups} == {0.0, 0.01}


@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
def test_normalize_diffusion_loss_scale_and_gradients(tmp_path, label_smoothing):
    """Verify normalize_diffusion_loss scales loss by 1/num_timesteps and preserves gradients."""
    model, tok, _ = _build_precomputed_xlmr_model(
        skip_legacy_length_head=True, load_audio_encoder=False, audio_hidden_size=16
    )
    model.train()
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    collator = DiscreteDiffusionDataCollator(
        bos_id=tok.bos_token_id,
        eos_id=tok.eos_token_id,
        pad_id=tok.pad_token_id,
        audio_pad_multiple=4,
        text_pad_multiple=4,
    )
    en_ids = tok.encode("hello world good morning", add_special_tokens=False)
    batch = collator(
        [
            {
                "id": 0,
                "source": torch.tensor(
                    [vi_en_id, tok.bos_token_id, *en_ids, tok.eos_token_id]
                ),
                "target": torch.tensor([tok.bos_token_id, *en_ids, tok.eos_token_id]),
                "src_length": 2,
                "active_length": 2 + len(en_ids) + 1,
                "precomputed_audio_embeds": torch.randn(5, 16),
            },
            {
                "id": 1,
                "source": torch.tensor(
                    [vi_en_id, tok.bos_token_id, *en_ids[:2], tok.eos_token_id]
                ),
                "target": torch.tensor(
                    [tok.bos_token_id, *en_ids[:2], tok.eos_token_id]
                ),
                "src_length": 2,
                "active_length": 2 + 2 + 1,
                "precomputed_audio_embeds": torch.randn(3, 16),
            },
        ]
    )

    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    args_unnorm = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "unnorm"),
        normalize_diffusion_loss=False,
        label_smoothing_factor=label_smoothing,
        report_to="none",
        use_cpu=True,
    )
    args_norm = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "norm"),
        normalize_diffusion_loss=True,
        label_smoothing_factor=label_smoothing,
        report_to="none",
        use_cpu=True,
    )
    trainer_unnorm = DiscreteDiffusionTrainer(
        model=model, args=args_unnorm, generator=gen, data_collator=collator
    )
    trainer_norm = DiscreteDiffusionTrainer(
        model=model, args=args_norm, generator=gen, data_collator=collator
    )

    torch.manual_seed(1234)
    loss_unnorm = trainer_unnorm.compute_loss(model, batch)
    torch.manual_seed(1234)
    loss_norm = trainer_norm.compute_loss(model, batch)

    assert torch.isfinite(loss_norm)
    torch.testing.assert_close(
        loss_norm,
        loss_unnorm / float(model.args.num_diffusion_timesteps),
        rtol=1e-5,
        atol=1e-5,
    )

    model.zero_grad()
    loss_norm.backward()
    assert model.audio_projector.weight.grad is not None
    assert torch.isfinite(model.audio_projector.weight.grad).all()
    assert model.modality_embedding.grad is not None
    assert torch.isfinite(model.modality_embedding.grad).all()


def test_skip_legacy_length_head_drops_params_and_roundtrips(tmp_path):
    """Verify skip_legacy_length_head removes length_trm/length_predictor and saves/loads cleanly."""
    full_model, tok, mb_cfg = _build_precomputed_xlmr_model(
        skip_legacy_length_head=False, load_audio_encoder=False, audio_hidden_size=16
    )
    opt_model, _, _ = _build_precomputed_xlmr_model(
        skip_legacy_length_head=True, load_audio_encoder=False, audio_hidden_size=16
    )

    assert full_model.length_trm is not None
    assert full_model.length_predictor is not None
    assert opt_model.length_trm is None
    assert opt_model.length_predictor is None

    legacy_head_params = sum(
        p.numel() for p in full_model.length_trm.parameters()
    ) + sum(p.numel() for p in full_model.length_predictor.parameters())
    full_trainable = sum(p.numel() for p in full_model.parameters() if p.requires_grad)
    opt_trainable = sum(p.numel() for p in opt_model.parameters() if p.requires_grad)
    assert opt_trainable == full_trainable - legacy_head_params

    # Safety: train_length=True keeps legacy length head even if skip_legacy_length_head=True.
    train_len_model, _, _ = _build_precomputed_xlmr_model(
        skip_legacy_length_head=True,
        train_length=True,
        load_audio_encoder=False,
        audio_hidden_size=16,
    )
    assert train_len_model.length_trm is not None
    assert train_len_model.length_predictor is not None

    with pytest.raises(RuntimeError, match="skip_legacy_length_head"):
        opt_model.forward_length(torch.tensor([[tok.bos_token_id, 5]]))

    # Verify DiscreteDiffusionModel save_pretrained / from_pretrained round-trip.
    dlm_cfg = DiscreteDiffusionConfig(
        backbone_config=mb_cfg.to_dict(),
        num_diffusion_timesteps=4,
        dataset_type="vi2en_mmbert",
        audio_fusion_strategy="prefix",
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        load_audio_encoder=False,
        audio_hidden_size=16,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    dlm_model = DiscreteDiffusionModel(dlm_cfg).eval()
    assert dlm_model.length_trm is None
    assert dlm_model.length_predictor is None
    assert not any(
        k.startswith(("length_trm.", "length_predictor."))
        for k in dlm_model.state_dict()
    )

    ckpt_dir = tmp_path / "dlm_ckpt"
    dlm_model.save_pretrained(ckpt_dir)
    restored = DiscreteDiffusionModel.from_pretrained(ckpt_dir).eval()
    assert restored.length_trm is None
    assert restored.length_predictor is None
    for k, v in dlm_model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[k], v)


def test_load_audio_encoder_false_skips_moonshine_and_guards_raw_audio(tmp_path):
    """Verify load_audio_encoder=False never loads Moonshine/Wav2Vec2 and guards raw audio."""
    with (
        patch(
            "transformers.MoonshineStreamingModel.from_pretrained",
            side_effect=AssertionError("Moonshine should not be loaded"),
        ),
        patch(
            "transformers.MoonshineStreamingModel",
            side_effect=AssertionError("Moonshine should not be instantiated"),
        ),
        patch(
            "transformers.Wav2Vec2Model.from_pretrained",
            side_effect=AssertionError("Wav2Vec2 should not be loaded"),
        ),
    ):
        model, tok, mb_cfg = _build_precomputed_xlmr_model(
            skip_legacy_length_head=True,
            load_audio_encoder=False,
            audio_hidden_size=24,
        )

    assert model.has_audio_encoder is True
    assert model.audio_encoder is None
    assert model.audio_projector.in_features == 24

    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    prev_tokens = torch.tensor([[vi_en_id, tok.bos_token_id, 5, tok.eos_token_id]])
    partial_mask = torch.tensor([[True, True, False, False]])

    logits = model(
        prev_output_tokens=prev_tokens,
        partial_mask=partial_mask,
        precomputed_audio_embeds=torch.randn(1, 4, 24),
    )
    assert logits.shape == (1, 4, len(tok))

    with pytest.raises(RuntimeError, match="load_audio_encoder=False"):
        model(
            prev_output_tokens=prev_tokens,
            partial_mask=partial_mask,
            audio_features=torch.randn(1, 320),
        )

    # Missing audio_hidden_size when load_audio_encoder=False raises clear ValueError.
    with pytest.raises(ValueError, match="audio_hidden_size"):
        _build_precomputed_xlmr_model(
            skip_legacy_length_head=True,
            load_audio_encoder=False,
            audio_hidden_size=None,
        )

    # Verify eval_vi2en.load_model_and_tokenizer restores load_audio_encoder=True for raw-audio eval.
    helpers = _load_mmbert_helpers()
    ckpt_dir = tmp_path / "eval_ckpt"
    ckpt_dir.mkdir()
    tok.save_pretrained(ckpt_dir)
    dlm_cfg = DiscreteDiffusionConfig(
        backbone_config=mb_cfg.to_dict(),
        dataset_type="vi2en_mmbert",
        audio_encoder_name="UsefulSensors/moonshine-streaming-tiny",
        pretrained_audio_encoder=False,
        audio_fusion_strategy="prefix",
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        load_audio_encoder=False,
        audio_hidden_size=16,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    dlm_model = DiscreteDiffusionModel(dlm_cfg)
    (ckpt_dir / "config.json").write_text(
        json.dumps(dlm_cfg.to_dict(), indent=2), encoding="utf-8"
    )
    save_file(
        {k: v.clone() for k, v in dlm_model.state_dict().items()},
        str(ckpt_dir / "model.safetensors"),
    )

    from eval_vi2en import load_model_and_tokenizer

    with patch(
        "transformers.MoonshineStreamingModel.from_pretrained",
        side_effect=lambda *a, **kw: helpers._TinyMoonshineModel(),
    ):
        eval_model, _, eval_cfg, _ = load_model_and_tokenizer(
            str(ckpt_dir), device="cpu"
        )
    assert eval_cfg.load_audio_encoder is True
    assert eval_model.audio_encoder is not None


def test_collator_pad_to_multiple_preserves_masks():
    """Verify audio_pad_multiple and text_pad_multiple pad shapes without unmasking extra slots."""
    helpers = _load_mmbert_helpers()
    tok = helpers._make_pruned_tokenizer()
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)

    collator = DiscreteDiffusionDataCollator(
        bos_id=tok.bos_token_id,
        eos_id=tok.eos_token_id,
        pad_id=tok.pad_token_id,
        audio_pad_multiple=32,
        text_pad_multiple=16,
    )
    samples = [
        {
            "id": 1,
            # active_length = 7 (includes 2 trailing buffer pad slots)
            "source": torch.tensor(
                [
                    vi_en_id,
                    tok.bos_token_id,
                    5,
                    6,
                    tok.eos_token_id,
                    tok.pad_token_id,
                    tok.pad_token_id,
                ]
            ),
            "target": torch.tensor([tok.bos_token_id, 5, 6, tok.eos_token_id]),
            "src_length": 2,
            "active_length": 7,
            "precomputed_audio_embeds": torch.ones(19, 16),
        },
        {
            "id": 2,
            # active_length = 5
            "source": torch.tensor(
                [vi_en_id, tok.bos_token_id, 7, 8, tok.eos_token_id]
            ),
            "target": torch.tensor([tok.bos_token_id, 7, 8, tok.eos_token_id]),
            "src_length": 2,
            "active_length": 5,
            "precomputed_audio_embeds": torch.ones(11, 16),
        },
    ]

    batch = collator(samples)
    net_input = batch["net_input"]

    # Text padded to next multiple of 16 (7 -> 16), audio to next multiple of 32 (19 -> 32).
    assert net_input["src_tokens"].shape == (2, 16)
    assert net_input["precomputed_audio_embeds"].shape == (2, 32, 16)
    assert net_input["precomputed_audio_mask"].shape == (2, 32)

    # Positions beyond active_length are never in attention_mask or maskable_mask.
    assert net_input["attention_mask"][0].sum().item() == 7
    assert net_input["attention_mask"][0, 7:].eq(0).all()
    assert net_input["maskable_mask"][0, 2:7].all()
    assert (~net_input["maskable_mask"][0, 7:]).all()

    assert net_input["attention_mask"][1].sum().item() == 5
    assert net_input["attention_mask"][1, 5:].eq(0).all()
    assert net_input["maskable_mask"][1, 2:5].all()
    assert (~net_input["maskable_mask"][1, 5:]).all()

    # Extra audio padding slots are masked out.
    assert net_input["precomputed_audio_mask"][0, :19].eq(1).all()
    assert net_input["precomputed_audio_mask"][0, 19:].eq(0).all()
    assert net_input["precomputed_audio_mask"][1, :11].eq(1).all()
    assert net_input["precomputed_audio_mask"][1, 11:].eq(0).all()

    with pytest.raises(ValueError, match="audio_pad_multiple"):
        DiscreteDiffusionDataCollator(
            bos_id=0, eos_id=1, pad_id=2, audio_pad_multiple=0
        )
    with pytest.raises(ValueError, match="text_pad_multiple"):
        DiscreteDiffusionDataCollator(bos_id=0, eos_id=1, pad_id=2, text_pad_multiple=0)


@pytest.mark.parametrize(
    "config_name,expected_max_steps,expected_eval_bs,expected_lr,expected_audio_mult,expected_report_to",
    [
        ("configs/vi2en_mmbert_prefix.json", 10000, 64, 2e-4, 3.0, ["wandb"]),
        ("configs/vi2en_mmbert_pilot_10k.json", 10000, 128, 1.5e-4, 2.0, []),
    ],
)
def test_optimized_vi2en_configs_parse(
    config_name,
    expected_max_steps,
    expected_eval_bs,
    expected_lr,
    expected_audio_mult,
    expected_report_to,
):
    """Verify prefix and 10k pilot configs parse all optimization flags cleanly."""
    with open(PROJECT_ROOT / config_name, encoding="utf-8") as f:
        raw = json.load(f)
    raw["bf16"] = False
    raw["bf16_full_eval"] = False
    raw["use_cpu"] = True

    parser = HfArgumentParser(
        (
            DiscreteDiffusionDataArguments,
            DiscreteDiffusionModelArguments,
            DiscreteDiffusionTrainingArguments,
            DiscreteDiffusionGeneratorArguments,
        )
    )
    data_args, model_args, train_args, gen_args = parser.parse_dict(raw)
    assert data_args.audio_pad_multiple == 32
    assert data_args.text_pad_multiple == 16
    assert model_args.skip_legacy_length_head is True
    assert model_args.load_audio_encoder is False
    assert model_args.audio_hidden_size == 768
    assert train_args.normalize_diffusion_loss is True
    assert train_args.audio_lr_multiplier == pytest.approx(expected_audio_mult)
    assert train_args.learning_rate == pytest.approx(expected_lr)
    assert train_args.max_grad_norm == pytest.approx(1.0)
    assert train_args.per_device_eval_batch_size == expected_eval_bs
    assert train_args.max_steps == expected_max_steps
    assert train_args.report_to == expected_report_to
    assert gen_args.oracle_length is True


def test_streaming_dataset_skips_empty_and_nonfinite_audio():
    """Verify _process_row filters empty, zero-length, NaN, and Inf audio embeddings."""
    import random
    from types import SimpleNamespace

    import numpy as np

    from data.vi2en_mmbert import StreamingVi2EnMmBertDataset

    helpers = _load_mmbert_helpers()
    tok = helpers._make_pruned_tokenizer()
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    en_ids = tok.encode("hello world", add_special_tokens=False)

    ds = StreamingVi2EnMmBertDataset(
        args=SimpleNamespace(max_length=64),
        hf_dataset=[],
        tokenizer=tok,
        vi_en_token_id=vi_en_id,
        is_train=False,
        use_train_buffer=False,
    )
    rng = random.Random(0)

    valid_row = {
        "embedding_bytes": np.ones((4, 16), dtype=np.float16).tobytes(),
        "shape": [4, 16],
        "en_input_ids": en_ids,
    }
    assert ds._process_row(valid_row, 1, rng) is not None

    empty_row = {
        "embedding_bytes": b"",
        "shape": [0, 16],
        "en_input_ids": en_ids,
    }
    assert ds._process_row(empty_row, 2, rng) is None

    nan_arr = np.ones((4, 16), dtype=np.float16)
    nan_arr[1, 3] = np.nan
    assert (
        ds._process_row(
            {
                "embedding_bytes": nan_arr.tobytes(),
                "shape": [4, 16],
                "en_input_ids": en_ids,
            },
            3,
            rng,
        )
        is None
    )

    inf_arr = np.ones((4, 16), dtype=np.float16)
    inf_arr[0, 0] = np.inf
    assert (
        ds._process_row(
            {
                "embedding_bytes": inf_arr.tobytes(),
                "shape": [4, 16],
                "en_input_ids": en_ids,
            },
            4,
            rng,
        )
        is None
    )


def test_nonfinite_gradient_guard_and_empty_loss_mask(tmp_path):
    """Verify non-finite grads skip optimizer.step (up to 5 consecutive) and empty loss_mask is safe."""
    model, tok, _ = _build_precomputed_xlmr_model(
        skip_legacy_length_head=True, load_audio_encoder=False, audio_hidden_size=16
    )
    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "nan_guard"),
        learning_rate=2e-4,
        audio_lr_multiplier=2.0,
        report_to="none",
        use_cpu=True,
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    trainer = DiscreteDiffusionTrainer(model=model, args=train_args, generator=gen)
    optimizer = trainer.create_optimizer()

    orig_weight = model.audio_projector.weight.detach().clone()

    for expected_skip in range(1, 6):
        model.audio_projector.weight.grad = torch.full_like(
            model.audio_projector.weight, float("nan")
        )
        optimizer.step()
        assert trainer._consecutive_nonfinite_steps == expected_skip
        torch.testing.assert_close(model.audio_projector.weight, orig_weight)
        assert model.audio_projector.weight.grad is None

    # A clean finite step resets the consecutive skip counter and updates weights.
    model.audio_projector.weight.grad = torch.ones_like(model.audio_projector.weight)
    optimizer.step()
    assert trainer._consecutive_nonfinite_steps == 0
    assert not torch.equal(model.audio_projector.weight, orig_weight)

    # Exceeding 5 consecutive non-finite steps aborts with RuntimeError.
    for _ in range(5):
        model.audio_projector.weight.grad = torch.full_like(
            model.audio_projector.weight, float("inf")
        )
        optimizer.step()
    model.audio_projector.weight.grad = torch.full_like(
        model.audio_projector.weight, float("nan")
    )
    with pytest.raises(
        RuntimeError, match="consecutive steps had non-finite gradients"
    ):
        optimizer.step()

    # Empty maskable_mask / loss_mask returns finite 0.0 loss connected to model graph.
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    empty_mask_batch = {
        "net_input": {
            "src_tokens": torch.tensor(
                [[vi_en_id, tok.bos_token_id, 5, tok.eos_token_id]]
            ),
            "partial_masks": torch.tensor([[True, True, False, False]]),
            "maskable_mask": torch.zeros(1, 4, dtype=torch.bool),
            "attention_mask": torch.ones(1, 4, dtype=torch.int),
            "precomputed_audio_embeds": torch.randn(1, 4, 16),
            "precomputed_audio_mask": torch.ones(1, 4, dtype=torch.long),
        },
        "target": torch.tensor([[tok.bos_token_id, 5, tok.eos_token_id]]),
    }
    model.train()
    zero_loss = trainer.compute_loss(model, empty_mask_batch)
    assert torch.isfinite(zero_loss)
    assert zero_loss.item() == 0.0
    zero_loss.backward()


def test_resume_rescales_differential_lr_and_scheduler(tmp_path):
    """Verify _load_optimizer_and_scheduler rescales LR groups when config LR changes on resume."""
    model, tok, _ = _build_precomputed_xlmr_model(
        skip_legacy_length_head=True, load_audio_encoder=False, audio_hidden_size=16
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    args_old = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "old"),
        learning_rate=2e-4,
        audio_lr_multiplier=3.0,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        max_steps=100,
        report_to="none",
        use_cpu=True,
    )
    t_old = DiscreteDiffusionTrainer(model=model, args=args_old, generator=gen)
    t_old.create_optimizer_and_scheduler(num_training_steps=100)
    for _ in range(20):
        t_old.lr_scheduler.step()
    ckpt_dir = tmp_path / "checkpoint-20"
    ckpt_dir.mkdir()
    torch.save(t_old.optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    torch.save(t_old.lr_scheduler.state_dict(), ckpt_dir / "scheduler.pt")
    old_backbone_lr = t_old.optimizer.param_groups[0]["lr"]
    old_audio_lr = t_old.optimizer.param_groups[2]["lr"]

    args_new = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "new"),
        learning_rate=1.5e-4,
        audio_lr_multiplier=2.0,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        max_steps=100,
        report_to="none",
        use_cpu=True,
    )
    t_new = DiscreteDiffusionTrainer(model=model, args=args_new, generator=gen)
    t_new.create_optimizer_and_scheduler(num_training_steps=100)
    t_new._load_optimizer_and_scheduler(str(ckpt_dir))

    assert t_new.optimizer.param_groups[0]["lr"] == pytest.approx(
        old_backbone_lr * (1.5e-4 / 2e-4)
    )
    assert t_new.optimizer.param_groups[2]["lr"] == pytest.approx(
        old_audio_lr * (3e-4 / 6e-4)
    )
    assert t_new.lr_scheduler.base_lrs == pytest.approx([1.5e-4, 1.5e-4, 3e-4, 3e-4])
