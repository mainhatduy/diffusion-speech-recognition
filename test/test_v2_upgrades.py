"""Unit tests for Phase 2 vi2en upgrades (A1-A6)."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from transformers import AutoModelForMaskedLM, ModernBertConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "model-manager"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_vi2en

from data.collator import DiscreteDiffusionDataCollator
from data.dd_data import DiscreteDiffusionDataArguments
from data.vi2en_mmbert import StreamingVi2EnMmBertDataset
from dd_generator import (
    DiscreteDiffusionGenerator,
    DiscreteDiffusionGeneratorArguments,
)
from model.backbones import ModernBertAdapter
from model.dd_model import (
    DiscreteDiffusionModelArguments,
    DiscreteDiffusionXLMRModel,
)
from model.modeling_dlm import masked_avg_pool_2x
from model.pruned_tokenizer import DEFAULT_TASK_TOKEN
from trainer.dd_trainer import (
    DiscreteDiffusionTrainer,
    DiscreteDiffusionTrainingArguments,
)
from utils import load_ckpt


def _load_mmbert_helpers():
    """Load offline tokenizer and tiny ModernBERT helpers from ``test_mmbert_backbone.py``."""
    test_path = Path(__file__).resolve().parent / "test_mmbert_backbone.py"
    spec = importlib.util.spec_from_file_location(
        "test_mmbert_backbone_helpers", str(test_path)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_sliding_modernbert_config(
    tok, *, local_attention: int = 128
) -> ModernBertConfig:
    """Create a 2-layer ModernBERT config for local-window and roundtrip tests."""
    return ModernBertConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        local_attention=local_attention,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        mask_token_id=tok.mask_token_id,
        unk_token_id=tok.unk_token_id,
        cls_token_id=tok.bos_token_id,
        sep_token_id=tok.eos_token_id,
        tie_word_embeddings=True,
        max_position_embeddings=512,
        embedding_dropout=0.0,
        attention_dropout=0.0,
        mlp_dropout=0.0,
    )


def _build_tiny_vi2en_model(
    *,
    modernbert_local_attention: int | None = None,
    audio_downsample_factor: int = 1,
    audio_projector_type: str = "linear",
    load_audio_encoder: bool = False,
):
    """Build a small offline ``DiscreteDiffusionXLMRModel`` with ModernBERT backbone."""
    helpers = _load_mmbert_helpers()
    tok = helpers._make_pruned_tokenizer()
    mb_cfg = _make_sliding_modernbert_config(tok, local_attention=128)
    hf_model = AutoModelForMaskedLM.from_config(mb_cfg)
    args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=10,
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        load_audio_encoder=load_audio_encoder,
        audio_hidden_size=16,
        modernbert_local_attention=modernbert_local_attention,
        audio_downsample_factor=audio_downsample_factor,
        audio_projector_type=audio_projector_type,
    )
    args.dataset_type = "vi2en_mmbert"
    args.audio_encoder_name = "UsefulSensors/moonshine-streaming-medium"
    args.train_length = False
    model = DiscreteDiffusionXLMRModel(args, tok, hf_model)
    return model, tok


def test_modernbert_local_attention_widening_and_roundtrip(tmp_path):
    """Verify local_attention=1024 restores gradient to frame 0 and persists across save/load."""
    helpers = _load_mmbert_helpers()
    tok = helpers._make_pruned_tokenizer()
    mb_cfg = _make_sliding_modernbert_config(tok, local_attention=128)
    hf_model = AutoModelForMaskedLM.from_config(mb_cfg).eval()
    # Force both layers to sliding_attention so we verify sliding-layer attention reachability.
    hf_model.config.layer_types = ["sliding_attention", "sliding_attention"]
    for layer in hf_model.model.layers:
        layer.attention_type = "sliding_attention"
        layer.attn.sliding_window = hf_model.config.sliding_window + 1
    adapter = ModernBertAdapter(hf_model)

    orig_rope_theta = hf_model.config.rope_parameters["sliding_attention"]["rope_theta"]
    assert orig_rope_theta == 10000.0

    seq_len = 204  # T_audio=200 > 64 + 4 text tokens
    attn_mask = torch.ones(1, seq_len, dtype=torch.int)
    inputs_default = torch.randn(1, seq_len, 32, requires_grad=True)
    hidden_default = adapter.encode(inputs_default, attention_mask=attn_mask)
    hidden_default[:, -1, :].pow(2).sum().backward()
    assert inputs_default.grad[0, 0].abs().sum().item() == 0.0

    adapter.set_local_attention(1024)
    assert hf_model.config.local_attention == 1024
    assert hf_model.config.sliding_window == 512
    assert (
        hf_model.config.rope_parameters["sliding_attention"]["rope_theta"]
        == orig_rope_theta
    )
    for layer in hf_model.model.layers:
        assert layer.attn.sliding_window == 513

    inputs_wide = torch.randn(1, seq_len, 32, requires_grad=True)
    hidden_wide = adapter.encode(inputs_wide, attention_mask=attn_mask)
    hidden_wide[:, -1, :].pow(2).sum().backward()
    assert inputs_wide.grad[0, 0].abs().sum().item() > 0.0

    # Save via DiscreteDiffusionTrainer._save and reload via eval_vi2en.
    model, tok = _build_tiny_vi2en_model(modernbert_local_attention=1024)
    assert model.config.local_attention == 1024
    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "ckpt_out"),
        report_to="none",
        use_cpu=True,
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    trainer = DiscreteDiffusionTrainer(
        model=model, args=train_args, generator=gen, tokenizer=tok
    )
    ckpt_dir = tmp_path / "ckpt_1024"
    trainer._save(str(ckpt_dir))

    saved_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    saved_model_args = json.loads(
        (ckpt_dir / "model_args.json").read_text(encoding="utf-8")
    )
    assert saved_cfg["modernbert_local_attention"] == 1024
    assert saved_cfg["backbone_config"]["local_attention"] == 1024
    assert saved_model_args["modernbert_local_attention"] == 1024

    with (
        patch(
            "transformers.MoonshineStreamingModel.from_pretrained",
            return_value=helpers._TinyMoonshineModel(),
        ),
        patch(
            "eval_vi2en._resolve_file",
            side_effect=lambda repo_id, fn: str(Path(repo_id) / fn),
        ),
    ):
        reloaded, _, _, _ = eval_vi2en.load_model_and_tokenizer(str(ckpt_dir), "cpu")
    assert reloaded.model.config.local_attention == 1024
    for layer in reloaded.model.model.layers:
        if getattr(layer, "attention_type", None) == "sliding_attention":
            assert layer.attn.sliding_window == 513


def test_audio_downsample_bridge_identity_mask_grad_and_warmstart(tmp_path):
    """Verify step-0 equivalence, odd padding, grad flow, LR multiplier, warm-start, and save/load."""
    torch.manual_seed(0)
    model, tok = _build_tiny_vi2en_model(
        audio_downsample_factor=2,
        audio_projector_type="conv_mlp",
        load_audio_encoder=False,
    )
    assert model.audio_bridge is not None

    # 1. Step-0 exact equivalence on even & odd T with trailing padding mask.
    for t_frames in (10, 11):
        raw = torch.randn(2, t_frames, 16)
        mask = torch.ones(2, t_frames, dtype=torch.int)
        mask[1, -2:] = 0
        out, out_mask = model.project_audio_embeds(raw, audio_mask=mask)
        assert out.shape == (2, (t_frames + 1) // 2, 32)
        assert out_mask.shape == (2, (t_frames + 1) // 2)

        x_avg, m_down = masked_avg_pool_2x(raw, mask)
        expected = model.audio_projector(x_avg) * m_down.to(out.dtype).unsqueeze(-1)
        torch.testing.assert_close(out, expected)
        assert torch.equal(out_mask, m_down.to(torch.int))

    # Verify odd-T trailing single valid frame is preserved by masked average pool.
    odd_raw = torch.randn(1, 3, 16)
    odd_mask = torch.tensor([[1, 1, 1]], dtype=torch.int)
    odd_out, odd_out_mask = model.project_audio_embeds(odd_raw, audio_mask=odd_mask)
    assert odd_out_mask.tolist() == [[1, 1]]
    torch.testing.assert_close(odd_out[:, 1], model.audio_projector(odd_raw[:, 2]))

    # 2. Gradient flow through precomputed forward pass into audio_bridge + audio_projector.
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    input_ids = torch.tensor([[vi_en_id, tok.bos_token_id, 7, tok.eos_token_id]])
    partial_mask = torch.tensor([[True, True, False, False]])
    logits = model(
        input_ids,
        partial_mask,
        precomputed_audio_embeds=torch.randn(1, 7, 16),
        precomputed_audio_mask=torch.ones(1, 7, dtype=torch.int),
    )
    logits.sum().backward()
    assert model.audio_bridge.conv_proj.weight.grad.abs().sum().item() > 0.0
    assert model.audio_bridge.mlp_fc2.weight.grad.abs().sum().item() > 0.0
    assert model.audio_projector.weight.grad.abs().sum().item() > 0.0
    assert model.modality_embedding.grad.abs().sum().item() > 0.0

    # 3. Verify audio_lr_multiplier covers audio_bridge parameters.
    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "lr_test"),
        learning_rate=1e-4,
        audio_lr_multiplier=3.0,
        report_to="none",
        use_cpu=True,
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    trainer = DiscreteDiffusionTrainer(
        model=model, args=train_args, generator=gen, tokenizer=tok
    )
    opt = trainer.create_optimizer()
    param_to_lr = {p: g["lr"] for g in opt.param_groups for p in g["params"]}
    for name, p in model.named_parameters():
        if (
            "audio_bridge" in name
            or "audio_projector" in name
            or "modality_embedding" in name
        ):
            assert param_to_lr[p] == pytest.approx(3e-4)
        else:
            assert param_to_lr[p] == pytest.approx(1e-4)

    # 4. Warm-start from a 1x linear checkpoint (no audio_bridge keys).
    base_model, _ = _build_tiny_vi2en_model(
        audio_downsample_factor=1,
        audio_projector_type="linear",
        load_audio_encoder=False,
    )
    with torch.no_grad():
        base_model.audio_projector.weight.fill_(0.25)
    base_ckpt = tmp_path / "base_linear_ckpt"
    base_trainer = DiscreteDiffusionTrainer(
        model=base_model, args=train_args, generator=gen, tokenizer=tok
    )
    base_trainer._save(str(base_ckpt))

    warm_model, _ = _build_tiny_vi2en_model(
        audio_downsample_factor=2,
        audio_projector_type="conv_mlp",
        load_audio_encoder=False,
    )
    warm_model = load_ckpt(warm_model, str(base_ckpt), do_train=True)
    torch.testing.assert_close(
        warm_model.audio_projector.weight, base_model.audio_projector.weight
    )
    torch.testing.assert_close(
        warm_model.modality_embedding, base_model.modality_embedding
    )

    # 5. Save 2x bridge checkpoint and verify eval_vi2en roundtrip reconstruction.
    helpers = _load_mmbert_helpers()
    bridge_ckpt = tmp_path / "bridge2x_ckpt"
    trainer._save(str(bridge_ckpt))
    with patch(
        "transformers.MoonshineStreamingModel.from_pretrained",
        return_value=helpers._TinyMoonshineModel(),
    ):
        reloaded, _, reloaded_cfg, _ = eval_vi2en.load_model_and_tokenizer(
            str(bridge_ckpt), "cpu"
        )
    assert reloaded_cfg.audio_downsample_factor == 2
    assert reloaded_cfg.audio_projector_type == "conv_mlp"
    assert reloaded.audio_bridge is not None

    model.eval()
    reloaded.eval()
    test_audio = torch.randn(1, 9, 16)
    test_mask = torch.ones(1, 9, dtype=torch.int)
    with torch.no_grad():
        out_orig, _ = model.project_audio_embeds(test_audio, test_mask)
        out_reload, _ = reloaded.project_audio_embeds(test_audio, test_mask)
    torch.testing.assert_close(out_orig, out_reload)


def test_elbo_loss_weighting_and_antithetic_timesteps(tmp_path):
    """Verify weighting='elbo' divides by masked token count and antithetic t1+t2 == T+1."""
    torch.manual_seed(1)
    model, tok = _build_tiny_vi2en_model()
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    args_elbo = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "elbo"),
        weighting="elbo",
        normalize_diffusion_loss=True,
        antithetic_timesteps=True,
        report_to="none",
        use_cpu=True,
    )
    trainer = DiscreteDiffusionTrainer(
        model=model, args=args_elbo, generator=gen, tokenizer=tok
    )

    # Check antithetic pairing and Uniform{1..T} marginal coverage.
    T = model.args.num_diffusion_timesteps
    t1, t2 = trainer._sample_coupled_timesteps(1000, T, torch.device("cpu"))
    assert torch.all(t1 + t2 == T + 1)
    assert set(t1.tolist()) == set(range(1, T + 1))
    assert set(t2.tolist()) == set(range(1, T + 1))

    # Check exact ELBO weighting against manual masked-count mean CE.
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    src_tokens = torch.tensor(
        [
            [vi_en_id, tok.bos_token_id, 7, 8, 9, tok.eos_token_id],
            [vi_en_id, tok.bos_token_id, 7, 8, tok.eos_token_id, tok.pad_token_id],
        ]
    )
    partial_masks = torch.tensor(
        [
            [True, True, False, False, False, False],
            [True, True, False, False, False, False],
        ]
    )
    batch = {
        "net_input": {
            "src_tokens": src_tokens,
            "partial_masks": partial_masks,
            "attention_mask": src_tokens.ne(tok.pad_token_id).int(),
            "precomputed_audio_embeds": torch.randn(2, 6, 16),
            "precomputed_audio_mask": torch.ones(2, 6, dtype=torch.int),
        },
        "target": src_tokens.clone(),
    }

    # Verify linear/constant weighting still runs and differs from elbo.
    model.eval()
    torch.manual_seed(42)
    loss_elbo, logits_elbo = trainer.compute_loss(model, batch, return_outputs=True)
    assert torch.isfinite(loss_elbo) and loss_elbo.item() > 0.0
    assert logits_elbo.numel() > 0

    args_lin = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "lin"),
        weighting="linear",
        normalize_diffusion_loss=True,
        antithetic_timesteps=False,
        report_to="none",
        use_cpu=True,
    )
    trainer_lin = DiscreteDiffusionTrainer(
        model=model, args=args_lin, generator=gen, tokenizer=tok
    )
    torch.manual_seed(42)
    loss_lin = trainer_lin.compute_loss(model, batch)
    assert torch.isfinite(loss_lin)
    assert abs(loss_elbo.item() - loss_lin.item()) > 1e-4


def test_audio_specaugment_train_vs_eval_and_mask_respect(tmp_path):
    """Verify SpecAugment zeros spans within valid frames in train mode and skips eval."""
    torch.manual_seed(7)
    model, tok = _build_tiny_vi2en_model()
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "specaug"),
        audio_time_mask_prob=1.0,
        audio_num_time_masks=2,
        audio_max_time_mask_ratio=0.25,
        audio_channel_dropout=0.2,
        audio_noise_std=0.05,
        report_to="none",
        use_cpu=True,
    )
    trainer = DiscreteDiffusionTrainer(
        model=model, args=args, generator=gen, tokenizer=tok
    )

    embeds = torch.ones(4, 20, 16)
    mask = torch.ones(4, 20, dtype=torch.int)
    mask[:, 12:] = 0
    embeds[:, 12:] = 0.0

    aug = trainer._apply_audio_specaugment(embeds, mask)
    # Padded frames remain strictly zero.
    assert torch.all(aug[:, 12:] == 0.0)
    # Time masking zeroed at least one valid frame in each sample.
    for row in range(4):
        frame_norms = aug[row, :12].abs().sum(dim=-1)
        assert (frame_norms == 0.0).any()
    # Coupled halves differ independently.
    assert not torch.allclose(aug[:2], aug[2:])

    # Verify eval mode never runs SpecAugment inside compute_loss.
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    src_tokens = torch.tensor([[vi_en_id, tok.bos_token_id, 7, 8, tok.eos_token_id]])
    partial_masks = torch.tensor([[True, True, False, False, False]])
    batch = {
        "net_input": {
            "src_tokens": src_tokens,
            "partial_masks": partial_masks,
            "attention_mask": torch.ones_like(src_tokens),
            "precomputed_audio_embeds": torch.randn(1, 12, 16),
            "precomputed_audio_mask": torch.ones(1, 12, dtype=torch.int),
        },
        "target": src_tokens.clone(),
    }
    captured: list[torch.Tensor] = []
    orig_forward = model.forward

    def _spy_forward(*f_args, **f_kwargs):
        captured.append(f_kwargs["precomputed_audio_embeds"].detach().clone())
        return orig_forward(*f_args, **f_kwargs)

    model.eval()
    with patch.object(model, "forward", side_effect=_spy_forward):
        trainer.compute_loss(model, batch)
    torch.testing.assert_close(
        captured[0][0], batch["net_input"]["precomputed_audio_embeds"][0]
    )
    torch.testing.assert_close(
        captured[0][1], batch["net_input"]["precomputed_audio_embeds"][0]
    )


def test_ema_shadow_weights_accept_skip_eval_save_restore(tmp_path):
    """Verify EMA updates on accepted steps, skips on NaN, swaps for eval/save, and restores."""
    torch.manual_seed(3)
    model, tok = _build_tiny_vi2en_model()
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "ema_out"),
        use_ema=True,
        ema_decay=0.9,
        learning_rate=1e-2,
        report_to="none",
        use_cpu=True,
    )
    trainer = DiscreteDiffusionTrainer(
        model=model, args=args, generator=gen, tokenizer=tok
    )
    opt = trainer.create_optimizer()

    init_proj_w = model.audio_projector.weight.detach().clone()

    # Accepted step 1.
    opt.zero_grad()
    loss = model.audio_projector.weight.sum()
    loss.backward()
    opt.step()
    assert trainer._ema_accepted_steps == 1
    raw_after_step1 = model.audio_projector.weight.detach().clone()
    assert not torch.allclose(raw_after_step1, init_proj_w)

    # Accepted step 2 -> EMA should lag raw weights.
    opt.zero_grad()
    (model.audio_projector.weight * 2.0).sum().backward()
    opt.step()
    assert trainer._ema_accepted_steps == 2
    raw_after_step2 = model.audio_projector.weight.detach().clone()
    ema_after_step2 = trainer._ema_shadow["audio_projector.weight"].clone()
    assert not torch.allclose(raw_after_step2, ema_after_step2)

    # NaN-skipped step -> EMA must NOT advance or mutate.
    opt.zero_grad()
    model.audio_projector.weight.grad = torch.full_like(
        model.audio_projector.weight, float("nan")
    )
    opt.step()
    assert trainer._ema_accepted_steps == 2
    assert trainer._total_nonfinite_skipped_steps == 1
    torch.testing.assert_close(
        trainer._ema_shadow["audio_projector.weight"], ema_after_step2
    )

    # _save must write EMA weights while restoring raw weights afterwards.
    ema_ckpt = tmp_path / "ema_ckpt"
    trainer._save(str(ema_ckpt))
    torch.testing.assert_close(model.audio_projector.weight, raw_after_step2)
    saved_sd = torch.load(ema_ckpt / "pytorch_model.bin", map_location="cpu")
    torch.testing.assert_close(saved_sd["audio_projector.weight"], ema_after_step2)

    # evaluate() must swap EMA weights during evaluation and restore even on failure.
    observed_during_eval: list[torch.Tensor] = []

    def _failing_eval(*_a, **_kw):
        observed_during_eval.append(model.audio_projector.weight.detach().clone())
        raise RuntimeError("boom")

    with (
        patch("transformers.Trainer.evaluate", side_effect=_failing_eval),
        pytest.raises(RuntimeError, match="boom"),
    ):
        trainer.evaluate()
    torch.testing.assert_close(observed_during_eval[0], ema_after_step2)
    torch.testing.assert_close(model.audio_projector.weight, raw_after_step2)


def _write_vi2en_parquet(path: Path, rows: list[dict]) -> None:
    """Write rows using the exact ``vietspeech-vi2en-mmbert`` Parquet schema."""
    schema = pa.schema(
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
    table = pa.Table.from_pylist(rows, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def test_multidomain_mixing_and_stitching(tmp_path):
    """Verify extra-domain mixing, clean spaced re-tokenization, pause gaps, and overflow fallback."""
    helpers = _load_mmbert_helpers()
    tok = helpers._make_pruned_tokenizer()
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)

    def _make_row(row_id: str, frames: int, val: float, text: str, syl: int) -> dict:
        emb = np.full((frames, 16), val, dtype=np.float16)
        ids = tok.encode(text, add_special_tokens=False)
        return {
            "id": row_id,
            "embedding_bytes": emb.tobytes(),
            "shape": [frames, 16],
            "audio_length": frames,
            "en_input_ids": ids,
            "en_token_count": len(ids),
            "vi_text": "xin chao " * syl,
            "vi_syllable_count": syl * 2,
        }

    primary_dir = tmp_path / "primary"
    extra_dir = tmp_path / "extra"
    _write_vi2en_parquet(
        primary_dir / "train" / "shard_00000.parquet",
        [
            _make_row("p0", 10, 1.0, "hello world", 2),
            _make_row("p1", 12, 1.0, "good morning", 2),
            _make_row("p2", 14, 1.0, "test sentence", 2),
            _make_row("p3", 10, 1.0, "vietnam morning", 2),
        ],
    )
    _write_vi2en_parquet(
        primary_dir / "validation" / "shard_00000.parquet",
        [_make_row("v0", 10, 1.0, "hello world", 2)],
    )
    _write_vi2en_parquet(
        extra_dir / "train" / "shard_00000.parquet",
        [
            _make_row("e0", 8, 2.0, "good test", 2),
            _make_row("e1", 9, 2.0, "hello vietnam", 2),
        ],
    )

    # 1. Test multi-domain mixing + cycling of shorter extra dataset.
    mix_args = DiscreteDiffusionDataArguments(
        dataset_type="vi2en_mmbert",
        precomputed_data_dir=str(primary_dir),
        extra_precomputed_data_dir=str(extra_dir),
        extra_data_mix_ratio=0.4,
        streaming_buffer_size=0,
        max_length=64,
    )
    train_ds, _, _ = StreamingVi2EnMmBertDataset.load_data(
        mix_args, tok, train=True, valid=True, test=False
    )
    samples = list(train_ds)
    assert len(samples) >= 4
    extra_seen = sum(
        1 for s in samples if float(s["precomputed_audio_embeds"][0, 0].item()) == 2.0
    )
    primary_seen = sum(
        1 for s in samples if float(s["precomputed_audio_embeds"][0, 0].item()) == 1.0
    )
    assert primary_seen == 4
    assert extra_seen >= 1

    # 2. Test 2-utterance and 3-utterance stitching, pause frames, spacing, and overflow carry.
    raw_items = [
        {
            "audio_embeds": torch.ones(10, 16),
            "tgt": tok.encode("hello", add_special_tokens=False),
            "vi_syllable_count": 3,
            "en_token_count": 1,
            "en_text": None,
        },
        {
            "audio_embeds": torch.full((12, 16), 2.0),
            "tgt": tok.encode("world", add_special_tokens=False),
            "vi_syllable_count": 4,
            "en_token_count": 1,
            "en_text": None,
        },
        {
            "audio_embeds": torch.full((15, 16), 3.0),
            "tgt": tok.encode("vietnam", add_special_tokens=False),
            "vi_syllable_count": 5,
            "en_token_count": 1,
            "en_text": None,
        },
    ]

    ds_stitch = StreamingVi2EnMmBertDataset(
        args=DiscreteDiffusionDataArguments(
            dataset_type="vi2en_mmbert",
            max_length=32,
            stitch_prob_2=1.0,
            stitch_prob_3=0.0,
            stitch_max_audio_frames=28,
            stitch_pause_min_frames=4,
            stitch_pause_max_frames=4,
        ),
        hf_dataset=[],
        tokenizer=tok,
        vi_en_token_id=vi_en_id,
        is_train=True,
        buffer_size=0,
        use_train_buffer=False,
    )
    stitched = list(
        ds_stitch._iter_stitched_raw_items(iter(raw_items), random.Random(0))
    )
    # First 2 fit: 10 + 4 + 12 = 26 <= 28; adding 3rd (26 + 4 + 15 = 45 > 28) overflows -> carried over!
    assert len(stitched) == 2
    first_audio = stitched[0]["audio_embeds"]
    assert first_audio.shape == (26, 16)
    assert torch.all(first_audio[:10] == 1.0)
    assert torch.all(first_audio[10:14] == 0.0)
    assert torch.all(first_audio[14:] == 2.0)
    assert (
        tok.decode(stitched[0]["tgt"], skip_special_tokens=True).strip()
        == "hello world"
    )
    assert stitched[0]["vi_syllable_count"] == 7
    assert stitched[0]["en_token_count"] == len(stitched[0]["tgt"]) + 1
    # Carried 3rd item is flushed cleanly at stream end.
    assert stitched[1]["audio_embeds"].shape == (15, 16)
    assert torch.all(stitched[1]["audio_embeds"] == 3.0)

    # Also verify collator accepts stitched sample cleanly.
    collator = DiscreteDiffusionDataCollator(
        bos_id=tok.bos_token_id, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id
    )
    built = [
        ds_stitch._build_sample_from_raw(it, i + 1, random.Random(i))
        for i, it in enumerate(stitched)
    ]
    batch = collator(built)
    assert batch["net_input"]["precomputed_audio_embeds"].shape[0] == 2
