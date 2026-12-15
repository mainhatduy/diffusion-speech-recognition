"""Unit tests for Phase 4 v2 length stage (bridge2x, 1200 frames, stitched dev calibration)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForMaskedLM, HfArgumentParser, ModernBertConfig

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
from model.dd_model import (
    DiscreteDiffusionModelArguments,
    DiscreteDiffusionXLMRModel,
)
from model.pruned_tokenizer import DEFAULT_TASK_TOKEN
from model.syllable_length_predictor import (
    resolve_infer_buffer_params,
    snapshot_generator_checksums,
    verify_generator_unchanged,
    verify_length_stage_wiring,
)
from trainer.dd_trainer import (
    DiscreteDiffusionTrainingArguments,
    SyllableLengthTrainer,
)


def _load_mmbert_helpers():
    """Load offline tokenizer and tiny ModernBERT helpers from ``test_mmbert_backbone.py``."""
    test_path = Path(__file__).resolve().parent / "test_mmbert_backbone.py"
    spec = importlib.util.spec_from_file_location(
        "test_mmbert_backbone_v2_len", str(test_path)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_v2_modernbert_config(tok, *, local_attention: int = 1536) -> ModernBertConfig:
    """Create a tiny ModernBERT config with v2 local attention settings."""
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
        max_position_embeddings=1024,
        embedding_dropout=0.0,
        attention_dropout=0.0,
        mlp_dropout=0.0,
    )


def _write_vi2en_parquet(path: Path, rows: list[dict]) -> None:
    """Write Parquet shards matching ``vietspeech-vi2en-mmbert`` schema."""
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
            ("en_text", pa.string()),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def test_v2_length_config_parses_cleanly():
    """Verify configs/vi2en_mmbert_v2_length.json parses cleanly without extra keys."""
    cfg_path = PROJECT_ROOT / "configs" / "vi2en_mmbert_v2_length.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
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
    data_args, model_args, train_args, _gen_args = parser.parse_dict(
        raw, allow_extra_keys=False
    )
    assert model_args.modernbert_local_attention == 1536
    assert model_args.audio_downsample_factor == 2
    assert model_args.audio_projector_type == "conv_mlp"
    assert model_args.length_mode == "syllable"
    assert model_args.max_syllables == 192
    assert model_args.max_target_len == 192
    assert data_args.max_length == 192
    assert data_args.extra_data_mix_ratio == 0.35
    assert data_args.stitch_prob_2 == 0.3
    assert data_args.stitch_prob_3 == 0.2
    assert data_args.stitch_max_audio_frames == 1200
    assert train_args.max_steps == 2500
    assert train_args.length_training_stage is True
    assert train_args.length_coverage_target == 0.97
    assert (
        train_args.hub_model_id == "aiai-laboratory/discrete-diffusion-vi2en-mmbert-v2"
    )


def test_bridge2x_1200_frames_and_wiring_verification(tmp_path):
    """Verify bridge2x generator loads into length stage with 0 dropped keys and handles 1200 frames."""
    helpers = _load_mmbert_helpers()
    tok = helpers._make_pruned_tokenizer()
    mb_cfg = _make_v2_modernbert_config(tok, local_attention=1536)

    # 1. Save a pure bridge2x generator checkpoint (no syllable_length_predictor).
    gen_args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=8,
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        load_audio_encoder=False,
        audio_hidden_size=16,
        modernbert_local_attention=1536,
        audio_downsample_factor=2,
        audio_projector_type="conv_mlp",
        length_mode="legacy",
    )
    gen_args.dataset_type = "vi2en_mmbert"
    gen_model = DiscreteDiffusionXLMRModel(
        gen_args, tok, AutoModelForMaskedLM.from_config(mb_cfg)
    )
    assert gen_model.audio_bridge is not None
    gen_ckpt = tmp_path / "v2_gen_ckpt"
    gen_ckpt.mkdir()
    torch.save(gen_model.state_dict(), gen_ckpt / "pytorch_model.bin")

    # 2. Build bridge2x length-stage model with max_syllables=192, max_target_len=192.
    len_args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=8,
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        load_audio_encoder=False,
        audio_hidden_size=16,
        modernbert_local_attention=1536,
        audio_downsample_factor=2,
        audio_projector_type="conv_mlp",
        length_mode="syllable",
        max_syllables=192,
        max_target_len=192,
        syllable_length_nhead=4,
        syllable_length_dropout=0.0,
    )
    len_args.dataset_type = "vi2en_mmbert"
    len_model = DiscreteDiffusionXLMRModel(
        len_args, tok, AutoModelForMaskedLM.from_config(mb_cfg)
    )
    sd = torch.load(
        gen_ckpt / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    len_model.backbone_adapter.fix_tied_weights_in_state_dict(sd, prefix="model.")
    incompatible = len_model.load_state_dict(sd, strict=False)
    len_model.backbone_adapter.tie_weights()
    len_model.configure_length_training(True)

    wiring = verify_length_stage_wiring(len_model, incompatible_keys=incompatible)
    assert wiring["frozen_generator_params"] == sum(
        p.numel() for p in gen_model.parameters()
    )
    assert not any(
        p.requires_grad
        for name, p in len_model.named_parameters()
        if not name.startswith("syllable_length_predictor.")
    )
    baseline = snapshot_generator_checksums(len_model)

    # 3. Forward/backward over raw 50 Hz 1200-frame audio (24.0s) without truncation.
    raw_1200 = torch.randn(2, 1200, 16)
    mask_1200 = torch.ones(2, 1200, dtype=torch.int)
    mask_1200[1, 950:] = 0
    embeds_50hz, valid_mask = len_model.encode_audio_for_length(
        precomputed_audio_embeds=raw_1200,
        precomputed_audio_mask=mask_1200,
    )
    assert embeds_50hz.shape == (2, 1200, 32)
    assert valid_mask.sum(dim=-1).tolist() == [1200, 950]

    pred_out = len_model.syllable_length_predictor(
        embeds_50hz, valid_mask, true_syllable_count=torch.tensor([110, 85])
    )
    assert pred_out["syllable_logits"].shape == (2, 193)
    assert pred_out["en_logits"].shape == (2, 193)

    loss, _ = len_model.syllable_length_predictor.compute_loss(
        pred_out, torch.tensor([110, 85]), torch.tensor([145, 112])
    )
    opt = torch.optim.AdamW(
        [p for p in len_model.parameters() if p.requires_grad], lr=1e-3
    )
    opt.zero_grad()
    loss.backward()
    opt.step()
    verify_generator_unchanged(len_model, baseline)


def test_deterministic_mixed_stitched_dev_calibration_and_roundtrip(tmp_path):
    """Verify mixed+stitched dev calibration >=97% and bridge2x+192 save/reload roundtrip."""
    helpers = _load_mmbert_helpers()
    tok = helpers._make_pruned_tokenizer()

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
            "en_text": text,
        }

    primary_dir = tmp_path / "full"
    extra_dir = tmp_path / "multidomain"
    _write_vi2en_parquet(
        primary_dir / "data" / "train" / "shard_00000.parquet",
        [_make_row("p_train_0", 200, 1.0, "train sample", 2)],
    )
    _write_vi2en_parquet(
        primary_dir / "data" / "dev" / "shard_00000.parquet",
        [
            _make_row(f"p_dev_{i}", 300 + (i % 3) * 50, 1.0, "hello world test", 4)
            for i in range(12)
        ],
    )
    _write_vi2en_parquet(
        primary_dir / "data" / "validation" / "shard_00000.parquet",
        [_make_row("p_val_0", 200, 9.0, "validation must stay untouched", 4)],
    )
    _write_vi2en_parquet(
        extra_dir / "dev" / "shard_00000.parquet",
        [
            _make_row(f"e_dev_{i}", 350, 2.0, "vietnam morning news", 4)
            for i in range(6)
        ],
    )

    data_args = DiscreteDiffusionDataArguments(
        dataset_type="vi2en_mmbert",
        precomputed_data_dir=str(primary_dir),
        extra_precomputed_data_dir=str(extra_dir),
        extra_data_mix_ratio=0.35,
        stitch_prob_2=0.35,
        stitch_prob_3=0.35,
        stitch_max_audio_frames=1200,
        stitch_pause_min_frames=4,
        stitch_pause_max_frames=8,
        max_length=192,
        streaming_buffer_size=0,
        val_streaming_size=10,
    )
    dev_ds = StreamingVi2EnMmBertDataset.load_dev_data(data_args, tok)
    assert dev_ds is not None

    pass_1 = list(dev_ds)
    pass_2 = list(dev_ds)
    assert len(pass_1) == len(pass_2) and len(pass_1) >= 4
    # Deterministic across repeated eval/calibration passes.
    assert [int(s["precomputed_audio_embeds"].size(0)) for s in pass_1] == [
        int(s["precomputed_audio_embeds"].size(0)) for s in pass_2
    ]
    # Contains both multi-domain samples and stitched long (>600 frames) samples.
    assert any(float(s["precomputed_audio_embeds"][0, 0].item()) == 2.0 for s in pass_1)
    assert any(int(s["precomputed_audio_embeds"].size(0)) > 600 for s in pass_1)
    # Validation split never mixes or stitches.
    _, val_ds, _ = StreamingVi2EnMmBertDataset.load_data(
        data_args, tok, train=False, valid=True, test=False
    )
    val_items = list(val_ds)
    assert len(val_items) == 1
    assert int(val_items[0]["precomputed_audio_embeds"].size(0)) == 200

    # Run calibration + checkpoint save + reload roundtrip via eval_vi2en.
    mb_cfg = _make_v2_modernbert_config(tok, local_attention=1536)
    model_args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=8,
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        skip_legacy_length_head=True,
        load_audio_encoder=False,
        audio_hidden_size=16,
        modernbert_local_attention=1536,
        audio_downsample_factor=2,
        audio_projector_type="conv_mlp",
        length_mode="syllable",
        max_syllables=192,
        max_target_len=192,
        syllable_length_nhead=4,
        syllable_length_dropout=0.0,
    )
    model_args.dataset_type = "vi2en_mmbert"
    model = DiscreteDiffusionXLMRModel(
        model_args, tok, AutoModelForMaskedLM.from_config(mb_cfg)
    )
    model.configure_length_training(True)
    # Force predictor output near max true length in dev so buffer calibration reaches >=97%.
    max_true_en = max(int(s["en_token_count"]) for s in pass_1)
    with torch.no_grad():
        model.syllable_length_predictor.en_length_head[-1].weight.zero_()
        model.syllable_length_predictor.en_length_head[-1].bias.fill_(-20.0)
        model.syllable_length_predictor.en_length_head[-1].bias[
            max(1, max_true_en - 2)
        ] = 20.0

    out_dir = tmp_path / "v2_len_out"
    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(out_dir),
        per_device_eval_batch_size=4,
        report_to="none",
        use_cpu=True,
        length_training_stage=True,
        length_coverage_target=0.97,
    )
    collator = DiscreteDiffusionDataCollator(
        bos_id=tok.bos_token_id, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id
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
    assert calib["chosen_coverage"] >= 0.97

    dev_metrics = trainer.evaluate_length_split(dev_ds)
    assert dev_metrics["calibrated_coverage"] >= 0.97
    assert dev_metrics["duration_buckets"]

    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["modernbert_local_attention"] == 1536
    assert saved_cfg["audio_downsample_factor"] == 2
    assert saved_cfg["audio_projector_type"] == "conv_mlp"
    assert saved_cfg["max_syllables"] == 192
    assert saved_cfg["max_target_len"] == 192
    assert saved_cfg["infer_buffer_ratio"] == calib["chosen_ratio"]
    assert saved_cfg["infer_buffer_min"] == calib["chosen_min"]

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
        reloaded, _, reloaded_cfg, _ = eval_vi2en.load_model_and_tokenizer(
            str(out_dir), "cpu"
        )
    assert reloaded_cfg.modernbert_local_attention == 1536
    assert reloaded_cfg.audio_downsample_factor == 2
    assert reloaded_cfg.audio_projector_type == "conv_mlp"
    assert reloaded_cfg.max_target_len == 192
    assert reloaded.audio_bridge is not None
    assert reloaded.syllable_length_predictor.max_target_len == 192

    # Force a long prediction (160) and confirm canvas respects max_target_len=192 (>128 cap).
    with torch.no_grad():
        reloaded.syllable_length_predictor.en_length_head[-1].weight.zero_()
        reloaded.syllable_length_predictor.en_length_head[-1].bias.fill_(-20.0)
        reloaded.syllable_length_predictor.en_length_head[-1].bias[160] = 20.0
    ratio, buf_min, max_tgt = resolve_infer_buffer_params(reloaded)
    assert max_tgt == 192
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    prefix = torch.tensor([[vi_en_id, tok.bos_token_id]], dtype=torch.long)
    prefix_mask = torch.tensor([[True, True]])
    _, dec_out = reloaded.initialize_decode_samples(
        prefix,
        prefix_mask,
        prefix_mask,
        oracle_length=False,
        precomputed_audio_embeds=torch.randn(1, 20, 16),
        precomputed_audio_mask=torch.ones(1, 20, dtype=torch.int),
    )
    expected_canvas = min(192, int(np.ceil(160 * (1.0 + ratio))) + buf_min)
    assert dec_out.output_tokens.shape == (1, 2 + expected_canvas)
    assert dec_out.output_tokens.shape[1] > 130
