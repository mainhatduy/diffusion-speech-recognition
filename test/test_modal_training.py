"""Unit tests for Modal training app helpers, ModernBERT unpadding, and length grouping."""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForMaskedLM, ModernBertConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.vi2en_mmbert import StreamingVi2EnMmBertDataset
from modal_app.train_app import (
    H100_HOURLY_USD,
    L40S_HOURLY_USD,
    _resolve_wandb_setting,
    compute_shard_ranges,
    partition_files,
    resolve_gpu_spec,
    select_best_sweep_entry,
    strip_envit5_prefix,
)
from model.backbones import ModernBertAdapter
from model.dd_model import (
    DiscreteDiffusionModelArguments,
    DiscreteDiffusionXLMRModel,
)
from model.pruned_tokenizer import DEFAULT_TASK_TOKEN, PrunedTokenizer


def _load_mmbert_test_helpers():
    """Reuse offline tokenizer/model helpers from ``test/test_mmbert_backbone.py``."""
    test_path = Path(__file__).resolve().parent / "test_mmbert_backbone.py"
    spec = importlib.util.spec_from_file_location(
        "test_mmbert_backbone", str(test_path)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_modernbert_unpad_repad_roundtrip_and_encode():
    """Verify ModernBertAdapter unpad/repad preserves valid tokens and zeros padding."""
    helpers = _load_mmbert_test_helpers()
    tok = helpers._make_pruned_tokenizer()
    cfg = helpers._make_tiny_modernbert_config(tok)
    hf_model = AutoModelForMaskedLM.from_config(cfg).eval()
    adapter = ModernBertAdapter(hf_model, use_unpadding=True)

    batch_size, seq_len = 2, 6
    input_ids = torch.tensor(
        [
            [tok.bos_token_id, 5, 6, 7, tok.eos_token_id, tok.pad_token_id],
            [
                tok.bos_token_id,
                8,
                9,
                tok.eos_token_id,
                tok.pad_token_id,
                tok.pad_token_id,
            ],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.int
    )
    embeds = adapter.embed_tokens(input_ids)

    unpadded, pos_ids, cu_seqlens, indices, max_len, bs, s_len = adapter._unpad_inputs(
        embeds, attention_mask
    )
    assert bs == batch_size
    assert s_len == seq_len
    assert max_len == 5
    assert cu_seqlens.tolist() == [0, 5, 9]
    assert unpadded.shape == (1, 9, cfg.hidden_size)
    assert pos_ids.tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 3]]

    repadded = adapter._repad_outputs(unpadded, indices, bs, s_len)
    assert repadded.shape == embeds.shape
    torch.testing.assert_close(repadded[0, :5], embeds[0, :5])
    torch.testing.assert_close(repadded[1, :4], embeds[1, :4])
    assert repadded[0, 5].abs().sum() == 0
    assert repadded[1, 4:].abs().sum() == 0

    # Verify global-attention parity between padded SDPA and unpadded packed path.
    global_cfg = ModernBertConfig(
        **{
            **cfg.to_dict(),
            "global_attn_every_n_layers": 1,
        }
    )
    global_model = AutoModelForMaskedLM.from_config(global_cfg).eval()
    global_adapter = ModernBertAdapter(global_model, use_unpadding=True)
    global_embeds = global_adapter.embed_tokens(input_ids)

    with torch.no_grad():
        padded_out = global_adapter.encode(global_embeds, attention_mask=attention_mask)

        # Simulate packed flash_attention_2 execution via global-attention SDPA on CPU.
        u_emb, u_pos, _, u_idx, _, u_bs, u_sl = global_adapter._unpad_inputs(
            global_embeds, attention_mask
        )
        out_0 = global_model.model(
            inputs_embeds=u_emb[:, :5], position_ids=u_pos[:, :5]
        ).last_hidden_state
        out_1 = global_model.model(
            inputs_embeds=u_emb[:, 5:], position_ids=u_pos[:, 5:]
        ).last_hidden_state
        packed_out = global_adapter._repad_outputs(
            torch.cat([out_0, out_1], dim=1), u_idx, u_bs, u_sl
        )

    torch.testing.assert_close(
        packed_out[0, :5], padded_out[0, :5], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        packed_out[1, :4], padded_out[1, :4], atol=1e-5, rtol=1e-5
    )


@patch("transformers.MoonshineStreamingModel")
@patch("transformers.AutoConfig.from_pretrained")
def test_bf16_audio_projector_dtype_alignment(mock_autoconfig, mock_moonshine_cls):
    """Verify float32 precomputed audio embeds align cleanly with bfloat16 projector."""
    helpers = _load_mmbert_test_helpers()
    mock_autoconfig.return_value = helpers._TinyAudioConfig(hidden_size=16)
    mock_moonshine_cls.return_value = helpers._TinyMoonshineModel()

    tok = helpers._make_pruned_tokenizer()
    mb_cfg = helpers._make_tiny_modernbert_config(tok)
    hf_model = AutoModelForMaskedLM.from_config(mb_cfg)

    args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=4,
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
    )
    args.dataset_type = "vi2en_mmbert"
    args.audio_encoder_name = "UsefulSensors/moonshine-streaming-medium"

    dd_model = DiscreteDiffusionXLMRModel(args, tok, hf_model).to(dtype=torch.bfloat16)
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    prev_tokens = torch.tensor([[vi_en_id, tok.bos_token_id, 5, tok.eos_token_id]])
    partial_mask = torch.tensor([[True, True, False, False]])
    audio_embeds_fp32 = torch.randn(1, 3, 16, dtype=torch.float32)

    with torch.no_grad():
        logits = dd_model(
            prev_output_tokens=prev_tokens,
            partial_mask=partial_mask,
            precomputed_audio_embeds=audio_embeds_fp32,
        )
    assert logits.shape == (1, 4, len(tok))
    assert logits.dtype == torch.bfloat16


def test_length_grouped_streaming_batching_and_worker_cap(tmp_path):
    """Verify StreamingVi2EnMmBertDataset groups pools by (audio_len + target_len)."""
    helpers = _load_mmbert_test_helpers()
    tok: PrunedTokenizer = helpers._make_pruned_tokenizer()
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)

    rows = []
    # Mix alternating short and long samples across audio_len + en_token_count.
    for idx in range(8):
        is_long = idx % 2 == 0
        audio_len = 20 if is_long else 2
        en_ids = tok.encode(
            "hello world good morning test sentence" if is_long else "hello",
            add_special_tokens=False,
        )
        emb = np.ones((audio_len, 16), dtype=np.float16).tobytes()
        rows.append(
            {
                "id": f"s{idx}.wav",
                "embedding_bytes": emb,
                "shape": [audio_len, 16],
                "audio_length": audio_len,
                "en_input_ids": en_ids,
                "en_token_count": len(en_ids),
                "vi_text": "xin chào",
                "vi_syllable_count": 2,
            }
        )

    args = SimpleNamespace(max_length=64)
    ds = StreamingVi2EnMmBertDataset(
        args=args,
        hf_dataset=rows,
        tokenizer=tok,
        vi_en_token_id=vi_en_id,
        is_train=True,
        buffer_size=0,
        use_train_buffer=False,
        seed=42,
        group_by_length=True,
        length_group_batch_size=4,
        length_group_pool_batches=2,
    )
    samples = list(ds)
    assert len(samples) == 8

    lengths = [
        int(s["precomputed_audio_embeds"].size(0)) + int(s["active_length"])
        for s in samples
    ]
    batch_0, batch_1 = lengths[:4], lengths[4:]
    # Each batch of 4 should contain exclusively short or exclusively long items.
    assert max(batch_0) - min(batch_0) == 0
    assert max(batch_1) - min(batch_1) == 0
    assert sorted([batch_0[0], batch_1[0]]) == [6, 29]

    # Verify worker sample cap splitting when simulating DataLoader workers.
    ds_capped = StreamingVi2EnMmBertDataset(
        args=args,
        hf_dataset=SimpleNamespace(n_shards=4),
        tokenizer=tok,
        vi_en_token_id=vi_en_id,
        max_samples=200,
    )
    caps = []
    for wid in range(4):
        with patch(
            "torch.utils.data.get_worker_info",
            return_value=SimpleNamespace(id=wid, num_workers=4),
        ):
            caps.append(ds_capped._resolve_worker_sample_cap())
    assert sum(caps) == 200
    assert caps == [50, 50, 50, 50]


def test_compute_shard_ranges_and_wandb_resolution(monkeypatch):
    """Verify shard range slicing, GPU spec resolution, file partitioning, and W&B resolution."""
    assert compute_shard_ranges(2, 25, 10) == [(2, 12), (12, 22), (22, 25)]
    assert compute_shard_ranges(2, 151, 10)[-1] == (142, 151)
    assert len(compute_shard_ranges(2, 151, 10)) == 15

    assert resolve_gpu_spec("l40s") == ("L40S", L40S_HOURLY_USD)
    assert resolve_gpu_spec("H100") == ("H100", H100_HOURLY_USD)
    assert partition_files(["a", "b", "c", "d", "e"], chunk_size=2) == [
        ["a", "b"],
        ["c", "d"],
        ["e"],
    ]

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_TOKEN", raising=False)
    assert _resolve_wandb_setting("wandb", "smoke-run") == "none"

    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    assert _resolve_wandb_setting("wandb", "smoke-run") == "wandb"
    assert _resolve_wandb_setting("none", "smoke-run") == "none"


def test_verify_dataset_stats_column_only():
    """Verify full-corpus statistics aggregation over Parquet count columns."""
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "data-preprocess"
        / "build_vi2en_mmbert_dataset.py"
    )
    spec = importlib.util.spec_from_file_location(
        "build_vi2en_mmbert_dataset", str(script_path)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _parquet_bytes(en_counts: list[int], vi_counts: list[int]) -> bytes:
        buf = io.BytesIO()
        tbl = pa.table({"en_token_count": en_counts, "vi_syllable_count": vi_counts})
        pq.write_table(tbl, buf)
        return buf.getvalue()

    fake_files = {
        "datasets/org/ds/data/train/shard_00000.parquet": _parquet_bytes(
            [4, 6], [3, 5]
        ),
        "datasets/org/ds/data/train/shard_00001.parquet": _parquet_bytes(
            [8, 10], [7, 9]
        ),
        "datasets/org/ds/data/dev/shard_00000.parquet": _parquet_bytes([6], [5]),
        "datasets/org/ds/data/validation/shard_00000.parquet": _parquet_bytes([5], [4]),
    }

    class _FakeFS:
        def __init__(self, token=None):
            self.token = token

        def open(self, path, _mode="rb"):
            return io.BytesIO(fake_files[path])

    with (
        patch.object(
            mod,
            "list_repo_files",
            return_value=[
                "data/train/shard_00000.parquet",
                "data/train/shard_00001.parquet",
                "data/dev/shard_00000.parquet",
                "data/validation/shard_00000.parquet",
            ],
        ),
        patch.object(mod, "HfFileSystem", _FakeFS),
    ):
        summary = mod.verify_dataset_stats(
            target_repo="org/ds", hf_token="dummy", max_workers=2
        )

    assert summary["train_shard_count"] == 2
    assert summary["dev_shard_count"] == 1
    assert summary["validation_shard_count"] == 1
    assert summary["train_samples"] == 4
    assert summary["dev_samples"] == 1
    assert summary["validation_samples"] == 1
    assert summary["total_samples"] == 6
    assert summary["train_stats"]["en_token_count"]["mean"] == 7.0
    assert summary["train_stats"]["en_token_count"]["max"] == 10
    assert abs(summary["train_stats"]["pearson_r"] - 1.0) < 1e-6


def test_streaming_dataset_preserves_shards_and_epochs(tmp_path):
    """Verify in-Python reservoir shuffle preserves HF shards and advances epoch."""
    from datasets import load_dataset

    helpers = _load_mmbert_test_helpers()
    tok = helpers._make_pruned_tokenizer()
    vi_en_id = tok.convert_tokens_to_ids("<vi_en>")
    shard_paths = []
    for s in range(2):
        p = tmp_path / f"shard_{s:05d}.parquet"
        pq.write_table(
            pa.table(
                {
                    "embedding_bytes": [
                        np.ones((8, 768), dtype=np.float16).tobytes() for _ in range(4)
                    ],
                    "shape": [[8, 768] for _ in range(4)],
                    "en_input_ids": [
                        [tok.bos_token_id, 5, 6, 7, tok.eos_token_id] for _ in range(4)
                    ],
                    "vi_syllable_count": [3 for _ in range(4)],
                    "en_token_count": [3 for _ in range(4)],
                }
            ),
            p,
        )
        shard_paths.append(str(p))

    hf_ds = load_dataset(
        "parquet", data_files=shard_paths, streaming=True, split="train"
    )
    assert hf_ds.n_shards == 2
    ds = StreamingVi2EnMmBertDataset(
        args=SimpleNamespace(max_length=64),
        hf_dataset=hf_ds,
        tokenizer=tok,
        vi_en_token_id=vi_en_id,
        is_train=True,
        buffer_size=4,
        use_train_buffer=False,
        group_by_length=False,
    )
    epoch0 = list(ds)
    epoch1 = list(ds)
    assert len(epoch0) == 8
    assert len(epoch1) == 8
    assert ds._epoch == 2
    assert ds.hf_dataset.n_shards == 2


def test_prefix_config_parses_l40s_settings():
    """Verify configs/vi2en_mmbert_prefix.json parses tuned L40S settings cleanly."""
    import json

    from transformers import HfArgumentParser

    from data.dd_data import DiscreteDiffusionDataArguments
    from dd_generator import DiscreteDiffusionGeneratorArguments
    from model.dd_model import DiscreteDiffusionModelArguments
    from trainer.dd_trainer import DiscreteDiffusionTrainingArguments

    cfg_path = PROJECT_ROOT / "configs" / "vi2en_mmbert_prefix.json"
    with open(cfg_path, encoding="utf-8") as f:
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
    data_args, _model_args, train_args, _gen_args = parser.parse_dict(raw)
    assert data_args.streaming_length_grouping is True
    assert not hasattr(train_args, "group_by_length")
    assert train_args.per_device_train_batch_size == 64
    assert train_args.gradient_accumulation_steps == 4
    assert train_args.optim.value == "adamw_torch_fused"
    assert train_args.dataloader_num_workers == 4
    assert raw["dataloader_pin_memory"] is True
    assert train_args.dataloader_prefetch_factor == 4
    assert train_args.dataloader_persistent_workers is True


def test_strip_envit5_prefix():
    """Verify strip_envit5_prefix cleans leading 'en:' labels from EnviT5 outputs."""
    assert strip_envit5_prefix("en: Hello world.") == "Hello world."
    assert strip_envit5_prefix("EN:   Another test.") == "Another test."
    assert strip_envit5_prefix("No prefix here.") == "No prefix here."


def test_select_best_sweep_entry_ranking():
    """Verify select_best_sweep_entry ranks by norm BLEU-4, raw BLEU-4, then chrF++."""
    import pytest

    with pytest.raises(ValueError, match="non-empty"):
        select_best_sweep_entry([])

    entries = [
        {"name": "a", "summary": {"bleu-4": 9.1, "bleu-4-raw": 9.0, "chrf++": 31.0}},
        {"name": "b", "summary": {"bleu-4": 9.5, "bleu-4-raw": 9.2, "chrf++": 30.0}},
        {"name": "c", "summary": {"bleu-4": 9.5, "bleu-4-raw": 9.4, "chrf++": 29.0}},
    ]
    assert select_best_sweep_entry(entries)["name"] == "c"


def test_phase3_gen_config_parses_cleanly():
    """Verify configs/vi2en_mmbert_v2_gen.json parses Phase 3 settings cleanly."""
    import json

    from transformers import HfArgumentParser

    from data.dd_data import DiscreteDiffusionDataArguments
    from dd_generator import DiscreteDiffusionGeneratorArguments
    from trainer.dd_trainer import DiscreteDiffusionTrainingArguments

    cfg_path = PROJECT_ROOT / "configs" / "vi2en_mmbert_v2_gen.json"
    with open(cfg_path, encoding="utf-8") as f:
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
    data_args, model_args, train_args, _gen_args = parser.parse_dict(
        raw, allow_extra_keys=False
    )
    assert model_args.modernbert_local_attention == 1536
    assert model_args.audio_downsample_factor == 2
    assert data_args.stitch_max_audio_frames == 1200
    assert data_args.extra_data_mix_ratio == 0.35
    assert train_args.max_steps == 5500
    assert train_args.load_best_model_at_end is False
