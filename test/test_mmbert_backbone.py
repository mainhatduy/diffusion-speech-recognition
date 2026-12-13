"""Tests for ModernBERT backbone adapter, prefix fusion, MASK buffer, and dataset."""

from __future__ import annotations

import json
import math
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from transformers import (
    AutoModelForMaskedLM,
    ModernBertConfig,
    PreTrainedTokenizerFast,
    RobertaConfig,
)

from data.collator import DiscreteDiffusionDataCollator
from data.vi2en_mmbert import StreamingVi2EnMmBertDataset
from dd_generator import DiscreteDiffusionGenerator, DiscreteDiffusionGeneratorArguments
from model.backbones import (
    ModernBertAdapter,
    XLMRobertaAdapter,
    create_backbone_adapter,
)
from model.configuration_dlm import DiscreteDiffusionConfig
from model.dd_model import (
    DiscreteDiffusionModelArguments,
    DiscreteDiffusionXLMRModel,
)
from model.modeling_dlm import DiscreteDiffusionModel
from model.pruned_tokenizer import DEFAULT_TASK_TOKEN, PrunedTokenizer
from trainer.dd_trainer import (
    DiscreteDiffusionTrainer,
    DiscreteDiffusionTrainingArguments,
)
from utils import load_ckpt, load_model_tokenizer


class _TinyAudioConfig:
    """Mock Moonshine audio config."""

    def __init__(self, hidden_size: int = 16) -> None:
        self.hidden_size = hidden_size

    def to_dict(self) -> dict:
        return {"hidden_size": self.hidden_size}


class _TinyAudioEncoder(nn.Module):
    """Mock frozen Moonshine encoder."""

    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = _TinyAudioConfig(hidden_size=hidden_size)
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x, attention_mask=None):
        batch_size = x.size(0)

        class _Out:
            last_hidden_state = torch.zeros(batch_size, 4, 16, device=x.device)

        return _Out()

    def _get_feature_vector_attention_mask(self, feature_vector_length, attention_mask):
        return torch.ones(
            attention_mask.size(0),
            feature_vector_length,
            dtype=torch.int,
            device=attention_mask.device,
        )


class _TinyMoonshineModel:
    """Mock MoonshineStreamingModel exposing ``encoder``."""

    def __init__(self) -> None:
        self.encoder = _TinyAudioEncoder(hidden_size=16)


def _build_synthetic_tokenizer(extra_words: list[str]) -> PreTrainedTokenizerFast:
    """Build a download-free WordLevel tokenizer for offline unit tests."""
    special_tokens = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
        "<mask>",
        "<start_of_turn>",
        "<end_of_turn>",
    ]
    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(special_tokens)}
    for token in [f"<0x{b:02X}>" for b in range(4)]:
        vocab[token] = len(vocab)
    for word in extra_words:
        if word not in vocab:
            vocab[word] = len(vocab)
    for unused_idx in range(10):
        vocab[f"<unused_pruned_{unused_idx}>"] = len(vocab)

    tokenizer_payload = {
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
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<eos>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
                {"SpecialToken": {"id": "<eos>", "type_id": 1}},
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]},
                "<eos>": {"id": "<eos>", "ids": [1], "tokens": ["<eos>"]},
            },
        },
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>",
        },
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as tmp:
        json.dump(tokenizer_payload, tmp)
        tmp.flush()
        return PreTrainedTokenizerFast(
            tokenizer_file=tmp.name,
            bos_token="<bos>",
            eos_token="<eos>",
            unk_token="<unk>",
            pad_token="<pad>",
            mask_token="<mask>",
            additional_special_tokens=["<start_of_turn>", "<end_of_turn>"],
        )


def _make_pruned_tokenizer() -> PrunedTokenizer:
    """Build a small offline PrunedTokenizer with <vi_en> at the end."""
    base_tok = _build_synthetic_tokenizer(
        ["hello", "world", "good", "morning", "test", "sentence", "vietnam"]
    )
    kept_old_ids = [
        idx
        for tok, idx in sorted(base_tok.get_vocab().items(), key=lambda x: x[1])
        if not tok.startswith("<unused_pruned_")
    ]
    return PrunedTokenizer(
        base_tokenizer=base_tok,
        kept_old_ids=kept_old_ids,
        added_special_tokens=[DEFAULT_TASK_TOKEN],
    )


def _make_tiny_modernbert_config(tokenizer: PrunedTokenizer) -> ModernBertConfig:
    """Build a tiny ModernBertConfig matching ``tokenizer``."""
    return ModernBertConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        mask_token_id=tokenizer.mask_token_id,
        unk_token_id=tokenizer.unk_token_id,
        cls_token_id=tokenizer.bos_token_id,
        sep_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=True,
        max_position_embeddings=128,
        embedding_dropout=0.0,
        attention_dropout=0.0,
        mlp_dropout=0.0,
    )


def test_backbone_adapters_parity_and_selection():
    """Verify adapter selection by model_type and exact forward parity."""
    tok = _make_pruned_tokenizer()
    mb_cfg = _make_tiny_modernbert_config(tok)
    mb_hf = AutoModelForMaskedLM.from_config(mb_cfg).eval()
    mb_adapter = create_backbone_adapter(mb_hf)
    assert isinstance(mb_adapter, ModernBertAdapter)
    assert mb_adapter.hidden_size == 32
    assert mb_adapter.vocab_size == len(tok)

    input_ids = torch.tensor([[tok.bos_token_id, 5, 6, tok.eos_token_id]])
    attn = torch.ones_like(input_ids)
    with torch.no_grad():
        ref_logits = mb_hf(input_ids=input_ids, attention_mask=attn).logits
        embeds = mb_adapter.embed_tokens(input_ids)
        hidden = mb_adapter.encode(embeds, attention_mask=attn)
        adapter_logits = mb_adapter.lm_head(hidden)
    torch.testing.assert_close(adapter_logits, ref_logits)

    rob_cfg = RobertaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
    )
    rob_hf = AutoModelForMaskedLM.from_config(rob_cfg).eval()
    rob_adapter = create_backbone_adapter(rob_hf)
    assert isinstance(rob_adapter, XLMRobertaAdapter)
    rob_ids = torch.tensor([[0, 5, 6, 2]])
    rob_attn = torch.ones_like(rob_ids)
    with torch.no_grad():
        rob_ref = rob_hf(input_ids=rob_ids, attention_mask=rob_attn).logits
        rob_adapter_logits = rob_adapter.lm_head(
            rob_adapter.encode(
                rob_adapter.embed_tokens(rob_ids), attention_mask=rob_attn
            )
        )
    torch.testing.assert_close(rob_adapter_logits, rob_ref)


@patch("transformers.MoonshineStreamingModel")
@patch("transformers.AutoConfig.from_pretrained")
def test_modernbert_forward_backward_and_prefix_removal(
    mock_autoconfig, mock_moonshine_cls
):
    """Verify ModernBERT prefix fusion forward/backward pass and audio slice before LM head."""
    mock_autoconfig.return_value = _TinyAudioConfig(hidden_size=16)
    mock_moonshine_cls.return_value = _TinyMoonshineModel()

    tok = _make_pruned_tokenizer()
    mb_cfg = _make_tiny_modernbert_config(tok)
    hf_model = AutoModelForMaskedLM.from_config(mb_cfg)

    args = DiscreteDiffusionModelArguments(
        num_diffusion_timesteps=10,
        diffusion_type="absorbing",
        audio_fusion_strategy="prefix",
        pretrained_audio_encoder=False,
        tokenizer_type="pruned",
        use_modality_embedding=True,
        use_train_buffer=True,
        train_buffer_ratio=0.25,
        train_buffer_min=4,
    )
    args.dataset_type = "vi2en_mmbert"
    args.audio_encoder_name = "UsefulSensors/moonshine-streaming-medium"

    model = DiscreteDiffusionXLMRModel(args, tok, hf_model).train()
    assert model.modality_embedding.shape == (2, 32)
    assert model.audio_projector.in_features == 16
    assert model.audio_projector.out_features == 32

    seen_head_shapes = []

    def _capture_head(_module, inputs):
        seen_head_shapes.append(inputs[0].shape)

    hook = model.model.head.register_forward_pre_hook(_capture_head)

    batch_size = 2
    t_audio = 5
    t_text = 7
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    prev_tokens = torch.tensor(
        [
            [
                vi_en_id,
                tok.bos_token_id,
                7,
                tok.mask_token_id,
                9,
                tok.eos_token_id,
                tok.pad_token_id,
            ],
            [
                vi_en_id,
                tok.bos_token_id,
                tok.mask_token_id,
                8,
                tok.eos_token_id,
                tok.pad_token_id,
                tok.pad_token_id,
            ],
        ],
        dtype=torch.long,
    )
    partial_mask = torch.zeros(batch_size, t_text, dtype=torch.bool)
    partial_mask[:, :2] = True
    attention_mask = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0]], dtype=torch.int
    )
    audio_embeds = torch.randn(batch_size, t_audio, 16)
    audio_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.int)

    logits = model(
        prev_output_tokens=prev_tokens,
        partial_mask=partial_mask,
        attention_mask=attention_mask,
        precomputed_audio_embeds=audio_embeds,
        precomputed_audio_mask=audio_mask,
    )
    hook.remove()

    assert logits.shape == (batch_size, t_text, len(tok))
    assert seen_head_shapes == [torch.Size([batch_size, t_text, 32])]

    loss = logits.sum()
    loss.backward()
    assert model.audio_projector.weight.grad is not None
    assert model.modality_embedding.grad is not None
    assert model.modality_embedding.grad.abs().sum() > 0


def test_buffer_dataset_collator_trainer_and_inference_canvas(tmp_path):
    """Verify buffer slot labels, maskability, loss inclusion, and inference canvas."""
    tok = _make_pruned_tokenizer()
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)

    # Build a tiny local Parquet shard matching build_vi2en_mmbert_dataset schema
    train_dir = tmp_path / "data" / "train"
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
    train_ds, val_ds, _ = StreamingVi2EnMmBertDataset.load_data(
        data_args, tok, train=True, valid=True, test=False
    )
    samples = list(train_ds)
    assert len(samples) == 2

    for sample, raw in zip(samples, rows):
        src = sample["source"].tolist()
        tgt_len = len(raw["en_input_ids"])
        assert src[:2] == [vi_en_id, tok.bos_token_id]
        eos_idx = 2 + tgt_len
        assert src[eos_idx] == tok.eos_token_id
        buf_slots = src[eos_idx + 1 :]
        buf_max = max(4, math.ceil(0.25 * tgt_len))
        assert 0 <= len(buf_slots) <= buf_max
        assert all(tok_id == tok.pad_token_id for tok_id in buf_slots)
        assert sample["active_length"] == len(src)

    # Validation split must have k = 0 buffer slots
    val_samples = list(val_ds)
    assert val_samples[0]["source"].tolist() == [
        vi_en_id,
        tok.bos_token_id,
        *en_ids,
        tok.eos_token_id,
    ]

    # Disabled buffer flag must produce k = 0 in training
    data_args_off = SimpleNamespace(**{**data_args.__dict__, "use_train_buffer": False})
    train_off, _, _ = StreamingVi2EnMmBertDataset.load_data(
        data_args_off, tok, train=True, valid=False, test=False
    )
    for sample, raw in zip(list(train_off), rows):
        assert len(sample["source"]) == 2 + len(raw["en_input_ids"]) + 1

    # Collator marks buffer slots as attention_mask=1 and maskable_mask=True
    collator = DiscreteDiffusionDataCollator(
        bos_id=tok.bos_token_id, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id
    )
    # Force explicit buffer sample to test collator + q_sample_coupled
    s_with_buf = {
        "id": 1,
        "source": torch.tensor(
            [
                vi_en_id,
                tok.bos_token_id,
                *en_ids,
                tok.eos_token_id,
                tok.pad_token_id,
                tok.pad_token_id,
            ]
        ),
        "target": torch.tensor([tok.bos_token_id, *en_ids, tok.eos_token_id]),
        "src_length": 2,
        "active_length": 2 + len(en_ids) + 1 + 2,
        "precomputed_audio_embeds": torch.ones(4, 16),
    }
    s_shorter = {
        "id": 2,
        "source": torch.tensor(
            [vi_en_id, tok.bos_token_id, *en_ids[:2], tok.eos_token_id]
        ),
        "target": torch.tensor([tok.bos_token_id, *en_ids[:2], tok.eos_token_id]),
        "src_length": 2,
        "active_length": 2 + 2 + 1,
        "precomputed_audio_embeds": torch.ones(4, 16),
    }
    batch = collator([s_with_buf, s_shorter])
    buf_start = 2 + len(en_ids) + 1
    assert batch["net_input"]["attention_mask"][
        0, buf_start : buf_start + 2
    ].tolist() == [1, 1]
    assert batch["net_input"]["maskable_mask"][
        0, buf_start : buf_start + 2
    ].tolist() == [True, True]
    assert batch["net_input"]["attention_mask"][1, 5:].eq(0).all()
    assert (~batch["net_input"]["maskable_mask"][1, 5:]).all()

    # Check trainer compute_loss runs and includes buffer slots when masked
    mb_cfg = _make_tiny_modernbert_config(tok)
    dlm_cfg = DiscreteDiffusionConfig(
        backbone_config=mb_cfg.to_dict(),
        num_diffusion_timesteps=10,
        diffusion_type="absorbing",
        dataset_type="vi2en_mmbert",
        audio_encoder_name="UsefulSensors/moonshine-streaming-medium",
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
        dlm_model = DiscreteDiffusionModel(dlm_cfg)

    train_args = DiscreteDiffusionTrainingArguments(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=2,
        report_to="none",
        use_cpu=True,
    )
    gen = DiscreteDiffusionGenerator(
        DiscreteDiffusionGeneratorArguments(oracle_length=True), tokenizer=tok
    )
    trainer = DiscreteDiffusionTrainer(
        model=dlm_model, args=train_args, generator=gen, data_collator=collator
    )
    loss = trainer.compute_loss(dlm_model, batch)
    assert torch.isfinite(loss)
    loss.backward()

    # Verify inference canvas length = given_length + buffer and EOS/PAD cutoff
    val_tokens = torch.tensor([[vi_en_id, tok.bos_token_id, *en_ids, tok.eos_token_id]])
    val_partial = torch.tensor([[True, True, False, False, False, False, False]])
    new_partial, dec_out = dlm_model.initialize_decode_samples(
        val_tokens, val_partial, val_partial, oracle_length=True
    )
    given_len = len(en_ids) + 1
    expected_buf = max(4, math.ceil(0.25 * given_len))
    assert dec_out.output_tokens.shape == (1, 2 + given_len + expected_buf)
    assert dec_out.output_tokens[0, 2:].eq(tok.mask_token_id).all()
    assert (~new_partial[0, 2:]).all()

    # Verify cut at first EOS or PAD in generator.generate (given_len=2, buf=4 -> canvas len 8)
    scripted_seq = torch.tensor(
        [
            vi_en_id,
            tok.bos_token_id,
            7,
            8,
            tok.pad_token_id,
            9,
            tok.eos_token_id,
            tok.pad_token_id,
        ]
    )
    with patch.object(
        gen,
        "denoise_step",
        side_effect=lambda _m, d, _p, **kw: d._replace(
            output_tokens=scripted_seq.unsqueeze(0), step=d.max_step
        ),
    ):
        hyps, _ = gen.generate(
            dlm_model,
            {
                "net_input": {
                    "src_tokens": val_tokens[:, :4],
                    "partial_masks": val_partial[:, :4],
                }
            },
        )
    assert hyps[0].tolist() == [7, 8]


@patch("transformers.MoonshineStreamingModel")
def test_checkpoint_roundtrip_and_pruned_load_model_tokenizer(
    mock_moonshine_cls, tmp_path
):
    """Verify save/load round trip for HF DiscreteDiffusionModel, ckpt loader, and PrunedTokenizer."""
    from transformers import AutoConfig as RealAutoConfig

    real_from_pretrained = RealAutoConfig.from_pretrained

    def _autoconfig_side_effect(name, *args, **kwargs):
        if "moonshine" in str(name):
            return _TinyAudioConfig(hidden_size=16)
        return real_from_pretrained(name, *args, **kwargs)

    mock_moonshine_cls.return_value = _TinyMoonshineModel()

    tok = _make_pruned_tokenizer()
    mb_cfg = _make_tiny_modernbert_config(tok)

    with patch(
        "transformers.AutoConfig.from_pretrained", side_effect=_autoconfig_side_effect
    ):
        # 1. HuggingFace DiscreteDiffusionModel save_pretrained -> from_pretrained -> generate
        dlm_cfg = DiscreteDiffusionConfig(
            backbone_config=mb_cfg.to_dict(),
            num_diffusion_timesteps=4,
            diffusion_type="absorbing",
            dataset_type="vi2en_mmbert",
            audio_encoder_name="UsefulSensors/moonshine-streaming-medium",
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
            pretrained_audio_encoder=False,
        )
        model = DiscreteDiffusionModel(dlm_cfg).eval()
        ckpt_dir = tmp_path / "hf_ckpt"
        model.save_pretrained(ckpt_dir)
        tok.save_pretrained(ckpt_dir)

        restored = DiscreteDiffusionModel.from_pretrained(ckpt_dir).eval()
        restored_tok = PrunedTokenizer.from_pretrained(ckpt_dir)
        assert len(restored_tok) == len(tok)
        assert restored.modality_embedding.shape == (2, 32)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value)

        vi_en_id = restored_tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
        src = torch.tensor([[vi_en_id, restored_tok.bos_token_id]])
        generated = restored.generate(
            input_ids=src,
            max_iterations=2,
            max_length=4,
            precomputed_audio_embeds=torch.randn(1, 3, 16),
            precomputed_audio_mask=torch.ones(1, 3, dtype=torch.int),
        )
        assert generated.ndim == 2

        # 2. load_model_tokenizer with tokenizer_type="pruned"
        pruned_dir = tmp_path / "pruned_repo"
        AutoModelForMaskedLM.from_config(mb_cfg).save_pretrained(pruned_dir)
        tok.save_pretrained(pruned_dir)

        model_args = DiscreteDiffusionModelArguments(
            pretrained=str(pruned_dir),
            tokenizer_type="pruned",
            audio_fusion_strategy="prefix",
            pretrained_audio_encoder=False,
            use_modality_embedding=True,
            use_train_buffer=True,
        )
        model_args.dataset_type = "vi2en_mmbert"
        model_args.audio_encoder_name = "UsefulSensors/moonshine-streaming-medium"

        dd_model, loaded_tok = load_model_tokenizer(model_args, do_train=False)
        assert isinstance(loaded_tok, PrunedTokenizer)
        assert "<vi_en>" in loaded_tok.get_vocab()
        assert "<vi_zh>" not in loaded_tok.get_vocab()
        assert "<vi_ko>" not in loaded_tok.get_vocab()
        assert "<rpad_0>" not in loaded_tok.get_vocab()

        bin_dir = tmp_path / "bin_ckpt"
        bin_dir.mkdir()
        torch.save(dd_model.state_dict(), bin_dir / "pytorch_model.bin")
        dd_model_reloaded = load_ckpt(dd_model, str(bin_dir), do_train=False)
        assert dd_model_reloaded is dd_model


def test_count_vi_syllables_and_stats():
    """Verify Vietnamese syllable counting (NFC, lowercase, punctuation removal) and stats."""
    import importlib.util
    from pathlib import Path

    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "data-preprocess"
        / "build_vi2en_mmbert_dataset.py"
    )
    spec = importlib.util.spec_from_file_location(
        "build_vi2en_mmbert_dataset", script_path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # NFD vs NFC should yield identical syllable count
    nfd_text = "Xin cha\u0300o, th\u00ea\u0301 gi\u01a1\u0301i! (2026) — Vi\u1ec7t Nam."
    assert mod.count_vi_syllables(nfd_text) == 7
    assert mod.count_vi_syllables("   ...   ") == 0
    assert mod.count_vi_syllables("") == 0

    stats = mod.compute_corpus_stats([4, 6, 8, 10], [3, 5, 7, 9])
    assert stats["num_samples"] == 4
    assert stats["en_token_count"]["mean"] == 7.0
    assert stats["en_token_count"]["max"] == 10
    assert abs(stats["pearson_r"] - 1.0) < 1e-6


def test_build_vi2en_shard_range_and_resume(tmp_path):
    """Verify shard range slicing and dry-run resumable execution of build_dataset."""
    import importlib.util
    from pathlib import Path

    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "data-preprocess"
        / "build_vi2en_mmbert_dataset.py"
    )
    spec = importlib.util.spec_from_file_location(
        "build_vi2en_mmbert_dataset", script_path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    shards = [f"data/shard_{i:05d}.parquet" for i in range(6)]
    assert mod.select_shard_slice(shards, shard_start=2, shard_end=5) == [
        "data/shard_00002.parquet",
        "data/shard_00003.parquet",
        "data/shard_00004.parquet",
    ]
    assert mod.select_shard_slice(shards, shard_start=1, shard_end=5, max_shards=2) == [
        "data/shard_00001.parquet",
        "data/shard_00002.parquet",
    ]

    tok = _make_pruned_tokenizer()
    src_dir = tmp_path / "src_shards"
    src_dir.mkdir()
    emb = np.ones((3, 768), dtype=np.float16).tobytes()
    src_shard_path = src_dir / "shard_00001.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "embed_file": "s1.npy",
                    "embedding_bytes": emb,
                    "shape": [3, 768],
                },
                {
                    "embed_file": "s2.npy",
                    "embedding_bytes": emb,
                    "shape": [3, 768],
                },
            ]
        ),
        src_shard_path,
    )

    out_dir = tmp_path / "out_ds"
    train_map = {"s1.wav": ("xin chào", "hello world")}
    val_map = {"s2.wav": ("tốt lắm", "good morning")}

    with (
        patch.object(mod.PrunedTokenizer, "from_pretrained", return_value=tok),
        patch.object(mod, "build_text_lookup", return_value=(train_map, val_map)),
        patch.object(
            mod,
            "list_repo_files",
            return_value=["data/shard_00000.parquet", "data/shard_00001.parquet"],
        ),
        patch.object(mod, "hf_hub_download", return_value=str(src_shard_path)),
    ):
        summary = mod.build_dataset(
            shard_start=1,
            shard_end=2,
            resume=True,
            dry_run=True,
            local_output_dir=str(out_dir),
            hf_token="dummy",
        )
        assert summary["shards_processed_this_run"] == 1
        assert summary["train_samples_this_run"] == 1
        assert summary["validation_samples_this_run"] == 1
        assert (out_dir / "data" / "train" / "shard_00001.parquet").is_file()
        assert (out_dir / "data" / "validation" / "val_shard_00001.parquet").is_file()

        # Calling again with resume=True skips already built local shard
        summary_resumed = mod.build_dataset(
            shard_start=1,
            shard_end=2,
            resume=True,
            dry_run=True,
            local_output_dir=str(out_dir),
            hf_token="dummy",
        )
        assert summary_resumed["shards_processed_this_run"] == 0
