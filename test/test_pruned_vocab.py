"""Unit tests for vocabulary pruning, PrunedTokenizer, and ModernBERT logit parity."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from transformers import (
    AutoModelForMaskedLM,
    ModernBertConfig,
    ModernBertForMaskedLM,
    PreTrainedTokenizerFast,
)

from model.pruned_tokenizer import DEFAULT_TASK_TOKEN, PrunedTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CACHE_PATH = PROJECT_ROOT / "test" / "test_data" / "vietspeech_val_sample.json"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "mmbert-small-vien"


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


def _prune_tiny_modernbert(
    orig_model: ModernBertForMaskedLM,
    kept_old_ids: list[int],
    pad_token_id: int,
    pruned_tokenizer: PrunedTokenizer,
) -> ModernBertForMaskedLM:
    """Slice a ModernBertForMaskedLM to kept_old_ids plus <vi_en> mean row."""
    config = ModernBertConfig(**orig_model.config.to_dict())
    pruned_model = ModernBertForMaskedLM(config)
    pruned_model.load_state_dict(orig_model.state_dict())
    pruned_model.eval()

    old_weight = pruned_model.get_input_embeddings().weight.detach()
    kept_idx = torch.tensor(kept_old_ids, dtype=torch.long)
    kept_rows = old_weight[kept_idx]
    vi_en_row = kept_rows.mean(dim=0, keepdim=True)
    new_weight = torch.cat([kept_rows, vi_en_row], dim=0)
    new_vocab_size = new_weight.size(0)

    new_emb = nn.Embedding(
        new_vocab_size,
        old_weight.size(1),
        padding_idx=pad_token_id,
        dtype=old_weight.dtype,
    )
    with torch.no_grad():
        new_emb.weight.copy_(new_weight)
    pruned_model.set_input_embeddings(new_emb)

    old_decoder = pruned_model.get_output_embeddings()
    new_decoder = nn.Linear(
        old_decoder.in_features,
        new_vocab_size,
        bias=old_decoder.bias is not None,
        dtype=old_decoder.weight.dtype,
    )
    if old_decoder.bias is not None:
        old_bias = old_decoder.bias.detach()
        new_bias = torch.cat(
            [old_bias[kept_idx], torch.zeros(1, dtype=old_bias.dtype)], dim=0
        )
        with torch.no_grad():
            new_decoder.bias.copy_(new_bias)
    pruned_model.set_output_embeddings(new_decoder)
    if pruned_model.config.tie_word_embeddings:
        pruned_model.tie_weights()

    pruned_model.config.vocab_size = new_vocab_size
    pruned_model.config.pad_token_id = pruned_tokenizer.pad_token_id
    pruned_model.config.unk_token_id = pruned_tokenizer.unk_token_id
    pruned_model.config.mask_token_id = pruned_tokenizer.mask_token_id
    pruned_model.config.bos_token_id = pruned_tokenizer.bos_token_id
    pruned_model.config.eos_token_id = pruned_tokenizer.eos_token_id
    return pruned_model


class TestPrunedVocab(unittest.TestCase):
    """Test suite for PrunedTokenizer and pruned ModernBERT weights."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load cached VietSpeech validation sample for offline round-trip tests."""
        with open(SAMPLE_CACHE_PATH, encoding="utf-8") as f:
            sample_data = json.load(f)
        cls.vi_samples: list[str] = sample_data["vietnamese"]
        cls.en_samples: list[str] = sample_data["english"]
        cls.all_samples: list[str] = cls.vi_samples + cls.en_samples

        words = sorted({tok for text in cls.all_samples for tok in text.split()})
        cls.base_tokenizer = _build_synthetic_tokenizer(words)
        # Keep special tokens (0..6), byte tokens (7..10), and sample words, drop <unused_pruned_*>.
        cls.kept_old_ids = [
            idx
            for tok, idx in sorted(
                cls.base_tokenizer.get_vocab().items(), key=lambda x: x[1]
            )
            if not tok.startswith("<unused_pruned_")
        ]
        cls.pruned_tokenizer = PrunedTokenizer(
            base_tokenizer=_build_synthetic_tokenizer(words),
            kept_old_ids=cls.kept_old_ids,
            added_special_tokens=[DEFAULT_TASK_TOKEN],
        )

    def test_round_trip_cached_validation_sample(self) -> None:
        """Verify encode -> decode round trip on the cached VietSpeech validation sample."""
        for sentence in self.all_samples:
            ids = self.pruned_tokenizer.encode(sentence, add_special_tokens=True)
            decoded = self.pruned_tokenizer.decode(ids, skip_special_tokens=True)
            self.assertEqual(decoded, sentence)

        if ARTIFACTS_DIR.is_dir():
            real_tok = PrunedTokenizer.from_pretrained(str(ARTIFACTS_DIR))
            for sentence in self.all_samples:
                ids = real_tok.encode(sentence, add_special_tokens=True)
                self.assertNotIn(real_tok.unk_token_id, ids)
                decoded = real_tok.decode(ids, skip_special_tokens=True)
                self.assertEqual(decoded.strip(), sentence)

    def test_special_tokens_preserve_ids_and_not_unk(self) -> None:
        """Verify special tokens keep non-unk IDs and <vi_en> is registered."""
        tok = self.pruned_tokenizer
        non_unk_special_ids = [
            tok.pad_token_id,
            tok.mask_token_id,
            tok.bos_token_id,
            tok.eos_token_id,
        ]
        for special_id in non_unk_special_ids:
            self.assertIsNotNone(special_id)
            self.assertNotEqual(special_id, tok.unk_token_id)
            self.assertIn(special_id, tok.all_special_ids)

        self.assertIn(DEFAULT_TASK_TOKEN, tok.additional_special_tokens)
        vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
        self.assertNotEqual(vi_en_id, tok.unk_token_id)
        self.assertEqual(vi_en_id, len(tok) - 1)
        self.assertIn(vi_en_id, tok.all_special_ids)

        # Pruned-away token must map to unk_token_id.
        self.assertEqual(
            tok.convert_tokens_to_ids("<unused_pruned_0>"), tok.unk_token_id
        )

    def test_logit_equality_and_weight_tying(self) -> None:
        """Verify pruned model logits match gathered original logits within 1e-4."""
        torch.manual_seed(42)
        orig_vocab_size = len(self.base_tokenizer)
        config = ModernBertConfig(
            vocab_size=orig_vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            pad_token_id=self.base_tokenizer.pad_token_id,
            bos_token_id=self.base_tokenizer.bos_token_id,
            eos_token_id=self.base_tokenizer.eos_token_id,
            tie_word_embeddings=True,
        )
        orig_model = ModernBertForMaskedLM(config).eval()
        pruned_model = _prune_tiny_modernbert(
            orig_model,
            self.kept_old_ids,
            self.pruned_tokenizer.pad_token_id,
            self.pruned_tokenizer,
        )

        # Verify weight tying and <vi_en> mean-row initialization.
        self.assertIs(
            pruned_model.get_input_embeddings().weight,
            pruned_model.get_output_embeddings().weight,
        )
        expected_vi_en = (
            orig_model.get_input_embeddings()
            .weight.detach()[torch.tensor(self.kept_old_ids, dtype=torch.long)]
            .mean(dim=0)
        )
        actual_vi_en = pruned_model.get_input_embeddings().weight.detach()[-1]
        self.assertTrue(torch.allclose(actual_vi_en, expected_vi_en, atol=1e-6))

        sample_sentence = self.en_samples[0]
        orig_inputs = self.base_tokenizer(sample_sentence, return_tensors="pt")
        pruned_inputs = self.pruned_tokenizer(sample_sentence, return_tensors="pt")
        with torch.no_grad():
            orig_logits = orig_model(**orig_inputs).logits
            pruned_logits = pruned_model(**pruned_inputs).logits

        kept_idx = torch.tensor(self.kept_old_ids, dtype=torch.long)
        gathered_orig = orig_logits[:, :, kept_idx]
        pruned_kept = pruned_logits[:, :, : len(self.kept_old_ids)]
        max_diff = float((gathered_orig - pruned_kept).abs().max().item())
        self.assertLessEqual(max_diff, 1e-4)

        if ARTIFACTS_DIR.is_dir():
            try:
                real_orig = AutoModelForMaskedLM.from_pretrained(
                    "jhu-clsp/mmBERT-small", local_files_only=True
                ).eval()
                from transformers import AutoTokenizer

                real_orig_tok = AutoTokenizer.from_pretrained(
                    "jhu-clsp/mmBERT-small", local_files_only=True
                )
            except OSError:
                return

            real_pruned = AutoModelForMaskedLM.from_pretrained(
                str(ARTIFACTS_DIR)
            ).eval()
            real_pruned_tok = PrunedTokenizer.from_pretrained(str(ARTIFACTS_DIR))
            text = "Xin chào, today is a good day."
            with torch.no_grad():
                r_orig_logits = real_orig(
                    **real_orig_tok(text, return_tensors="pt")
                ).logits
                r_pruned_logits = real_pruned(
                    **real_pruned_tok(text, return_tensors="pt")
                ).logits
            r_kept = torch.tensor(real_pruned_tok.kept_old_ids, dtype=torch.long)
            r_diff = float(
                (
                    r_orig_logits[:, :, r_kept]
                    - r_pruned_logits[:, :, : len(real_pruned_tok.kept_old_ids)]
                )
                .abs()
                .max()
                .item()
            )
            self.assertLessEqual(r_diff, 1e-4)

    def test_save_and_load_round_trip_and_hf_api(self) -> None:
        """Verify save_pretrained/from_pretrained and HF tokenizer call semantics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.pruned_tokenizer.save_pretrained(tmpdir)
            self.assertTrue((Path(tmpdir) / "vocab_map.json").is_file())
            reloaded = PrunedTokenizer.from_pretrained(tmpdir)

        self.assertEqual(len(reloaded), len(self.pruned_tokenizer))
        self.assertEqual(reloaded.get_vocab(), self.pruned_tokenizer.get_vocab())
        self.assertEqual(
            reloaded.additional_special_tokens,
            self.pruned_tokenizer.additional_special_tokens,
        )
        self.assertEqual(
            reloaded.convert_tokens_to_ids([DEFAULT_TASK_TOKEN, "<bos>"]),
            self.pruned_tokenizer.convert_tokens_to_ids([DEFAULT_TASK_TOKEN, "<bos>"]),
        )

        batch = reloaded(
            [self.vi_samples[0], self.en_samples[0]],
            padding=True,
            truncation=True,
            max_length=8,
            return_tensors="pt",
        )
        self.assertEqual(batch["input_ids"].shape, (2, 8))
        self.assertEqual(batch["attention_mask"].shape, (2, 8))

        single = reloaded(self.en_samples[0], return_tensors="pt")
        self.assertEqual(single["input_ids"].ndim, 2)
        self.assertEqual(single["input_ids"].shape[0], 1)

        decoded_batch = reloaded.batch_decode(
            batch["input_ids"], skip_special_tokens=True
        )
        self.assertEqual(len(decoded_batch), 2)

        reloaded.model_max_length = 64
        self.assertEqual(reloaded.model_max_length, 64)


if __name__ == "__main__":
    unittest.main()
