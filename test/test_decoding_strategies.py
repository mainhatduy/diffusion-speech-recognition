"""Unit tests for modular discrete-diffusion decoding strategies."""

from __future__ import annotations

import json
import math
import tempfile
from unittest.mock import patch

import torch
from torch import nn
from transformers import ModernBertConfig, PreTrainedTokenizerFast

from model.configuration_dlm import DiscreteDiffusionConfig
from model.modeling_dlm import (
    DiscreteDiffusionModel,
    build_window_rep_exempt_ids,
    decoder_out_t,
)
from model.pruned_tokenizer import DEFAULT_TASK_TOKEN, PrunedTokenizer


class _TinyAudioConfig:
    """Minimal audio encoder config."""

    def __init__(self, hidden_size: int = 16) -> None:
        self.hidden_size = hidden_size

    def to_dict(self) -> dict[str, int]:
        return {"hidden_size": self.hidden_size}


class _TinyAudioEncoder(nn.Module):
    """Minimal offline audio encoder."""

    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = _TinyAudioConfig(hidden_size=hidden_size)
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None):
        class _Out:
            last_hidden_state = torch.zeros(x.size(0), 2, 16, device=x.device)

        return _Out()


class _TinyMoonshineModel:
    """Mock Moonshine wrapper exposing ``encoder``."""

    def __init__(self) -> None:
        self.encoder = _TinyAudioEncoder(hidden_size=16)


def _build_pruned_tokenizer() -> PrunedTokenizer:
    """Build an offline PrunedTokenizer with common English words and ``<vi_en>``."""
    words = ["the", "cat", "sat", "and", "ran", ",", "."]
    special_tokens = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"]
    vocab = {tok: idx for idx, tok in enumerate(special_tokens)}
    for w in words:
        vocab[w] = len(vocab)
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
        idx for _, idx in sorted(base_tok.get_vocab().items(), key=lambda x: x[1])
    ]
    return PrunedTokenizer(
        base_tokenizer=base_tok,
        kept_old_ids=kept_old_ids,
        added_special_tokens=[DEFAULT_TASK_TOKEN],
    )


def _make_model(tok: PrunedTokenizer) -> DiscreteDiffusionModel:
    """Instantiate a tiny ModernBERT DiscreteDiffusionModel."""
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
        max_position_embeddings=64,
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
        argmax_decoding=True,
        mask_token_id=tok.mask_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    with patch(
        "transformers.MoonshineStreamingModel",
        side_effect=lambda *a, **kw: _TinyMoonshineModel(),
    ):
        return DiscreteDiffusionModel(cfg).eval()


def _make_decoder_state(
    tok: PrunedTokenizer,
    content_tokens: list[int],
    *,
    pad_tail: int = 1,
    max_step: int = 4,
    step: int = 0,
) -> tuple[decoder_out_t, torch.Tensor]:
    """Build a synthetic canvas with ``[<vi_en>, BOS]`` prefix and trailing PAD."""
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    prefix = [vi_en_id, tok.bos_token_id]
    seq = prefix + content_tokens + [tok.pad_token_id] * pad_tail
    canvas = torch.tensor([seq], dtype=torch.long)
    partial_mask = torch.zeros_like(canvas, dtype=torch.bool)
    partial_mask[0, :2] = True
    non_fixed = (
        canvas.ne(tok.pad_token_id)
        & canvas.ne(tok.bos_token_id)
        & canvas.ne(tok.eos_token_id)
        & ~partial_mask
    )
    state = decoder_out_t(
        output_tokens=canvas,
        output_scores=torch.zeros_like(canvas, dtype=torch.float32),
        output_masks=canvas.eq(tok.mask_token_id),
        non_fixed_sym_masks=non_fixed,
        attn=None,
        step=step,
        max_step=max_step,
        history=None,
    )
    return state, partial_mask


def test_confidence_criteria_margin_and_neg_entropy():
    """Verify margin and neg_entropy rank peaked distributions above ambiguous ones."""
    tok = _build_pruned_tokenizer()
    model = _make_model(tok)
    vocab_size = len(tok)

    # Position 0: top1=0.60, top2=0.39 (small margin=0.21, higher entropy)
    # Position 1: top1=0.58, top2=0.05 (larger margin=0.53, lower entropy than flat tail? test explicit probs)
    probs = torch.full((1, 2, vocab_size), 1e-4)
    probs[0, 0, 5] = 0.60
    probs[0, 0, 6] = 0.39
    probs[0, 1, 5] = 0.58
    probs[0, 1, 6] = 0.05
    probs[0, 1, 7] = 0.36
    probs = probs / probs.sum(dim=-1, keepdim=True)
    logits = probs.log()
    log_probs = torch.log_softmax(logits, dim=-1)
    cur_scores = log_probs.max(dim=-1).values

    # Under raw log_prob, position 0 > position 1.
    assert cur_scores[0, 0] > cur_scores[0, 1]

    # Under margin, position 1 (0.58 - 0.36 = 0.22) vs position 0 (0.60 - 0.39 = 0.21) -> pos 1 > pos 0.
    margin_scores = model._compute_confidence_scores(
        logits, log_probs, cur_scores, "margin"
    )
    assert margin_scores[0, 1] > margin_scores[0, 0]

    # Compare a peaked distribution against a near-uniform distribution for neg_entropy.
    peaked_vs_flat = torch.zeros(1, 2, vocab_size)
    peaked_vs_flat[0, 0, 5] = 10.0  # very confident
    peaked_vs_flat[0, 1] = 0.0  # uniform
    lp = torch.log_softmax(peaked_vs_flat, dim=-1)
    neg_ent = model._compute_confidence_scores(
        peaked_vs_flat, lp, lp.max(dim=-1).values, "neg_entropy"
    )
    assert neg_ent[0, 0] > neg_ent[0, 1]


def test_dedup_adjacent_and_repetition_penalties_eliminate_collisions():
    """Verify dedup_adjacent and adjacent_rep_penalty fix synthetic adjacent duplicates."""
    tok = _build_pruned_tokenizer()
    model = _make_model(tok)
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    and_id = tok.convert_tokens_to_ids("and")
    ran_id = tok.convert_tokens_to_ids("ran")
    cat_id = tok.convert_tokens_to_ids("cat")
    sat_id = tok.convert_tokens_to_ids("sat")

    # 1. Intermediate step: colliding ("and", "and") remasks the lower-confidence slot.
    state, partial_mask = _make_decoder_state(
        tok,
        [cat_id, tok.mask_token_id, tok.mask_token_id, ran_id],
        pad_tail=1,
        max_step=4,
        step=1,
    )
    vocab_size = len(tok)

    def _colliding_logits(*args, **kwargs):
        out = torch.full((1, state.output_tokens.size(1), vocab_size), -10.0)
        # Slots 2..5 are content: slot 2='cat', slot 3='and', slot 4='and', slot 5='ran'
        out[0, 2, cat_id] = 5.0
        out[0, 3, and_id] = 4.0
        out[0, 3, sat_id] = 2.0
        out[0, 4, and_id] = 3.0
        out[0, 4, sat_id] = 2.8
        out[0, 5, ran_id] = 5.0
        return out

    with patch.object(model, "forward", side_effect=_colliding_logits):
        # Intermediate step (step=1 -> cur_step=2 < max_step=4) with dedup_adjacent=True.
        mid = model.denoise_step(
            state,
            partial_mask,
            strategy="reparam-uncond-deterministic-cosine",
            dedup_adjacent=True,
        )
        # Prefix [<vi_en>, BOS] and trailing PAD must remain untouched.
        assert mid.output_tokens[0, :2].tolist() == [vi_en_id, tok.bos_token_id]
        assert mid.output_tokens[0, -1].item() == tok.pad_token_id

        # Final step (step=3 -> cur_step=4 == max_step=4): slot 3 & 4 both predict 'and'
        # without penalties; dedup_adjacent replaces lower-confidence slot 4 with 'sat'.
        final_state, final_partial = _make_decoder_state(
            tok,
            [cat_id, tok.mask_token_id, tok.mask_token_id, ran_id],
            pad_tail=1,
            max_step=4,
            step=3,
        )
        final_out = model.denoise_step(
            final_state,
            final_partial,
            strategy="reparam-uncond-deterministic-cosine",
            dedup_adjacent=True,
            dedup_prob_gap=0.5,
        )
        assert final_out.output_tokens[0, :2].tolist() == [vi_en_id, tok.bos_token_id]
        assert final_out.output_tokens[0, -1].item() == tok.pad_token_id
        assert final_out.output_tokens[0, 3].item() == and_id
        assert final_out.output_tokens[0, 4].item() == sat_id

    # 2. Adjacent repetition penalty directly suppresses neighbor token when unmasked.
    rep_state, rep_partial = _make_decoder_state(
        tok, [cat_id, and_id, tok.mask_token_id, ran_id], pad_tail=1, max_step=4, step=3
    )

    def _close_logits(*args, **kwargs):
        out = torch.full((1, rep_state.output_tokens.size(1), vocab_size), -10.0)
        out[0, 2, cat_id] = 5.0
        out[0, 3, and_id] = 5.0
        out[0, 4, and_id] = 2.0  # slight winner without penalty
        out[0, 4, sat_id] = 1.9  # close second
        out[0, 5, ran_id] = 5.0
        return out

    with patch.object(model, "forward", side_effect=_close_logits):
        penalized_out = model.denoise_step(
            rep_state,
            rep_partial,
            strategy="reparam-uncond-deterministic-cosine",
            adjacent_rep_penalty=1.5,
        )
        assert penalized_out.output_tokens[0, 4].item() == sat_id


def test_ngram_rep_penalty_and_remask_and_polish_pass():
    """Verify ngram_rep_penalty, remask_ratio, and polish_decode_state preserve invariants."""
    tok = _build_pruned_tokenizer()
    model = _make_model(tok)
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    the_id = tok.convert_tokens_to_ids("the")
    cat_id = tok.convert_tokens_to_ids("cat")
    sat_id = tok.convert_tokens_to_ids("sat")
    ran_id = tok.convert_tokens_to_ids("ran")
    vocab_size = len(tok)

    # Sequence has ("the", "cat") at slots 2, 3 and ("the", MASK) at slots 4, 5.
    state, partial_mask = _make_decoder_state(
        tok, [the_id, cat_id, the_id, tok.mask_token_id], pad_tail=1, max_step=4, step=3
    )

    def _bigram_logits(*args, **kwargs):
        out = torch.full((1, state.output_tokens.size(1), vocab_size), -10.0)
        out[0, 2, the_id] = 5.0
        out[0, 3, cat_id] = 5.0
        out[0, 4, the_id] = 5.0
        out[0, 5, cat_id] = 2.2  # repeats "the cat" unless penalized
        out[0, 5, sat_id] = 2.0
        return out

    with patch.object(model, "forward", side_effect=_bigram_logits):
        out = model.denoise_step(
            state,
            partial_mask,
            strategy="reparam-uncond-deterministic-cosine",
            ngram_rep_penalty=1.5,
            ngram_size=2,
        )
        assert out.output_tokens[0, 5].item() == sat_id

    # Verify remask_ratio re-masks low-confidence unmasked slots at intermediate steps.
    mid_state, mid_partial = _make_decoder_state(
        tok, [the_id, cat_id, sat_id, ran_id], pad_tail=1, max_step=4, step=1
    )
    # Mark all content tokens as unmasked initially.
    mid_state = mid_state._replace(output_masks=torch.zeros_like(mid_partial))

    def _low_conf_logits(*args, **kwargs):
        out = torch.full((1, mid_state.output_tokens.size(1), vocab_size), -10.0)
        out[0, 2, the_id] = 6.0
        out[0, 3, cat_id] = 6.0
        out[0, 4, sat_id] = 0.1  # lowest confidence -> remasked
        out[0, 5, ran_id] = 6.0
        return out

    with patch.object(model, "forward", side_effect=_low_conf_logits):
        remasked = model.denoise_step(
            mid_state,
            mid_partial,
            strategy="reparam-cond-deterministic-cosine",
            remask_ratio=0.25,
        )
        assert remasked.output_tokens[0, 4].item() == tok.mask_token_id
        assert remasked.output_masks[0, 4].item() is True
        assert remasked.output_tokens[0, :2].tolist() == [vi_en_id, tok.bos_token_id]
        assert remasked.output_tokens[0, -1].item() == tok.pad_token_id

    # Verify polish_decode_state replaces a low-confidence token using bidirectional context.
    bad_state, bad_partial = _make_decoder_state(
        tok, [the_id, sat_id, sat_id, ran_id], pad_tail=1, max_step=4, step=4
    )
    bad_state = bad_state._replace(output_masks=torch.zeros_like(bad_partial))

    def _polish_logits(tokens, *args, **kwargs):
        out = torch.full((1, tokens.size(1), vocab_size), -10.0)
        out[0, 2, the_id] = 6.0
        out[0, 3, cat_id] = 6.0  # current token is sat_id -> low logprob!
        out[0, 3, sat_id] = -2.0
        out[0, 4, sat_id] = 6.0
        out[0, 5, ran_id] = 6.0
        return out

    with patch.object(model, "forward", side_effect=_polish_logits):
        polished = model.polish_decode_state(
            bad_state,
            bad_partial,
            polish_steps=1,
            polish_ratio=0.25,
            dedup_adjacent=True,
        )
        assert polished.output_tokens[0, 3].item() == cat_id
        assert polished.output_tokens[0, :2].tolist() == [vi_en_id, tok.bos_token_id]
        assert polished.output_tokens[0, -1].item() == tok.pad_token_id


def test_sampling_and_temperature_annealing():
    """Verify argmax_decoding=False + temperature_annealing transitions cleanly."""
    tok = _build_pruned_tokenizer()
    model = _make_model(tok)
    state, partial_mask = _make_decoder_state(
        tok, [tok.mask_token_id, tok.mask_token_id], pad_tail=1, max_step=4, step=3
    )
    use_argmax, eff_temp = model._resolve_argmax_and_temperature(
        temperature=0.5,
        argmax_decoding=False,
        temperature_annealing=True,
        prev_step=3,
        max_step=4,
    )
    assert use_argmax is True
    assert eff_temp == 0.0

    # Non-final step with argmax_decoding=False and temperature > 0 keeps sampling active.
    use_argmax_mid, eff_temp_mid = model._resolve_argmax_and_temperature(
        temperature=0.6,
        argmax_decoding=False,
        temperature_annealing=True,
        prev_step=0,
        max_step=4,
    )
    assert use_argmax_mid is False
    assert math.isclose(eff_temp_mid, 0.6)

    out = model.denoise_step(
        state,
        partial_mask,
        temperature=0.5,
        argmax_decoding=False,
        temperature_annealing=True,
        confidence_criterion="margin",
    )
    assert out.output_tokens[0, -1].item() == tok.pad_token_id


def test_window_rep_penalty_targets_non_stopwords_and_preserves_prefix():
    """Verify window_rep_penalty suppresses nearby content repeats but spares stopwords/prefix."""
    tok = _build_pruned_tokenizer()
    model = _make_model(tok)
    vi_en_id = tok.convert_tokens_to_ids(DEFAULT_TASK_TOKEN)
    the_id = tok.convert_tokens_to_ids("the")
    cat_id = tok.convert_tokens_to_ids("cat")
    sat_id = tok.convert_tokens_to_ids("sat")
    comma_id = tok.convert_tokens_to_ids(",")

    exempt_ids = build_window_rep_exempt_ids(tok)
    assert the_id in exempt_ids
    assert comma_id in exempt_ids
    assert cat_id not in exempt_ids
    assert vi_en_id in exempt_ids

    # Canvas: [<vi_en>, <bos>, cat, ,, MASK, <pad>] — comma separates cat from MASK.
    state, partial_mask = _make_decoder_state(
        tok, [cat_id, comma_id, tok.mask_token_id], pad_tail=1, max_step=4, step=3
    )
    vocab_size = len(tok)

    def _comma_list_logits(*args, **kwargs):
        out = torch.full((1, state.output_tokens.size(1), vocab_size), -10.0)
        out[0, 2, cat_id] = 5.0
        out[0, 3, comma_id] = 5.0
        out[0, 4, cat_id] = 2.4  # would repeat "cat, cat" unless window-penalized
        out[0, 4, sat_id] = 2.0
        return out

    with patch.object(model, "forward", side_effect=_comma_list_logits):
        # Without window penalty, cat wins at slot 4 (not adjacent due to comma).
        unpen = model.denoise_step(
            _make_decoder_state(
                tok,
                [cat_id, comma_id, tok.mask_token_id],
                pad_tail=1,
                max_step=4,
                step=3,
            )[0],
            partial_mask,
            strategy="reparam-uncond-deterministic-cosine",
            adjacent_rep_penalty=1.5,
            window_rep_penalty=1.0,
        )
        assert unpen.output_tokens[0, 4].item() == cat_id

        # With window_rep_penalty=1.5 and rep_window_size=4, sat beats repeated cat.
        pen = model.denoise_step(
            _make_decoder_state(
                tok,
                [cat_id, comma_id, tok.mask_token_id],
                pad_tail=1,
                max_step=4,
                step=3,
            )[0],
            partial_mask,
            strategy="reparam-uncond-deterministic-cosine",
            window_rep_penalty=1.5,
            rep_window_size=4,
            window_rep_exempt_ids=exempt_ids,
        )
        assert pen.output_tokens[0, 4].item() == sat_id
        assert pen.output_tokens[0, :2].tolist() == [vi_en_id, tok.bos_token_id]
        assert pen.output_tokens[0, -1].item() == tok.pad_token_id

    # Stopwords inside the window remain unpenalized when exempt_ids is supplied.
    sw_state, sw_partial = _make_decoder_state(
        tok, [the_id, comma_id, tok.mask_token_id], pad_tail=1, max_step=4, step=3
    )

    def _stopword_logits(*args, **kwargs):
        out = torch.full((1, sw_state.output_tokens.size(1), vocab_size), -10.0)
        out[0, 2, the_id] = 5.0
        out[0, 3, comma_id] = 5.0
        out[0, 4, the_id] = 2.4
        out[0, 4, sat_id] = 2.0
        return out

    with patch.object(model, "forward", side_effect=_stopword_logits):
        sw_out = model.denoise_step(
            sw_state,
            sw_partial,
            strategy="reparam-uncond-deterministic-cosine",
            window_rep_penalty=2.0,
            rep_window_size=4,
            window_rep_exempt_ids=exempt_ids,
        )
        assert sw_out.output_tokens[0, 4].item() == the_id
