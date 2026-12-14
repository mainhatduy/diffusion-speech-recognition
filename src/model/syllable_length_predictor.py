"""Vietnamese syllable-count conditioned length predictor for speech translation.

Predicts Vietnamese syllable counts from projected audio embeddings and uses the
predicted (or teacher-forced) syllable count together with pooled audio and
log-duration features to predict the target English token count.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_BUFFER_RATIO_GRID: tuple[float, ...] = tuple(
    round(0.05 * idx, 2) for idx in range(11)
)
DEFAULT_BUFFER_MIN_GRID: tuple[int, ...] = tuple(range(9))


def compute_canvas_length(
    pred_en_len: int,
    infer_buffer_ratio: float = 0.1,
    infer_buffer_min: int = 2,
    max_target_len: int = 128,
) -> int:
    """Compute buffered diffusion canvas length clipped to ``max_target_len``.

    Applies ``ceil(pred_en_len * (1 + infer_buffer_ratio)) + infer_buffer_min``
    and clips to ``[1, max_target_len]``.

    Args:
        pred_en_len: Predicted English content token count.
        infer_buffer_ratio: Multiplicative safety buffer ratio.
        infer_buffer_min: Additive minimum buffer slots (covers EOS + spare).
        max_target_len: Maximum allowed target canvas length.

    Returns:
        Clipped canvas length (number of MASK slots after prefix).

    Raises:
        ValueError: If ``max_target_len < 1``.
    """
    if max_target_len < 1:
        raise ValueError(f"max_target_len must be >= 1, got {max_target_len}")
    clamped_pred = max(0, int(pred_en_len))
    raw_len = math.ceil(clamped_pred * (1.0 + float(infer_buffer_ratio))) + int(
        infer_buffer_min
    )
    return max(1, min(int(max_target_len), raw_len))


def _evaluate_buffer_pair(
    pred_arr: np.ndarray,
    true_arr: np.ndarray,
    ratio: float,
    buf_min: int,
    max_target_len: int,
) -> tuple[float, float]:
    """Compute coverage rate and mean wasted slots for one ``(ratio, buf_min)`` pair."""
    clamped_pred = np.maximum(0, pred_arr)
    canvas = np.array(
        [
            compute_canvas_length(
                int(p),
                infer_buffer_ratio=ratio,
                infer_buffer_min=buf_min,
                max_target_len=max_target_len,
            )
            for p in clamped_pred
        ],
        dtype=np.int64,
    )
    required = true_arr + 1
    coverage = float(np.mean(canvas >= required))
    mean_wasted = float(np.mean(canvas - required))
    return coverage, mean_wasted


def calibrate_inference_buffer(
    pred_en_lens: Sequence[int] | np.ndarray | torch.Tensor,
    true_en_lens: Sequence[int] | np.ndarray | torch.Tensor,
    coverage_target: float = 0.97,
    max_target_len: int = 128,
    ratio_grid: Sequence[float] | None = None,
    min_grid: Sequence[int] | None = None,
    default_pair: tuple[float, int] = (0.1, 2),
) -> dict[str, Any]:
    """Find the smallest-waste buffer reaching ``coverage_target`` on dev predictions.

    Searches over ``ratio_grid`` (default ``0.00..0.50`` step ``0.05``) and
    ``min_grid`` (default ``0..8``), where ``canvas_len >= en_token_count + 1``
    counts as covered (including EOS). Among pairs meeting ``coverage >=
    coverage_target``, selects the pair with minimum mean wasted slots
    (``mean(canvas_len - (en_token_count + 1))``). If no pair meets the target,
    selects the pair with highest coverage and breaks ties by lowest mean waste.

    Args:
        pred_en_lens: Predicted English content token lengths ``[N]``.
        true_en_lens: Ground-truth English content token lengths ``[N]``.
        coverage_target: Minimum required fraction of covered samples in ``[0, 1]``.
        max_target_len: Maximum allowed canvas length for clipping.
        ratio_grid: Multiplicative buffer ratio candidates.
        min_grid: Additive minimum buffer slot candidates.
        default_pair: Reference ``(infer_buffer_ratio, infer_buffer_min)`` pair.

    Returns:
        Dictionary containing chosen and default buffer parameters, coverage
        rates, mean wasted slots, ``coverage_target``, ``target_reached``, and
        ``num_samples``.

    Raises:
        ValueError: If inputs are empty, differ in length, or ``coverage_target``
            is outside ``[0, 1]``.
    """
    if not (0.0 <= float(coverage_target) <= 1.0):
        raise ValueError(f"coverage_target must be in [0, 1], got {coverage_target!r}.")
    if max_target_len < 1:
        raise ValueError(f"max_target_len must be >= 1, got {max_target_len}")

    pred_arr = np.asarray(
        pred_en_lens.detach().cpu().tolist()
        if isinstance(pred_en_lens, torch.Tensor)
        else pred_en_lens,
        dtype=np.int64,
    ).reshape(-1)
    true_arr = np.asarray(
        true_en_lens.detach().cpu().tolist()
        if isinstance(true_en_lens, torch.Tensor)
        else true_en_lens,
        dtype=np.int64,
    ).reshape(-1)

    if pred_arr.size == 0 or pred_arr.size != true_arr.size:
        raise ValueError(
            f"pred_en_lens (N={pred_arr.size}) and true_en_lens (N={true_arr.size}) "
            "must be non-empty and equal in length."
        )

    ratios = list(DEFAULT_BUFFER_RATIO_GRID if ratio_grid is None else ratio_grid)
    mins = [int(m) for m in (DEFAULT_BUFFER_MIN_GRID if min_grid is None else min_grid)]
    if not ratios or not mins:
        raise ValueError("ratio_grid and min_grid must be non-empty.")

    feasible: list[tuple[float, float, float, int, float]] = []
    all_candidates: list[tuple[float, float, float, int, float]] = []

    for ratio in ratios:
        r_val = float(ratio)
        for m_val in mins:
            cov, waste = _evaluate_buffer_pair(
                pred_arr, true_arr, r_val, m_val, max_target_len
            )
            if cov + 1e-12 >= float(coverage_target):
                feasible.append((round(waste, 12), -round(cov, 12), r_val, m_val, cov))
            all_candidates.append(
                (-round(cov, 12), round(waste, 12), r_val, m_val, cov)
            )

    if feasible:
        feasible.sort()
        waste_rounded, _, chosen_ratio, chosen_min, chosen_cov = feasible[0]
        chosen_cov, chosen_waste = _evaluate_buffer_pair(
            pred_arr, true_arr, chosen_ratio, chosen_min, max_target_len
        )
        _ = waste_rounded
        target_reached = True
    else:
        all_candidates.sort()
        _, _, chosen_ratio, chosen_min, chosen_cov = all_candidates[0]
        chosen_cov, chosen_waste = _evaluate_buffer_pair(
            pred_arr, true_arr, chosen_ratio, chosen_min, max_target_len
        )
        target_reached = False

    def_ratio = float(default_pair[0])
    def_min = int(default_pair[1])
    def_cov, def_waste = _evaluate_buffer_pair(
        pred_arr, true_arr, def_ratio, def_min, max_target_len
    )

    return {
        "chosen_ratio": float(chosen_ratio),
        "chosen_min": int(chosen_min),
        "chosen_coverage": float(chosen_cov),
        "chosen_mean_wasted_slots": float(chosen_waste),
        "default_ratio": def_ratio,
        "default_min": def_min,
        "default_coverage": float(def_cov),
        "default_mean_wasted_slots": float(def_waste),
        "coverage_target": float(coverage_target),
        "target_reached": target_reached,
        "num_samples": int(true_arr.size),
    }


def resolve_infer_buffer_params(
    model: nn.Module,
    infer_buffer_ratio: float | None = None,
    infer_buffer_min: int | None = None,
) -> tuple[float, int, int]:
    """Resolve ``(infer_buffer_ratio, infer_buffer_min, max_target_len)`` from model configs.

    Explicit arguments take precedence over ``model.args``, which takes
    precedence over ``model.config``, falling back to ``(0.1, 2, 128)``.
    """
    cfg_args = getattr(model, "args", None)
    cfg_conf = getattr(model, "config", None)

    def _pick(name: str, explicit: Any, default: Any) -> Any:
        if explicit is not None:
            return explicit
        for cfg in (cfg_args, cfg_conf):
            if cfg is not None:
                val = getattr(cfg, name, None)
                if val is not None:
                    return val
        return default

    predictor = getattr(model, "syllable_length_predictor", None)
    default_max_tgt = predictor.max_target_len if predictor is not None else 128
    ratio = float(_pick("infer_buffer_ratio", infer_buffer_ratio, 0.1))
    buf_min = int(_pick("infer_buffer_min", infer_buffer_min, 2))
    max_tgt = int(_pick("max_target_len", None, default_max_tgt))
    return ratio, buf_min, max_tgt


class SyllableLengthPredictor(nn.Module):
    """Two-stage length predictor: audio -> Vietnamese syllables -> English tokens.

    Architecture:
        1. 1-layer Transformer encoder over projected audio embeddings ``[B, T, H]``.
        2. Multi-head attention pooling with a learned query token.
        3. Concatenation with ``log(valid_frame_count)`` projected to ``H``.
        4. Syllable head predicting classification logits over ``0..max_syllables``
           and an auxiliary regression scalar trained with smooth L1 loss.
        5. Syllable embedding combined with pooled audio features to predict
           English token count logits over ``0..max_target_len``. Uses true
           syllable counts during training (teacher forcing) and predicted
           syllable counts at inference.
    """

    def __init__(
        self,
        hidden_size: int = 384,
        max_syllables: int = 128,
        max_target_len: int = 128,
        nhead: int = 4,
        dropout: float = 0.1,
        dim_feedforward: int | None = None,
    ) -> None:
        """Initialize SyllableLengthPredictor.

        Args:
            hidden_size: Hidden dimension ``H`` matching projected audio features.
            max_syllables: Maximum Vietnamese syllable count class index.
            max_target_len: Maximum English token count class index.
            nhead: Number of attention heads in encoder and pooling layers.
            dropout: Dropout probability across encoder, pooling, and MLP heads.
            dim_feedforward: Feedforward dimension for the Transformer encoder
                layer. Defaults to ``4 * hidden_size``.

        Raises:
            ValueError: If ``hidden_size`` is not divisible by ``nhead``, or if
                ``max_syllables < 1`` or ``max_target_len < 1``.
        """
        super().__init__()
        if hidden_size % nhead != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by nhead ({nhead})."
            )
        if max_syllables < 1 or max_target_len < 1:
            raise ValueError("max_syllables and max_target_len must be >= 1.")

        self.hidden_size = int(hidden_size)
        self.max_syllables = int(max_syllables)
        self.max_target_len = int(max_target_len)
        self.nhead = int(nhead)

        ff_dim = (
            int(dim_feedforward)
            if dim_feedforward is not None
            else self.hidden_size * 4
        )
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=self.nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.pool_query = nn.Parameter(torch.randn(1, 1, self.hidden_size) * 0.02)
        self.pool_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=self.nhead,
            dropout=dropout,
            batch_first=True,
        )

        self.duration_fusion = nn.Sequential(
            nn.Linear(self.hidden_size + 1, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )

        self.syllable_trunk = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.syllable_cls_head = nn.Linear(self.hidden_size, self.max_syllables + 1)
        self.syllable_reg_head = nn.Linear(self.hidden_size, 1)

        self.syllable_embedding = nn.Embedding(self.max_syllables + 1, self.hidden_size)
        self.en_length_head = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, self.max_target_len + 1),
        )

    def forward(
        self,
        audio_embeds: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
        true_syllable_count: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict Vietnamese syllable counts and English target token lengths.

        Args:
            audio_embeds: Projected audio embeddings of shape ``[B, T, H]``.
            audio_mask: Optional mask of valid audio frames of shape ``[B, T]``
                where non-zero / ``True`` marks valid frames.
            true_syllable_count: Optional ground-truth syllable counts ``[B]``
                for teacher forcing during training. When ``None``, the argmax
                of ``syllable_logits`` is used.

        Returns:
            Dictionary containing:
                - ``syllable_logits``: ``[B, max_syllables + 1]``
                - ``syllable_reg``: ``[B]``
                - ``en_logits``: ``[B, max_target_len + 1]``
                - ``pred_syllable_count``: ``[B]`` integer predictions
                - ``pred_en_len``: ``[B]`` integer predictions

        Raises:
            ValueError: If ``audio_embeds`` is not 3D or has zero frames.
        """
        if audio_embeds.dim() != 3:
            raise ValueError(
                f"Expected 3D audio_embeds [B, T, H], got shape {tuple(audio_embeds.shape)}"
            )
        batch_size, num_frames, _ = audio_embeds.shape
        if num_frames == 0:
            raise ValueError("audio_embeds must have at least 1 frame.")

        if audio_mask is None:
            valid_mask = torch.ones(
                batch_size, num_frames, dtype=torch.bool, device=audio_embeds.device
            )
        else:
            valid_mask = audio_mask.bool()

        valid_counts = valid_mask.sum(dim=1)
        empty_rows = valid_counts == 0
        # Ensure at least one unmasked key per row so attention softmax never produces NaNs.
        safe_mask = valid_mask.clone()
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        padding_mask = ~safe_mask

        encoded = self.encoder_layer(audio_embeds, src_key_padding_mask=padding_mask)

        query = self.pool_query.expand(batch_size, 1, -1)
        pooled, _ = self.pool_attn(
            query,
            encoded,
            encoded,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        pooled = pooled.squeeze(1)
        if empty_rows.any():
            pooled = pooled.masked_fill(empty_rows.unsqueeze(-1), 0.0)

        log_duration = torch.log(valid_counts.float().clamp(min=1.0)).unsqueeze(-1)
        log_duration = log_duration.to(dtype=pooled.dtype, device=pooled.device)
        audio_feat = self.duration_fusion(torch.cat([pooled, log_duration], dim=-1))

        syl_hidden = self.syllable_trunk(audio_feat)
        syllable_logits = self.syllable_cls_head(syl_hidden)
        syllable_reg = self.syllable_reg_head(syl_hidden).squeeze(-1)
        pred_syllable_count = syllable_logits.argmax(dim=-1)

        if true_syllable_count is not None:
            syl_indices = true_syllable_count.long().clamp(0, self.max_syllables)
        else:
            syl_indices = pred_syllable_count

        syl_emb = self.syllable_embedding(syl_indices)
        en_logits = self.en_length_head(torch.cat([audio_feat, syl_emb], dim=-1))
        pred_en_len = en_logits.argmax(dim=-1)

        return {
            "syllable_logits": syllable_logits,
            "syllable_reg": syllable_reg,
            "en_logits": en_logits,
            "pred_syllable_count": pred_syllable_count,
            "pred_en_len": pred_en_len,
        }

    def compute_loss(
        self,
        outputs: dict[str, torch.Tensor],
        true_syllable_count: torch.Tensor,
        true_en_token_count: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute ``CE_syl + CE_en + 0.1 * SmoothL1_syl``.

        Args:
            outputs: Dictionary returned by :meth:`forward`.
            true_syllable_count: Ground-truth Vietnamese syllable counts ``[B]``.
            true_en_token_count: Ground-truth English token counts ``[B]``.

        Returns:
            Tuple of ``(total_loss, loss_components_dict)``.
        """
        syl_targets = true_syllable_count.long().clamp(0, self.max_syllables)
        en_targets = true_en_token_count.long().clamp(0, self.max_target_len)

        ce_syl = F.cross_entropy(outputs["syllable_logits"].float(), syl_targets)
        ce_en = F.cross_entropy(outputs["en_logits"].float(), en_targets)
        smooth_l1_syl = F.smooth_l1_loss(
            outputs["syllable_reg"].float(), syl_targets.float()
        )
        total_loss = ce_syl + ce_en + 0.1 * smooth_l1_syl
        return total_loss, {
            "ce_syl": ce_syl,
            "ce_en": ce_en,
            "smooth_l1_syl": smooth_l1_syl,
        }

    def count_parameters(self) -> int:
        """Return total number of parameters in the module."""
        return sum(p.numel() for p in self.parameters())


def project_audio_for_length(
    model: nn.Module,
    audio_features: torch.Tensor | None = None,
    audio_attention_mask: torch.Tensor | None = None,
    precomputed_audio_embeds: torch.Tensor | None = None,
    precomputed_audio_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project raw or precomputed audio into generator hidden space for length prediction.

    Args:
        model: Diffusion model exposing ``audio_projector`` and ``audio_encoder``.
        audio_features: Optional raw waveform/audio features ``[B, L]``.
        audio_attention_mask: Optional mask for raw audio features.
        precomputed_audio_embeds: Optional precomputed audio encoder states ``[B, T, D]``.
        precomputed_audio_mask: Optional frame mask ``[B, T]``.

    Returns:
        Tuple of ``(projected_audio_embeds, valid_frame_mask)`` with shapes
        ``[B, T, H]`` and ``[B, T]`` (boolean).

    Raises:
        ValueError: If the model has no ``audio_projector`` or no audio inputs are given.
    """
    if not getattr(model, "has_audio_encoder", False) or not hasattr(
        model, "audio_projector"
    ):
        raise ValueError(
            "Model does not have an audio_projector configured for syllable length prediction."
        )

    proj_weight = model.audio_projector.weight
    if precomputed_audio_embeds is not None:
        raw_embeds = precomputed_audio_embeds.to(
            device=proj_weight.device, dtype=proj_weight.dtype
        )
        audio_embeds = model.audio_projector(raw_embeds)
        if precomputed_audio_mask is not None:
            audio_mask = precomputed_audio_mask.to(device=audio_embeds.device).bool()
        else:
            audio_mask = torch.ones(
                audio_embeds.size(0),
                audio_embeds.size(1),
                dtype=torch.bool,
                device=audio_embeds.device,
            )
        return audio_embeds, audio_mask

    if audio_features is not None:
        if getattr(model, "audio_encoder", None) is None:
            raise RuntimeError(
                "Raw audio_features were passed at runtime, but audio_encoder is "
                "not loaded (load_audio_encoder=False). Pass precomputed_audio_embeds "
                "or set load_audio_encoder=True."
            )
        enc_param = next(model.audio_encoder.parameters(), None)
        enc_device = enc_param.device if enc_param is not None else proj_weight.device
        enc_dtype = enc_param.dtype if enc_param is not None else proj_weight.dtype
        feats = audio_features.to(device=enc_device, dtype=enc_dtype)
        feat_mask = (
            audio_attention_mask.to(device=enc_device)
            if audio_attention_mask is not None
            else None
        )
        with torch.no_grad():
            audio_outputs = model.audio_encoder(feats, attention_mask=feat_mask)
            raw_embeds = audio_outputs.last_hidden_state
        audio_embeds = model.audio_projector(
            raw_embeds.to(device=proj_weight.device, dtype=proj_weight.dtype)
        )
        if feat_mask is not None:
            if (
                hasattr(audio_outputs, "attention_mask")
                and audio_outputs.attention_mask is not None
            ):
                audio_mask = audio_outputs.attention_mask.to(
                    device=audio_embeds.device
                ).bool()
            else:
                audio_mask = (
                    model.audio_encoder._get_feature_vector_attention_mask(
                        audio_embeds.size(1), feat_mask
                    )
                    .to(device=audio_embeds.device)
                    .bool()
                )
        else:
            audio_mask = torch.ones(
                audio_embeds.size(0),
                audio_embeds.size(1),
                dtype=torch.bool,
                device=audio_embeds.device,
            )
        return audio_embeds, audio_mask

    raise ValueError(
        "SyllableLengthPredictor requires precomputed_audio_embeds or audio_features "
        "when length_mode == 'syllable' and oracle_length is False."
    )


def build_syllable_decode_samples(
    model: nn.Module,
    tokens: torch.Tensor,
    prefix_masks: torch.Tensor,
    decoder_out_cls: type,
    length_beam: int = 1,
    mbr: int = 1,
    audio_features: torch.Tensor | None = None,
    audio_attention_mask: torch.Tensor | None = None,
    precomputed_audio_embeds: torch.Tensor | None = None,
    precomputed_audio_mask: torch.Tensor | None = None,
    infer_buffer_ratio: float | None = None,
    infer_buffer_min: int | None = None,
):
    """Initialize decode canvas using ``SyllableLengthPredictor`` and inference buffer.

    Args:
        model: Diffusion model owning ``syllable_length_predictor``.
        tokens: Input token tensor ``[B, L]``.
        prefix_masks: Boolean mask identifying fixed prefix tokens ``[B, L]``.
        decoder_out_cls: Namedtuple class ``decoder_out_t``.
        length_beam: Number of top-k English length candidates per sample.
        mbr: Minimum Bayes Risk sample multiplicity per length beam.
        audio_features: Optional raw audio features.
        audio_attention_mask: Optional mask for raw audio features.
        precomputed_audio_embeds: Optional precomputed audio encoder embeddings.
        precomputed_audio_mask: Optional mask for precomputed audio embeddings.
        infer_buffer_ratio: Optional override for multiplicative buffer ratio.
        infer_buffer_min: Optional override for additive minimum buffer slots.

    Returns:
        Tuple of ``(partial_masks, decoder_out)`` for iterative denoising.
    """
    predictor = getattr(model, "syllable_length_predictor", None)
    if predictor is None:
        raise ValueError(
            "syllable_length_predictor is not initialized on this model "
            "(ensure length_mode='syllable')."
        )

    ratio, buf_min, max_tgt = resolve_infer_buffer_params(
        model,
        infer_buffer_ratio=infer_buffer_ratio,
        infer_buffer_min=infer_buffer_min,
    )

    with torch.no_grad():
        audio_embeds, audio_mask = project_audio_for_length(
            model,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
            precomputed_audio_embeds=precomputed_audio_embeds,
            precomputed_audio_mask=precomputed_audio_mask,
        )
        pred_param = next(predictor.parameters())
        outputs = predictor(
            audio_embeds.to(device=pred_param.device, dtype=pred_param.dtype),
            audio_mask.to(device=pred_param.device),
            true_syllable_count=None,
        )
        en_logits = outputs["en_logits"]
        k = max(1, min(int(length_beam), en_logits.size(-1)))
        topk_lengths = en_logits.topk(k, dim=-1).indices

    output_tokens: list[torch.Tensor] = []
    new_partial_masks: list[torch.Tensor] = []
    for i in range(tokens.size(0)):
        prefix_seq = tokens[i][prefix_masks[i].bool()]
        prefix_len = prefix_seq.size(0)
        for b in range(k):
            pred_en_len = int(topk_lengths[i, b].item())
            canvas_len = compute_canvas_length(
                pred_en_len,
                infer_buffer_ratio=ratio,
                infer_buffer_min=buf_min,
                max_target_len=max_tgt,
            )
            for _m in range(max(1, int(mbr))):
                output_tokens.append(
                    torch.cat(
                        [
                            prefix_seq,
                            torch.full(
                                (canvas_len,),
                                model.mask_id,
                                dtype=tokens.dtype,
                                device=tokens.device,
                            ),
                        ]
                    )
                )
                new_partial_masks.append(
                    torch.cat(
                        [
                            torch.ones(
                                prefix_len, dtype=torch.bool, device=tokens.device
                            ),
                            torch.zeros(
                                canvas_len, dtype=torch.bool, device=tokens.device
                            ),
                        ]
                    )
                )

    padded_tokens = torch.nn.utils.rnn.pad_sequence(
        output_tokens, batch_first=True, padding_value=model.pad_id
    )
    padded_partial_masks = torch.nn.utils.rnn.pad_sequence(
        new_partial_masks, batch_first=True, padding_value=False
    )
    output_mask = padded_tokens.eq(model.mask_id)
    output_scores = torch.zeros_like(padded_tokens, dtype=torch.float)
    return padded_partial_masks, decoder_out_cls(
        output_tokens=padded_tokens,
        output_scores=output_scores,
        output_masks=output_mask,
        non_fixed_sym_masks=output_mask.clone(),
        attn=None,
        step=0,
        max_step=math.inf,
        history=None,
    )


def apply_length_training_mode(model: nn.Module, length_training_stage: bool) -> None:
    """Freeze all generator parameters and enable gradients only for ``syllable_length_predictor``.

    Args:
        model: Diffusion model wrapping the generator and ``syllable_length_predictor``.
        length_training_stage: Whether the separate length training stage is active.

    Raises:
        ValueError: If ``length_training_stage`` is True without
            ``syllable_length_predictor`` or when LoRA is enabled.
    """
    model._length_training_stage = bool(length_training_stage)
    if not length_training_stage:
        return

    predictor = getattr(model, "syllable_length_predictor", None)
    if predictor is None:
        raise ValueError(
            "length_training_stage=True requires length_mode='syllable' so "
            "syllable_length_predictor is initialized."
        )
    cfg = getattr(model, "args", None) or getattr(model, "config", None)
    if getattr(cfg, "lora", False):
        raise ValueError("length_training_stage currently requires lora=false.")

    for param in model.parameters():
        param.requires_grad_(False)
    for param in predictor.parameters():
        param.requires_grad_(True)
    for name, module in model.named_children():
        if name != "syllable_length_predictor":
            module.eval()


def _hash_tensor(tensor: torch.Tensor) -> tuple[tuple[int, ...], str, str]:
    """Return ``(shape, dtype_str, sha256_hex)`` for a tensor across any dtype."""
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return tuple(tensor.shape), str(tensor.dtype), hashlib.sha256(raw).hexdigest()


def snapshot_generator_checksums(
    model: nn.Module,
) -> dict[str, tuple[tuple[int, ...], str, str]]:
    """Capture exact SHA-256 checksums for all non-predictor generator parameters.

    Args:
        model: Diffusion model wrapping the generator and ``syllable_length_predictor``.

    Returns:
        Mapping from parameter name to ``(shape, dtype_str, sha256_hex)``.
    """
    return {
        name: _hash_tensor(param)
        for name, param in model.named_parameters()
        if not name.startswith("syllable_length_predictor.")
    }


def verify_generator_unchanged(
    model: nn.Module,
    baseline: dict[str, tuple[tuple[int, ...], str, str]],
) -> dict[str, Any]:
    """Verify every generator parameter matches ``baseline`` byte-for-byte.

    Args:
        model: Diffusion model after length-stage training/calibration.
        baseline: Snapshot returned by :func:`snapshot_generator_checksums`.

    Returns:
        Summary dict with ``checked_params`` count and ``verified`` boolean.

    Raises:
        RuntimeError: If any generator parameter is missing, added, or modified.
    """
    current = snapshot_generator_checksums(model)
    if set(current) != set(baseline):
        missing = sorted(set(baseline) - set(current))
        extra = sorted(set(current) - set(baseline))
        raise RuntimeError(
            f"Generator parameter set changed: missing={missing[:5]}, extra={extra[:5]}"
        )
    changed = [name for name, sig in baseline.items() if current[name] != sig]
    if changed:
        raise RuntimeError(
            f"Frozen generator parameter(s) modified during length stage: {changed[:5]}"
        )
    return {"verified": True, "checked_params": len(current)}


def verify_length_stage_wiring(
    model: nn.Module,
    incompatible_keys: Any = None,
) -> dict[str, Any]:
    """Audit frozen-generator and trainable-predictor invariants for length training.

    Args:
        model: Diffusion model configured via ``configure_length_training(True)``.
        incompatible_keys: Optional ``IncompatibleKeys`` returned by
            ``model.load_state_dict(..., strict=False)``.

    Returns:
        Dictionary summarizing parameter counts and audio-encoder state.

    Raises:
        RuntimeError: If unexpected keys were dropped, non-predictor generator keys
            were missing, or any generator parameter has ``requires_grad=True``.
    """
    if incompatible_keys is not None:
        unexpected = list(getattr(incompatible_keys, "unexpected_keys", []))
        if unexpected:
            raise RuntimeError(
                f"Unexpected generator keys dropped on checkpoint load: {unexpected[:10]}"
            )
        allowed_tied = {
            "model.decoder.weight",
            "model.lm_head.decoder.weight",
            "model.lm_head.decoder.bias",
        }
        missing = [
            k
            for k in getattr(incompatible_keys, "missing_keys", [])
            if not k.startswith("syllable_length_predictor.") and k not in allowed_tied
        ]
        if missing:
            raise RuntimeError(
                f"Generator keys missing/randomly initialized on load: {missing[:10]}"
            )

    predictor_trainable = 0
    frozen_generator = 0
    bad_trainable: list[str] = []
    bad_frozen: list[str] = []
    for name, param in model.named_parameters():
        if name.startswith("syllable_length_predictor."):
            if param.requires_grad:
                predictor_trainable += param.numel()
            else:
                bad_frozen.append(name)
        else:
            if param.requires_grad:
                bad_trainable.append(name)
            else:
                frozen_generator += param.numel()

    if bad_trainable:
        raise RuntimeError(
            f"Non-predictor generator parameters remain trainable: {bad_trainable[:10]}"
        )
    if bad_frozen or predictor_trainable == 0:
        raise RuntimeError(
            f"SyllableLengthPredictor parameters are not trainable (bad_frozen={bad_frozen[:5]})"
        )

    return {
        "total_params": frozen_generator + predictor_trainable,
        "frozen_generator_params": frozen_generator,
        "trainable_params": predictor_trainable,
        "audio_encoder_loaded": getattr(model, "audio_encoder", None) is not None,
    }
