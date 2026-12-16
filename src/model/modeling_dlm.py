"""Discrete diffusion language model implementation."""

from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoConfig,
    AutoModelForMaskedLM,
    PreTrainedModel,
    Wav2Vec2Model,
)

try:
    from .backbones import create_backbone_adapter
    from .configuration_dlm import DiscreteDiffusionConfig
    from .remasking import LearnedRemaskingMixin
    from .syllable_length_predictor import (
        SyllableLengthPredictor,
        apply_length_training_mode,
        build_syllable_decode_samples,
        project_audio_for_length,
    )
except ImportError:
    from backbones import create_backbone_adapter
    from configuration_dlm import DiscreteDiffusionConfig
    from remasking import LearnedRemaskingMixin
    from syllable_length_predictor import (
        SyllableLengthPredictor,
        apply_length_training_mode,
        build_syllable_decode_samples,
        project_audio_for_length,
    )

import math
from collections import namedtuple

import numpy as np

decoder_out_t = namedtuple(
    "decoder_out_t",
    [
        "output_tokens",
        "output_scores",
        "output_masks",
        "non_fixed_sym_masks",
        "attn",
        "step",
        "max_step",
        "history",
    ],
)


SUPPORTED_DECODING_STRATEGIES: tuple[str, ...] = (
    "reparam-uncond-deterministic-cosine",
    "reparam-uncond-deterministic-linear",
    "reparam-cond-deterministic-cosine",
    "reparam-cond-deterministic-linear",
    "reparam-uncond-stochastic0.1-cosine",
    "reparam-uncond-stochastic0.5-cosine",
    "reparam-uncond-stochastic0.1-linear",
    "cmlm",
    "ar",
)


_WINDOW_REP_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "being",
        "between",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "may",
        "me",
        "might",
        "more",
        "must",
        "my",
        "no",
        "not",
        "of",
        "on",
        "only",
        "or",
        "our",
        "out",
        "over",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def build_window_rep_exempt_ids(tokenizer) -> set[int]:
    """Collect special, punctuation-only, and stopword token IDs exempt from window penalty.

    Args:
        tokenizer: Tokenizer exposing ``get_vocab()``, ``decode()``, and special IDs.

    Returns:
        Set of token IDs that should not be penalized by windowed repetition guards.
    """
    exempt: set[int] = set()
    if tokenizer is None:
        return exempt

    for sid in getattr(tokenizer, "all_special_ids", ()) or ():
        if sid is not None and int(sid) >= 0:
            exempt.add(int(sid))
    for attr in (
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        "mask_token_id",
        "unk_token_id",
    ):
        val = getattr(tokenizer, attr, None)
        if val is not None and int(val) >= 0:
            exempt.add(int(val))

    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for tok_str, tok_id in vocab.items():
        tid = int(tok_id)
        if tid in exempt:
            continue
        piece = tok_str.lstrip("\u2581\u0120 ").strip()
        if not piece and hasattr(tokenizer, "decode"):
            piece = str(tokenizer.decode([tid], skip_special_tokens=True)).strip()
        if not piece:
            exempt.add(tid)
            continue
        if not any(ch.isalnum() for ch in piece):
            exempt.add(tid)
            continue
        if piece.lower() in _WINDOW_REP_STOPWORDS:
            exempt.add(tid)
    return exempt


def topk_masking(scores, cutoff_len, stochastic=False, temp=1.0):
    """Select top-k lowest score tokens for masking.

    Args:
        scores: [b, n] tensor of scores.
        cutoff_len: [b, 1] cutoff indices.
        stochastic: bool, whether to add noise to select top_k or not.
        temp: Temperature for stochastic sampling.

    Returns:
        mask: [b, n], with 1 if the token is in top-k lowest scores, 0 otherwise.
    """
    if stochastic:
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(scores) + 1e-8) + 1e-8)
        _scores = scores + temp * gumbel_noise
    else:
        _scores = scores
    sorted_index = _scores.sort(-1)[0]
    cutoff = sorted_index.gather(dim=-1, index=cutoff_len)  # + 1e-10
    # cutoff_len = k -> select k + 1 tokens
    masking = _scores < cutoff
    return masking


def masked_avg_pool_2x(
    raw_audio_embeds: torch.Tensor,
    audio_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Downsample audio embeddings 2x along time via masked pair average pooling.

    Right-pads odd-length sequences by one zero frame (mask 0) before pairing.

    Args:
        raw_audio_embeds: Audio embeddings of shape ``(B, T, D)``.
        audio_mask: Optional valid-frame mask of shape ``(B, T)``.

    Returns:
        Tuple of ``(pooled_embeds, pooled_mask)`` with shapes
        ``(B, ceil(T / 2), D)`` and ``(B, ceil(T / 2))`` (boolean).
    """
    bsz, seq_len, dim = raw_audio_embeds.shape
    if audio_mask is None:
        mask = torch.ones(
            bsz, seq_len, dtype=torch.bool, device=raw_audio_embeds.device
        )
    else:
        mask = audio_mask.bool()
    if seq_len % 2 == 1:
        raw_audio_embeds = F.pad(raw_audio_embeds, (0, 0, 0, 1))
        mask = F.pad(mask, (0, 1), value=False)
        seq_len += 1
    paired_x = raw_audio_embeds.view(bsz, seq_len // 2, 2, dim)
    paired_m = mask.view(bsz, seq_len // 2, 2)
    m_float = paired_m.to(dtype=raw_audio_embeds.dtype).unsqueeze(-1)
    denom = (
        paired_m.sum(dim=2, keepdim=True).clamp(min=1).to(dtype=raw_audio_embeds.dtype)
    )
    m_down = paired_m.any(dim=2)
    x_avg = (paired_x * m_float).sum(dim=2) / denom
    x_avg = x_avg * m_down.to(dtype=raw_audio_embeds.dtype).unsqueeze(-1)
    return x_avg, m_down


class AudioDownsampleBridge(nn.Module):
    """Identity-preserving 2x temporal audio bridge (50 Hz -> 25 Hz).

    Combines masked 2x average pooling with a zero-initialized residual strided
    Conv1d branch in audio space and a zero-initialized residual bottleneck MLP
    in hidden space after ``audio_projector``.
    """

    def __init__(
        self, audio_hidden_size: int, hidden_size: int, dropout: float = 0.1
    ) -> None:
        """Initialize the 2x audio downsample bridge.

        Args:
            audio_hidden_size: Dimension ``D`` of raw audio encoder frames.
            hidden_size: Dimension ``H`` of the text diffusion backbone.
            dropout: Dropout probability inside the hidden-space residual MLP.
        """
        super().__init__()
        self.conv = nn.Conv1d(
            audio_hidden_size,
            audio_hidden_size,
            kernel_size=3,
            stride=2,
            padding=1,
        )
        self.conv_norm = nn.LayerNorm(audio_hidden_size)
        self.conv_act = nn.GELU()
        self.conv_proj = nn.Linear(audio_hidden_size, audio_hidden_size)
        nn.init.zeros_(self.conv_proj.weight)
        nn.init.zeros_(self.conv_proj.bias)

        self.mlp_norm = nn.LayerNorm(hidden_size)
        self.mlp_fc1 = nn.Linear(hidden_size, 2 * hidden_size)
        self.mlp_act = nn.GELU()
        self.mlp_drop = nn.Dropout(dropout)
        self.mlp_fc2 = nn.Linear(2 * hidden_size, hidden_size)
        nn.init.zeros_(self.mlp_fc2.weight)
        nn.init.zeros_(self.mlp_fc2.bias)

    def forward(
        self,
        raw_audio_embeds: torch.Tensor,
        audio_projector: nn.Linear,
        audio_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Downsample ``raw_audio_embeds`` 2x and project into ``hidden_size``.

        Args:
            raw_audio_embeds: Raw 50 Hz audio embeddings ``(B, T, D)``.
            audio_projector: Pretrained or trainable ``Linear(D, H)`` projector.
            audio_mask: Optional valid-frame mask ``(B, T)``.

        Returns:
            Tuple of ``(projected_embeds, downsampled_mask)`` with shapes
            ``(B, ceil(T / 2), H)`` and ``(B, ceil(T / 2))`` (boolean).
        """
        bsz, seq_len, _ = raw_audio_embeds.shape
        if audio_mask is None:
            mask = torch.ones(
                bsz, seq_len, dtype=torch.bool, device=raw_audio_embeds.device
            )
        else:
            mask = audio_mask.bool()
        if seq_len % 2 == 1:
            raw_audio_embeds = F.pad(raw_audio_embeds, (0, 0, 0, 1))
            mask = F.pad(mask, (0, 1), value=False)
            seq_len += 1

        x_masked = raw_audio_embeds * mask.to(dtype=raw_audio_embeds.dtype).unsqueeze(
            -1
        )
        x_avg, m_down = masked_avg_pool_2x(x_masked, mask)
        m_down_f = m_down.to(dtype=raw_audio_embeds.dtype).unsqueeze(-1)

        conv_out = self.conv(x_masked.transpose(1, 2)).transpose(1, 2)
        delta_conv = self.conv_proj(self.conv_act(self.conv_norm(conv_out)))
        x_down = (x_avg + delta_conv) * m_down_f

        proj = audio_projector(x_down)
        delta_mlp = self.mlp_fc2(
            self.mlp_drop(self.mlp_act(self.mlp_fc1(self.mlp_norm(proj))))
        )
        out = (proj + delta_mlp) * m_down_f.to(dtype=proj.dtype)
        return out, m_down


def project_audio_embeds_with_bridge(
    model: nn.Module,
    raw_audio_embeds: torch.Tensor,
    audio_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project raw audio embeddings through ``audio_projector`` and optional 2x bridge.

    Args:
        model: Model exposing ``audio_projector`` and optional ``audio_bridge``.
        raw_audio_embeds: Raw audio encoder frames ``(B, T, D)``.
        audio_mask: Optional frame mask ``(B, T)``.

    Returns:
        Tuple of ``(audio_embeds, audio_attn_mask)`` where ``audio_attn_mask`` has
        integer dtype ``torch.int`` matching prefix attention conventions.
    """
    proj_dtype = model.audio_projector.weight.dtype
    if raw_audio_embeds.dtype != proj_dtype:
        raw_audio_embeds = raw_audio_embeds.to(dtype=proj_dtype)

    if audio_mask is None:
        audio_attn = torch.ones(
            raw_audio_embeds.size(0),
            raw_audio_embeds.size(1),
            dtype=torch.int,
            device=raw_audio_embeds.device,
        )
    else:
        audio_attn = audio_mask.to(device=raw_audio_embeds.device, dtype=torch.int)

    cfg_obj = getattr(model, "args", None) or getattr(model, "config", None)
    downsample = int(getattr(cfg_obj, "audio_downsample_factor", 1) or 1)
    bridge = getattr(model, "audio_bridge", None)

    if downsample == 2 and bridge is not None:
        audio_embeds, m_down = bridge(
            raw_audio_embeds, model.audio_projector, audio_mask=audio_attn
        )
        return audio_embeds, m_down.to(dtype=torch.int)
    if downsample == 2:
        x_avg, m_down = masked_avg_pool_2x(raw_audio_embeds, audio_attn)
        return model.audio_projector(x_avg), m_down.to(dtype=torch.int)
    return model.audio_projector(raw_audio_embeds), audio_attn


class DiscreteDiffusionModel(LearnedRemaskingMixin, PreTrainedModel):
    """Discrete diffusion model for speech recognition and translation."""

    config_class = DiscreteDiffusionConfig
    _keys_to_ignore_on_load_missing: ClassVar[list[str]] = [
        "fake_layer",
        "length_trm",
        "length_predictor",
        "syllable_length_predictor",
        "model.lm_head.decoder.weight",
        "model.lm_head.decoder.bias",
        "model.decoder.weight",
    ]
    _keys_to_ignore_on_load_unexpected: ClassVar[set[str]] = {
        r"length_trm\..*",
        r"length_predictor\..*",
    }
    _tied_weights_keys = None

    def __init__(self, config: DiscreteDiffusionConfig):
        """Initialize DiscreteDiffusionModel.

        Args:
            config: Model configuration object.
        """
        super().__init__(config)
        self.config = config
        self.args = config  # Alias for compatibility with existing code
        self._length_training_stage = False

        # Initialize backbone
        if config.backbone_config:
            # We assume backbone_config is a dict
            backbone_config_obj = AutoConfig.for_model(**config.backbone_config)
            self.model = AutoModelForMaskedLM.from_config(backbone_config_obj)
        else:
            # Fallback or error
            raise ValueError("backbone_config must be provided in config")

        self.backbone_adapter = create_backbone_adapter(self.model)
        local_attn = getattr(config, "modernbert_local_attention", None)
        if local_attn is not None:
            if hasattr(self.backbone_adapter, "set_local_attention"):
                self.backbone_adapter.set_local_attention(int(local_attn))
            self.config.local_attention = int(local_attn)
            if isinstance(getattr(self.config, "backbone_config", None), dict):
                self.config.backbone_config["local_attention"] = int(local_attn)
        self.backbone_adapter.tie_weights()
        self.all_tied_weights_keys = self.get_expanded_tied_weights_keys(
            all_submodels=True
        )

        self.mask_id = config.mask_token_id
        self.bos_id = config.bos_token_id
        self.eos_id = config.eos_token_id
        self.pad_id = config.pad_token_id

        # Lora
        if config.lora:
            self.add_fake_layer()

        # Audio encoder (for speech_recognition, speech_translation, speech_translation_multitask, vi2en_mmbert)
        self.has_audio_encoder = getattr(config, "dataset_type", "bilingual") in [
            "speech_recognition",
            "speech_translation",
            "speech_translation_multitask",
            "vi2en_mmbert",
        ]
        if self.has_audio_encoder:
            load_audio_encoder = getattr(config, "load_audio_encoder", True)
            if load_audio_encoder:
                audio_encoder_name = getattr(
                    config, "audio_encoder_name", "facebook/mms-300m"
                )
                pretrained_audio_encoder = getattr(
                    config, "pretrained_audio_encoder", False
                )

                # Check if we are inside accelerate's init_empty_weights context manager.
                # If so, temporarily restore the original register_parameter method so the audio encoder
                # is loaded on CPU/GPU with its actual weights instead of being an empty meta tensor.
                is_patched = (
                    hasattr(nn.Module.register_parameter, "__code__")
                    and "register_empty_parameter"
                    in nn.Module.register_parameter.__code__.co_name
                )
                original_register = None
                if is_patched:
                    closure = nn.Module.register_parameter.__closure__
                    if closure is not None:
                        for cell in closure:
                            val = cell.cell_contents
                            if callable(val) and val.__name__ == "register_parameter":
                                original_register = val
                                break

                with torch.device("cpu"):

                    def _init_audio_encoder():
                        if "moonshine" in audio_encoder_name:
                            from transformers import MoonshineStreamingModel

                            if pretrained_audio_encoder:
                                moonshine_model = (
                                    MoonshineStreamingModel.from_pretrained(
                                        audio_encoder_name,
                                        cache_dir=getattr(config, "cache_dir", None),
                                    )
                                )
                            else:
                                from transformers import AutoConfig

                                moonshine_config = AutoConfig.from_pretrained(
                                    audio_encoder_name,
                                    cache_dir=getattr(config, "cache_dir", None),
                                )
                                moonshine_model = MoonshineStreamingModel(
                                    moonshine_config
                                )
                            return moonshine_model.encoder
                        else:
                            if pretrained_audio_encoder:
                                return Wav2Vec2Model.from_pretrained(
                                    audio_encoder_name,
                                    cache_dir=getattr(config, "cache_dir", None),
                                )
                            else:
                                from transformers import AutoConfig

                                wav2vec2_config = AutoConfig.from_pretrained(
                                    audio_encoder_name,
                                    cache_dir=getattr(config, "cache_dir", None),
                                )
                                return Wav2Vec2Model(wav2vec2_config)

                    if original_register is not None:
                        old_patched = nn.Module.register_parameter
                        nn.Module.register_parameter = original_register
                        try:
                            self.audio_encoder = _init_audio_encoder()
                        finally:
                            nn.Module.register_parameter = old_patched
                    else:
                        self.audio_encoder = _init_audio_encoder()

                # Freeze the audio encoder
                for param in self.audio_encoder.parameters():
                    param.requires_grad = False
                self.audio_encoder.eval()

                audio_hidden_size = self.audio_encoder.config.hidden_size
            else:
                audio_hidden_size = getattr(config, "audio_hidden_size", None)
                if audio_hidden_size is None or int(audio_hidden_size) <= 0:
                    raise ValueError(
                        "audio_hidden_size must be set to a positive integer when "
                        "load_audio_encoder=False."
                    )
                audio_hidden_size = int(audio_hidden_size)
                self.audio_encoder = None

            self.audio_projector = nn.Linear(audio_hidden_size, self.config.hidden_size)
            downsample_factor = int(getattr(config, "audio_downsample_factor", 1) or 1)
            projector_type = str(getattr(config, "audio_projector_type", "linear"))
            if downsample_factor == 2 and projector_type == "conv_mlp":
                self.audio_bridge = AudioDownsampleBridge(
                    audio_hidden_size, self.config.hidden_size
                )
            else:
                self.audio_bridge = None

            audio_fusion_strategy = getattr(config, "audio_fusion_strategy", "prefix")
            use_mod_emb = getattr(config, "use_modality_embedding", None)
            if use_mod_emb is None:
                use_mod_emb = self.backbone_adapter.model_type == "modernbert"
            if audio_fusion_strategy == "prefix" and use_mod_emb:
                self.modality_embedding = nn.Parameter(
                    torch.randn(2, self.config.hidden_size) * 0.02
                )
            else:
                self.modality_embedding = None
        else:
            self.audio_bridge = None
            self.modality_embedding = None

        # Length predictor (optional, as in original code)
        skip_legacy_length = bool(
            getattr(config, "skip_legacy_length_head", False)
        ) and not bool(getattr(config, "train_length", False))
        if skip_legacy_length:
            self.length_trm = None
            self.length_predictor = None
        else:
            self.length_trm = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=self.config.hidden_size,
                    nhead=self.config.num_attention_heads,
                    dim_feedforward=self.config.intermediate_size,
                    batch_first=True,
                ),
                num_layers=1,
            )
            self.length_predictor = nn.Sequential(
                nn.Linear(self.config.hidden_size, self.config.intermediate_size),
                nn.Tanh(),
                nn.Linear(
                    self.config.intermediate_size, self.config.max_position_embeddings
                ),
            )

        # Replace RobertaLayers with CrossAttnRobertaLayer if strategy is deep_cross_attn
        audio_fusion_strategy = getattr(config, "audio_fusion_strategy", "prefix")
        if self.has_audio_encoder and audio_fusion_strategy == "deep_cross_attn":
            if not hasattr(self.backbone_adapter, "enable_deep_cross_attn"):
                raise ValueError(
                    f"deep_cross_attn is not supported for backbone '{self.backbone_adapter.model_type}'"
                )
            self.backbone_adapter.enable_deep_cross_attn(self.model.config)

        if getattr(config, "length_mode", "legacy") == "syllable":
            self.syllable_length_predictor = SyllableLengthPredictor(
                hidden_size=self.config.hidden_size,
                max_syllables=getattr(config, "max_syllables", 128),
                max_target_len=getattr(config, "max_target_len", 128),
                nhead=getattr(config, "syllable_length_nhead", 4),
                dropout=getattr(config, "syllable_length_dropout", 0.1),
            )
        else:
            self.syllable_length_predictor = None

        self.init_remasker()

    def train(self, mode: bool = True):
        """Keep frozen generator modules in eval mode during the length training stage."""
        super().train(mode)
        if getattr(self, "_length_training_stage", False):
            for name, module in self.named_children():
                if name != "syllable_length_predictor":
                    module.eval()
        return self

    def configure_length_training(self, length_training_stage: bool = False) -> None:
        """Freeze generator parameters when training only ``syllable_length_predictor``."""
        apply_length_training_mode(self, length_training_stage)

    def project_audio_embeds(
        self,
        raw_audio_embeds: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project raw audio frames into generator space via ``audio_projector`` and optional bridge."""
        return project_audio_embeds_with_bridge(
            self, raw_audio_embeds, audio_mask=audio_mask
        )

    def encode_audio_for_length(
        self,
        audio_features=None,
        audio_attention_mask=None,
        precomputed_audio_embeds=None,
        precomputed_audio_mask=None,
    ):
        """Project audio inputs into generator hidden space for length prediction."""
        return project_audio_for_length(
            self,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
            precomputed_audio_embeds=precomputed_audio_embeds,
            precomputed_audio_mask=precomputed_audio_mask,
        )

    def add_fake_layer(self):
        """Add a fake parameter layer to ensure proper gradient flow in certain setups."""
        self.fake_layer = nn.Parameter(torch.zeros((self.config.hidden_size,)))

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing on the underlying backbone model."""
        self.backbone_adapter.gradient_checkpointing_enable()

    def _is_train_buffer_enabled(self) -> bool:
        """Return whether random MASK buffer slots are enabled for this model."""
        flag = getattr(self.config, "use_train_buffer", None)
        if flag is not None:
            return bool(flag)
        return bool(
            getattr(self.config, "tokenizer_type", "auto") == "pruned"
            or self.backbone_adapter.model_type == "modernbert"
        )

    def _compute_buffer_length(self, given_length: int) -> int:
        """Compute deterministic inference buffer size from target length and config."""
        if not self._is_train_buffer_enabled():
            return 0
        ratio = float(getattr(self.config, "train_buffer_ratio", 0.25))
        min_slots = int(getattr(self.config, "train_buffer_min", 4))
        return max(min_slots, math.ceil(ratio * max(0, int(given_length))))

    def _tie_weights(self):
        """Tie the weights between the input embeddings and the output embeddings."""
        self.backbone_adapter.tie_weights()

    def _init_weights(self, module):
        """Initialize the weights - called after loading checkpoint."""
        # Call parent init_weights
        super()._init_weights(module)
        # Ensure weights are tied after initialization
        self._tie_weights()

    def q_sample_coupled(self, x_0, t1, t2, maskable_mask):
        """Sample coupled noisy states at timesteps t1 and t2.

        Args:
            x_0: Clean token tensor.
            t1: First timestep tensor.
            t2: Second timestep tensor.
            maskable_mask: Boolean mask indicating which tokens may be masked.

        Returns:
            Dictionary containing noisy sequences, timesteps, and mask indicators.
        """
        # ... copy from DiscreteDiffusionBase ...
        assert self.config.diffusion_type == "absorbing", (
            "we only support absorbing diffusion temporarily"
        )
        t1_eq_t2_mask = t1 == t2
        t1, t2 = torch.maximum(t1, t2).float(), torch.minimum(t1, t2).float()

        u = torch.rand_like(x_0, dtype=torch.float)
        t1_mask = (
            u < (t1 / self.config.num_diffusion_timesteps)[:, None]
        ) & maskable_mask
        x_t1 = x_0.masked_fill(t1_mask, self.mask_id)

        u = torch.rand_like(x_0, dtype=torch.float)
        t2_mask = t1_mask & (u > ((t1 - t2) / t1)[:, None])
        u = torch.rand_like(x_0[t1_eq_t2_mask], dtype=torch.float)
        t2_mask[t1_eq_t2_mask] = (
            u < (t1[t1_eq_t2_mask] / self.config.num_diffusion_timesteps)[:, None]
        ) & (maskable_mask[t1_eq_t2_mask])
        x_t2 = x_0.masked_fill(t2_mask, self.mask_id)

        return {
            "x_t": torch.cat([x_t1, x_t2], dim=0),
            "t": torch.cat([t1, t2]),
            "mask_mask": torch.cat([t1_mask, t2_mask], dim=0),
        }

    def initialize_decode_samples(
        self,
        tokens,
        partial_masks,
        prefix_masks,
        oracle_length=False,
        length_beam=1,
        mbr=1,
        audio_features=None,
        audio_attention_mask=None,
        precomputed_audio_embeds=None,
        precomputed_audio_mask=None,
        infer_buffer_ratio=None,
        infer_buffer_min=None,
    ):
        """Initialize decode samples and canvas for diffusion generation.

        Args:
            tokens: Source and prompt tokens.
            partial_masks: Mask indicating unmasked prefix/context tokens.
            prefix_masks: Prefix token indicators.
            oracle_length: Whether to use ground-truth sequence length.
            length_beam: Number of length candidates to beam search over.
            mbr: Minimum Bayes Risk sample size.
            audio_features: Optional raw audio features for syllable length predictor.
            audio_attention_mask: Optional raw audio attention mask.
            precomputed_audio_embeds: Optional precomputed audio embeddings.
            precomputed_audio_mask: Optional precomputed audio frame mask.
            infer_buffer_ratio: Optional override for multiplicative buffer ratio.
            infer_buffer_min: Optional override for additive minimum buffer slots.

        Returns:
            Tuple of ``(partial_masks, decoder_out_t)`` representing initial decode state.
        """
        # ... copy from DiscreteDiffusionBase ...
        if tokens is None:
            raise NotImplementedError
        if (
            not oracle_length
            and getattr(self.config, "length_mode", "legacy") == "syllable"
        ):
            return build_syllable_decode_samples(
                self,
                tokens=tokens,
                prefix_masks=prefix_masks,
                decoder_out_cls=decoder_out_t,
                length_beam=length_beam,
                mbr=mbr,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
                infer_buffer_ratio=infer_buffer_ratio,
                infer_buffer_min=infer_buffer_min,
            )
        elif self._is_train_buffer_enabled():
            if not oracle_length:
                inputs_tokens = tokens.masked_fill(~prefix_masks, self.pad_id)
                src_length = inputs_tokens.ne(self.pad_id).sum(dim=-1)
                inputs_tokens = inputs_tokens[:, : src_length.max()]
                length_logits = self.forward_length(inputs_tokens)
                max_allowed_length = torch.min(
                    torch.tensor([100]).to(src_length.device), (src_length * 3)[:, None]
                )
                length = torch.min(
                    torch.min(
                        length_logits.topk(length_beam, dim=-1).indices + 1,
                        max_allowed_length,
                    ),
                    self.config.max_position_embeddings - 2 - src_length[:, None] - 1,
                )
                output_tokens = []
                new_partial_masks = []
                for i, token in enumerate(inputs_tokens):
                    for b in range(length_beam):
                        for _m in range(mbr):
                            given_len = int(length[i][b].item()) + 1
                            buf_len = self._compute_buffer_length(given_len)
                            total_mask_len = given_len + buf_len
                            prefix_len = int(src_length[i].item())
                            output_tokens.append(
                                torch.cat(
                                    [
                                        token[:prefix_len],
                                        torch.full(
                                            (total_mask_len,),
                                            self.mask_id,
                                            dtype=token.dtype,
                                            device=token.device,
                                        ),
                                    ]
                                )
                            )
                            new_partial_masks.append(
                                torch.cat(
                                    [
                                        torch.ones(
                                            prefix_len,
                                            dtype=torch.bool,
                                            device=token.device,
                                        ),
                                        torch.zeros(
                                            total_mask_len,
                                            dtype=torch.bool,
                                            device=token.device,
                                        ),
                                    ]
                                )
                            )
            else:
                output_tokens = []
                new_partial_masks = []
                for i in range(tokens.size(0)):
                    prefix_seq = tokens[i][prefix_masks[i]]
                    given_len = int(
                        (tokens[i].ne(self.pad_id) & ~prefix_masks[i]).sum().item()
                    )
                    buf_len = self._compute_buffer_length(given_len)
                    total_mask_len = given_len + buf_len
                    for _m in range(mbr):
                        output_tokens.append(
                            torch.cat(
                                [
                                    prefix_seq,
                                    torch.full(
                                        (total_mask_len,),
                                        self.mask_id,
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
                                        prefix_seq.size(0),
                                        dtype=torch.bool,
                                        device=tokens.device,
                                    ),
                                    torch.zeros(
                                        total_mask_len,
                                        dtype=torch.bool,
                                        device=tokens.device,
                                    ),
                                ]
                            )
                        )
            output_tokens = pad_sequence(
                output_tokens, batch_first=True, padding_value=self.pad_id
            )
            partial_masks = pad_sequence(
                new_partial_masks, batch_first=True, padding_value=False
            )
            output_mask = output_tokens.eq(self.mask_id)
            output_scores = torch.zeros_like(output_tokens, dtype=torch.float)
            return partial_masks, decoder_out_t(
                output_tokens=output_tokens,
                output_scores=output_scores,
                output_masks=output_mask,
                non_fixed_sym_masks=output_mask.clone(),
                attn=None,
                step=0,
                max_step=math.inf,
                history=None,
            )
        else:
            if not oracle_length:
                inputs_tokens = tokens.masked_fill(~prefix_masks, self.pad_id)
                src_length = inputs_tokens.ne(self.pad_id).sum(dim=-1)
                inputs_tokens = inputs_tokens[:, : src_length.max()]
                length_logits = self.forward_length(inputs_tokens)
                # Giới hạn độ dài output tối đa: không quá 3x độ dài source và không quá 100 tokens
                max_allowed_length = torch.min(
                    torch.tensor([100]).to(src_length.device), (src_length * 3)[:, None]
                )
                length = torch.min(
                    torch.min(
                        length_logits.topk(length_beam, dim=-1).indices + 1,
                        max_allowed_length,
                    ),
                    self.config.max_position_embeddings - 2 - src_length[:, None] - 1,
                )
                output_tokens = []
                new_partial_masks = []
                for i, token in enumerate(inputs_tokens):
                    for b in range(length_beam):
                        for m in range(mbr):
                            # Create output token sequence
                            seq = torch.cat(
                                [
                                    token[: src_length[i]],
                                    torch.tensor(
                                        [self.mask_id] * length[i][b] + [self.eos_id]
                                    ).to(token),
                                ]
                            )
                            output_tokens.append(seq)

                            # Create corresponding partial mask
                            # True for fixed (source), False for generated (mask/eos)
                            # partial_masks[i] corresponds to token[i]
                            # We assume partial_masks[i] has same length as token[i] (or at least src_length[i])
                            p_mask = torch.cat(
                                [
                                    partial_masks[i][: src_length[i]],
                                    torch.tensor([False] * (length[i][b] + 1)).to(
                                        partial_masks
                                    ),
                                ]
                            )
                            new_partial_masks.append(p_mask)

                output_tokens = pad_sequence(
                    output_tokens, batch_first=True, padding_value=self.pad_id
                )
                # Pad partial masks to match output_tokens length
                # We need to pad with True (fixed) or False (maskable)?
                # Usually padding tokens should be ignored.
                # In finalized_hypos: cutoff = tokens.ne(pad) & ... & (~partial_mask)
                # If we pad partial_mask with True, ~partial_mask is False, so it's filtered out.
                # If we pad with False, ~partial_mask is True, so it's kept (if not pad_id).
                # Since we check tokens.ne(pad_id), padding tokens are filtered anyway.
                # But for safety, let's pad with True (fixed) so they are treated as non-generated?
                # Actually, pad_sequence pads with 0. For bool tensor, 0 is False.
                # So if we use pad_sequence on bool tensor, it pads with False.
                partial_masks = pad_sequence(
                    new_partial_masks, batch_first=True, padding_value=True
                )  # Pad with True to be safe?
                # Wait, if we pad with True, then ~partial_mask is False.

                output_mask = output_tokens.eq(self.mask_id)
                # non_fixed_sym_masks should be all positions that can be modified (not source, not pad, not special tokens)
                # This is critical for _reparam_decoding to work correctly!
                non_fixed_sym_masks = (
                    output_tokens.ne(self.pad_id)
                    & output_tokens.ne(self.bos_id)
                    & ~partial_masks  # Not source tokens
                )
            else:
                output_tokens = torch.stack(
                    [token for token in tokens for m in range(mbr)]
                )
                partial_masks = torch.stack(
                    [mask for mask in partial_masks for m in range(mbr)]
                )
                prefix_masks = torch.stack(
                    [mask for mask in prefix_masks for m in range(mbr)]
                )
                output_mask = (
                    output_tokens.ne(self.pad_id)
                    & output_tokens.ne(self.bos_id)
                    & output_tokens.ne(self.eos_id)
                    & ~prefix_masks
                )
                output_tokens = output_tokens.masked_fill(output_mask, self.mask_id)
                non_fixed_sym_masks = output_mask.clone()
            output_scores = torch.zeros_like(output_tokens, dtype=torch.float)

            return partial_masks, decoder_out_t(
                output_tokens=output_tokens,
                output_scores=output_scores,
                output_masks=output_mask,
                non_fixed_sym_masks=non_fixed_sym_masks,
                attn=None,
                step=0,
                max_step=math.inf,
                history=None,
            )

    def forward_length(self, input_ids):
        """Predict target sequence length logits from input token representations.

        Args:
            input_ids: Input token tensor.

        Returns:
            Logits over possible target sequence lengths.
        """
        if self.length_trm is None or self.length_predictor is None:
            raise RuntimeError(
                "Legacy length head is disabled (skip_legacy_length_head=True). "
                "Use oracle_length=True or length_mode='syllable'."
            )
        attention_mask = input_ids.ne(self.pad_id).int()
        with torch.no_grad():
            _embeds = self.backbone_adapter.embed_tokens(input_ids)
            _feature = self.backbone_adapter.encode(
                _embeds, attention_mask=attention_mask
            )
        feature = self.length_trm(
            _feature, src_key_padding_mask=(1 - attention_mask).bool()
        )
        length = attention_mask.sum(dim=-1)
        pooled_feature = (
            feature.masked_fill((attention_mask == 0)[:, :, None], 0).float().sum(1)
            / length[:, None]
        )
        length_logits = self.length_predictor(pooled_feature.to(feature))
        return length_logits

    def forward(
        self,
        prev_output_tokens,
        partial_mask,
        attention_mask=None,
        loss_mask=None,
        cache=None,
        audio_features=None,
        audio_attention_mask=None,
        precomputed_audio_embeds=None,
        precomputed_audio_mask=None,
        remask_only=False,
        remask_training_labels=None,
        remask_supported=None,
        remask_rollout_kwargs=None,
    ):
        """Execute forward pass of the discrete diffusion model.

        Args:
            prev_output_tokens: Corrupted/input tokens tensor.
            partial_mask: Mask of non-maskable prefix tokens.
            attention_mask: Padding attention mask.
            loss_mask: Mask for loss calculation.
            cache: KV cache for generation if supported.
            audio_features: Raw audio features.
            audio_attention_mask: Attention mask for audio features.
            precomputed_audio_embeds: Precomputed audio embeddings.
            precomputed_audio_mask: Attention mask for precomputed audio embeddings.

            remask_only: Return error logits from a fresh candidate evaluation.
            remask_training_labels: Aligned labels for rollout supervision, if training.
            remask_supported: Positions supported by the currently visible audio.
            remask_rollout_kwargs: Optional older audio context for draft rollouts.

        Returns:
            Logits tensor over vocabulary for each token position.
        """
        if remask_training_labels is not None:
            return self.remask_training_loss(
                remask_training_labels,
                partial_mask,
                supported=remask_supported,
                rollout_kwargs=remask_rollout_kwargs,
                attention_mask=attention_mask,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
            )
        input_ids = prev_output_tokens
        if attention_mask is None:
            attention_mask = prev_output_tokens.ne(self.pad_id).int()

        # Build text embeddings via backbone adapter
        embeddings = self.backbone_adapter.embed_tokens(input_ids)

        if (
            hasattr(self, "fake_layer")
            and self.training
            and getattr(self.args, "remask_training_stage", "disabled") != "detector"
        ):
            self.fake_layer.requires_grad = True
            embeddings = embeddings + self.fake_layer * 0

        audio_fusion_strategy = getattr(self.config, "audio_fusion_strategy", "prefix")

        audio_embeds = None
        audio_attn = None
        T_audio = 0

        # Resolve audio features
        if self.has_audio_encoder and precomputed_audio_embeds is not None:
            audio_embeds, audio_attn = self.project_audio_embeds(
                precomputed_audio_embeds, audio_mask=precomputed_audio_mask
            )
            T_audio = audio_embeds.size(1)
        elif self.has_audio_encoder and audio_features is not None:
            if self.audio_encoder is None:
                raise RuntimeError(
                    "Raw audio_features were passed at runtime, but audio_encoder is "
                    "not loaded (load_audio_encoder=False). Pass precomputed_audio_embeds "
                    "or set load_audio_encoder=True."
                )
            with torch.no_grad():
                audio_outputs = self.audio_encoder(
                    audio_features, attention_mask=audio_attention_mask
                )
                raw_audio_embeds = (
                    audio_outputs.last_hidden_state
                )  # (B, T_raw, D_audio)

            # Create raw audio attention mask before any 2x downsampling
            if audio_attention_mask is not None:
                if (
                    hasattr(audio_outputs, "attention_mask")
                    and audio_outputs.attention_mask is not None
                ):
                    raw_audio_attn = audio_outputs.attention_mask.int()
                else:
                    raw_audio_attn = (
                        self.audio_encoder._get_feature_vector_attention_mask(
                            raw_audio_embeds.size(1), audio_attention_mask
                        ).int()
                    )
            else:
                raw_audio_attn = None

            audio_embeds, audio_attn = self.project_audio_embeds(
                raw_audio_embeds, audio_mask=raw_audio_attn
            )
            T_audio = audio_embeds.size(1)

        if audio_fusion_strategy == "deep_cross_attn":
            # For Deep Fusion, do not concatenate audio embeds to embeddings.
            outputs = self.backbone_adapter.encode(
                embeddings,
                attention_mask=attention_mask,
                encoder_hidden_states=audio_embeds,
                encoder_attention_mask=audio_attn,
            )
        else:
            # Prefix strategy: add modality embeddings (if configured) and concatenate audio + text
            if getattr(self, "modality_embedding", None) is not None:
                embeddings = embeddings + self.modality_embedding[1]

            if T_audio > 0 and audio_embeds is not None and audio_attn is not None:
                if getattr(self, "modality_embedding", None) is not None:
                    audio_embeds = audio_embeds + self.modality_embedding[0]
                embeddings = torch.cat([audio_embeds, embeddings], dim=1)
                combined_attention_mask = torch.cat([audio_attn, attention_mask], dim=1)
            else:
                combined_attention_mask = attention_mask
                T_audio = 0

            if self.config.attention_strategy == "prefix_lm":
                # prefix_lm is only supported without audio or needs custom mapping.
                # If there is audio, warn and fall back to full attention.
                if T_audio > 0:
                    if not hasattr(self, "_warned_prefix_lm"):
                        print(
                            "Warning: prefix_lm attention strategy is not fully supported with audio input. Falling back to full attention."
                        )
                        self._warned_prefix_lm = True
                    encode_mask = combined_attention_mask
                else:
                    ext_partial_mask = partial_mask.float()
                    ext_partial_mask = torch.bmm(
                        ext_partial_mask[:, :, None], ext_partial_mask[:, None, :]
                    ).int()
                    ext_mask = attention_mask[:, None, :].repeat(
                        1, attention_mask.size(-1), 1
                    )
                    ext_mask = torch.where(
                        partial_mask[:, :, None], ext_partial_mask, ext_mask
                    )
                    encode_mask = ext_mask
            else:
                encode_mask = combined_attention_mask

            outputs = self.backbone_adapter.encode(
                embeddings,
                attention_mask=encode_mask,
            )

            # Extract the text portion of the encoder outputs before LM head
            if T_audio > 0:
                outputs = outputs[:, T_audio:]

        # Trace-friendly NaN replacement to avoid GuardOnDataDependentSymNode during ONNX export
        outputs = torch.where(torch.isnan(outputs), torch.zeros_like(outputs), outputs)

        outputs = outputs[loss_mask] if loss_mask is not None else outputs
        if partial_mask is not None:
            outputs = outputs + (partial_mask.float().sum() * 0.0)
        if remask_only:
            return self.remask_head(outputs).squeeze(-1)
        return self.backbone_adapter.lm_head(outputs)

    def _resolve_argmax_and_temperature(
        self,
        *,
        temperature: float,
        argmax_decoding: bool | None,
        temperature_annealing: bool,
        prev_step: int,
        max_step: float,
    ) -> tuple[bool, float]:
        """Resolve effective argmax flag and sampling temperature for a step."""
        effective_argmax = (
            bool(argmax_decoding)
            if argmax_decoding is not None
            else bool(getattr(self.config, "argmax_decoding", False))
        )
        effective_temp = float(temperature)
        if (
            temperature_annealing
            and not effective_argmax
            and math.isfinite(float(max_step))
            and float(max_step) > 1.0
        ):
            frac = max(0.0, 1.0 - float(prev_step) / float(max_step - 1.0))
            effective_temp = effective_temp * frac
        if effective_temp <= 0.0:
            effective_argmax = True
        return effective_argmax, effective_temp

    def _compute_confidence_scores(
        self,
        logits: torch.Tensor,
        log_probs: torch.Tensor,
        cur_scores: torch.Tensor,
        criterion: str,
    ) -> torch.Tensor:
        """Compute per-position unmasking confidence scores.

        Args:
            logits: Raw model logits ``[B, L, V]`` (with ``mask_id`` masked to ``-inf``).
            log_probs: Log-softmax probabilities ``[B, L, V]``.
            cur_scores: Selected token log-probabilities ``[B, L]``.
            criterion: One of ``"log_prob"``, ``"margin"``, or ``"neg_entropy"``.

        Returns:
            Confidence tensor ``[B, L]`` where larger values indicate higher certainty.
        """
        if criterion == "log_prob":
            return cur_scores
        probs = torch.softmax(logits.float(), dim=-1)
        if criterion == "margin":
            if probs.size(-1) < 2:
                return probs[..., 0].to(cur_scores)
            top2 = probs.topk(2, dim=-1).values
            return (top2[..., 0] - top2[..., 1]).to(cur_scores)
        if criterion == "neg_entropy":
            safe_log_p = torch.where(
                probs > 0, log_probs.float(), torch.zeros_like(probs)
            )
            return (probs * safe_log_p).sum(dim=-1).to(cur_scores)
        raise ValueError(
            f"Unsupported confidence_criterion='{criterion}'. "
            "Expected 'log_prob', 'margin', or 'neg_entropy'."
        )

    def _apply_repetition_penalties(
        self,
        logits: torch.Tensor,
        output_tokens: torch.Tensor,
        non_fixed_sym_masks: torch.Tensor,
        *,
        adjacent_rep_penalty: float = 1.0,
        ngram_rep_penalty: float = 1.0,
        ngram_size: int = 2,
        window_rep_penalty: float = 1.0,
        rep_window_size: int = 8,
        window_rep_exempt_ids: set[int] | None = None,
    ) -> torch.Tensor:
        """Apply soft adjacent, n-gram, and local-window repetition penalties to decoding logits."""
        adj_p = float(adjacent_rep_penalty)
        ngram_p = float(ngram_rep_penalty)
        win_p = float(window_rep_penalty)
        if adj_p <= 1.0 and ngram_p <= 1.0 and win_p <= 1.0:
            return logits

        penalized = logits.clone()
        batch_size, seq_len = output_tokens.shape
        is_content = (
            non_fixed_sym_masks
            & output_tokens.ne(self.mask_id)
            & output_tokens.ne(self.pad_id)
            & output_tokens.ne(self.bos_id)
            & output_tokens.ne(self.eos_id)
        )

        if adj_p > 1.0 and seq_len > 1:
            for shift, valid_slice, nbr_slice in (
                (1, slice(1, seq_len), slice(0, seq_len - 1)),
                (-1, slice(0, seq_len - 1), slice(1, seq_len)),
            ):
                nbr_valid = (
                    is_content[:, nbr_slice] & non_fixed_sym_masks[:, valid_slice]
                )
                if shift == -1 and seq_len > 2:
                    # Avoid double-penalizing when left and right neighbors are identical.
                    both_same = torch.zeros_like(nbr_valid)
                    both_same[:, 1:] = is_content[:, : seq_len - 2] & (
                        output_tokens[:, : seq_len - 2] == output_tokens[:, 2:]
                    )
                    nbr_valid = nbr_valid & ~both_same
                if nbr_valid.any():
                    b_idx, p_idx = nbr_valid.nonzero(as_tuple=True)
                    p_idx = p_idx + (1 if shift == 1 else 0)
                    t_idx = output_tokens[b_idx, p_idx - shift]
                    vals = penalized[b_idx, p_idx, t_idx]
                    penalized[b_idx, p_idx, t_idx] = torch.where(
                        vals > 0, vals / adj_p, vals * adj_p
                    )

        if ngram_p > 1.0 and ngram_size >= 2 and seq_len >= ngram_size:
            n_prefix = int(ngram_size) - 1
            toks_cpu = output_tokens.tolist()
            content_cpu = is_content.tolist()
            editable_cpu = non_fixed_sym_masks.tolist()
            pen_b: list[int] = []
            pen_p: list[int] = []
            pen_t: list[int] = []
            for b in range(batch_size):
                row_toks = toks_cpu[b]
                row_content = content_cpu[b]
                row_editable = editable_cpu[b]
                prefix_to_next: dict[tuple[int, ...], list[tuple[int, int]]] = {}
                for start in range(seq_len - ngram_size + 1):
                    end = start + ngram_size
                    if all(row_content[k] for k in range(start, end)):
                        pref = tuple(row_toks[start : end - 1])
                        nxt = row_toks[end - 1]
                        prefix_to_next.setdefault(pref, []).append((end - 1, nxt))
                if not prefix_to_next:
                    continue
                for pos in range(n_prefix, seq_len):
                    if not row_editable[pos]:
                        continue
                    if not all(row_content[k] for k in range(pos - n_prefix, pos)):
                        continue
                    pref = tuple(row_toks[pos - n_prefix : pos])
                    matches = prefix_to_next.get(pref)
                    if not matches:
                        continue
                    for tok_id in {nxt for occ_pos, nxt in matches if occ_pos != pos}:
                        pen_b.append(b)
                        pen_p.append(pos)
                        pen_t.append(tok_id)
            if pen_b:
                b_t = torch.tensor(pen_b, dtype=torch.long, device=penalized.device)
                p_t = torch.tensor(pen_p, dtype=torch.long, device=penalized.device)
                t_t = torch.tensor(pen_t, dtype=torch.long, device=penalized.device)
                vals = penalized[b_t, p_t, t_t]
                penalized[b_t, p_t, t_t] = torch.where(
                    vals > 0, vals / ngram_p, vals * ngram_p
                )

        if win_p > 1.0 and int(rep_window_size) >= 1 and seq_len > 1:
            win_radius = int(rep_window_size)
            exempt = {self.mask_id, self.pad_id, self.bos_id, self.eos_id}
            if window_rep_exempt_ids:
                exempt.update(int(t) for t in window_rep_exempt_ids)
            toks_cpu = output_tokens.tolist()
            content_cpu = is_content.tolist()
            editable_cpu = non_fixed_sym_masks.tolist()
            win_b: list[int] = []
            win_p_idx: list[int] = []
            win_t: list[int] = []
            win_scale: list[float] = []
            for b in range(batch_size):
                row_toks = toks_cpu[b]
                row_content = content_cpu[b]
                row_editable = editable_cpu[b]
                for pos in range(seq_len):
                    if not row_editable[pos]:
                        continue
                    lo = max(0, pos - win_radius)
                    hi = min(seq_len, pos + win_radius + 1)
                    counts: dict[int, int] = {}
                    for j in range(lo, hi):
                        if j == pos or not row_content[j]:
                            continue
                        tid = row_toks[j]
                        if tid in exempt:
                            continue
                        counts[tid] = counts.get(tid, 0) + 1
                    for tid, cnt in counts.items():
                        win_b.append(b)
                        win_p_idx.append(pos)
                        win_t.append(tid)
                        win_scale.append(win_p ** min(cnt, 4))
            if win_b:
                b_t = torch.tensor(win_b, dtype=torch.long, device=penalized.device)
                p_t = torch.tensor(win_p_idx, dtype=torch.long, device=penalized.device)
                t_t = torch.tensor(win_t, dtype=torch.long, device=penalized.device)
                s_t = torch.tensor(
                    win_scale, dtype=penalized.dtype, device=penalized.device
                )
                vals = penalized[b_t, p_t, t_t]
                penalized[b_t, p_t, t_t] = torch.where(vals > 0, vals / s_t, vals * s_t)

        return penalized

    def _apply_adjacent_dedup(
        self,
        *,
        output_tokens: torch.Tensor,
        output_scores: torch.Tensor,
        output_masks: torch.Tensor,
        non_fixed_sym_masks: torch.Tensor,
        logits: torch.Tensor,
        log_probs: torch.Tensor,
        is_final_step: bool,
        dedup_prob_gap: float = 0.5,
    ) -> None:
        """Resolve adjacent duplicate content tokens by remasking or picking top-2."""
        _, seq_len = output_tokens.shape
        if seq_len < 2:
            return
        adj_dup = (
            non_fixed_sym_masks[:, :-1]
            & non_fixed_sym_masks[:, 1:]
            & ~output_masks[:, :-1]
            & ~output_masks[:, 1:]
            & (output_tokens[:, :-1] == output_tokens[:, 1:])
            & output_tokens[:, :-1].ne(self.mask_id)
            & output_tokens[:, :-1].ne(self.pad_id)
            & output_tokens[:, :-1].ne(self.bos_id)
            & output_tokens[:, :-1].ne(self.eos_id)
        )
        if not adj_dup.any():
            return

        special_ids = {self.pad_id, self.bos_id, self.eos_id, self.mask_id}
        probs = torch.softmax(logits.float(), dim=-1) if is_final_step else None
        pairs = adj_dup.nonzero(as_tuple=False).tolist()
        scores_cpu = output_scores.tolist()
        tokens_cpu = output_tokens.tolist() if is_final_step else None

        for b, j in pairs:
            if output_masks[b, j].item() or output_masks[b, j + 1].item():
                continue
            score_left = scores_cpu[b][j]
            score_right = scores_cpu[b][j + 1]
            loser = j if score_left < score_right else j + 1

            if not is_final_step:
                output_tokens[b, loser] = self.mask_id
                output_scores[b, loser] = -math.inf
                output_masks[b, loser] = True
            else:
                assert probs is not None and tokens_cpu is not None
                tok = tokens_cpu[b][j]
                cand_probs = probs[b, loser].clone()
                for sid in special_ids:
                    if sid is not None and 0 <= sid < cand_probs.size(0):
                        cand_probs[sid] = -1.0
                cand_probs[tok] = -1.0
                if loser > 0:
                    left_nbr = tokens_cpu[b][loser - 1]
                    if left_nbr not in special_ids:
                        cand_probs[left_nbr] = -1.0
                if loser + 1 < seq_len:
                    right_nbr = tokens_cpu[b][loser + 1]
                    if right_nbr not in special_ids:
                        cand_probs[right_nbr] = -1.0

                alt_tok = int(cand_probs.argmax().item())
                alt_prob = float(cand_probs[alt_tok].item())
                cur_prob = float(probs[b, loser, tok].item())
                if alt_prob >= 0.0 and (cur_prob - alt_prob) <= float(dedup_prob_gap):
                    output_tokens[b, loser] = alt_tok
                    tokens_cpu[b][loser] = alt_tok
                    output_scores[b, loser] = float(log_probs[b, loser, alt_tok].item())

    def _reparam_decoding(
        self,
        output_tokens,
        output_scores,
        cur_tokens,
        cur_scores,
        decoding_strategy,
        xt_neq_x0,
        non_special_sym_mask,
        t,
        max_step,
        noise,
        selection_scores=None,
    ):
        _, condition, topk_mode, schedule = decoding_strategy.split("-")

        if schedule == "linear":
            rate = 1 - t / max_step
        elif schedule == "cosine":
            rate = np.cos(t / max_step * np.pi * 0.5)
        else:
            raise NotImplementedError

        cutoff_len = (
            non_special_sym_mask.sum(1, keepdim=True).type_as(output_scores) * rate
        ).long()
        cutoff_len = cutoff_len.clamp(min=0, max=max(0, output_tokens.size(-1) - 1))
        score_source = cur_scores if selection_scores is None else selection_scores
        _scores_for_topk = score_source.masked_fill(~non_special_sym_mask, 1000.0)

        if topk_mode.startswith("stochastic"):
            noise_scale = float(topk_mode.replace("stochastic", ""))
            lowest_k_mask = topk_masking(
                _scores_for_topk, cutoff_len, stochastic=True, temp=noise_scale * rate
            )
        elif topk_mode == "deterministic":
            lowest_k_mask = topk_masking(_scores_for_topk, cutoff_len, stochastic=False)
        else:
            raise NotImplementedError

        if condition == "cond":
            not_v1_t = (
                (cur_tokens == output_tokens)
                & (cur_scores < output_scores)
                & lowest_k_mask
            )
        elif condition == "uncond":
            not_v1_t = lowest_k_mask
        else:
            raise NotImplementedError

        not_v2_t = lowest_k_mask

        masked_to_noise = (~xt_neq_x0 & not_v1_t) | (xt_neq_x0 & not_v2_t)
        if isinstance(noise, torch.Tensor):
            output_tokens.masked_scatter_(masked_to_noise, noise[masked_to_noise])
        elif isinstance(noise, (int, float)):
            output_tokens.masked_fill_(masked_to_noise, noise)
        else:
            raise NotImplementedError("noise should be either a tensor or a scalar")
        output_scores.masked_fill_(masked_to_noise, -math.inf)

        masked_to_x0 = xt_neq_x0 & ~not_v2_t
        output_tokens.masked_scatter_(masked_to_x0, cur_tokens[masked_to_x0])
        output_scores.masked_scatter_(masked_to_x0, cur_scores[masked_to_x0])

        new_xt_neq_x0 = (xt_neq_x0 | not_v1_t) & not_v2_t
        return new_xt_neq_x0

    def denoise_step(
        self,
        decoder_out,
        partial_masks,
        temperature=1.0,
        strategy="reparam-uncond-deterministic-cosine",
        audio_features=None,
        audio_attention_mask=None,
        precomputed_audio_embeds=None,
        precomputed_audio_mask=None,
        *,
        confidence_criterion: str = "log_prob",
        argmax_decoding: bool | None = None,
        temperature_annealing: bool = False,
        remask_ratio: float = 0.0,
        dedup_adjacent: bool = False,
        dedup_prob_gap: float = 0.5,
        adjacent_rep_penalty: float = 1.0,
        ngram_rep_penalty: float = 1.0,
        ngram_size: int = 2,
        window_rep_penalty: float = 1.0,
        rep_window_size: int = 8,
        window_rep_exempt_ids: set[int] | None = None,
    ):
        """Execute a single diffusion denoising step.

        Supported ``strategy`` values include ``"reparam-<cond|uncond>-<deterministic|stochasticX>-<cosine|linear>"``,
        ``"cmlm"``, and ``"ar"``.

        Args:
            decoder_out: Current decoder state namedtuple.
            partial_masks: Mask of context/prefix tokens.
            temperature: Sampling temperature (when ``argmax_decoding`` is False).
            strategy: Reparameterization / scheduling strategy.
            audio_features: Audio features for conditioning.
            audio_attention_mask: Audio attention mask.
            precomputed_audio_embeds: Precomputed audio embeddings.
            precomputed_audio_mask: Precomputed audio attention mask.
            confidence_criterion: Unmasking confidence ranking criterion:
                ``"log_prob"`` (default), ``"margin"`` (``top1_prob - top2_prob``),
                or ``"neg_entropy"``.
            argmax_decoding: Optional override for ``config.argmax_decoding``.
            temperature_annealing: Linearly anneal sampling temperature across steps.
            remask_ratio: Optional fraction of unmasked tokens to actively re-mask
                at intermediate steps (ReMDM-style refinement).
            dedup_adjacent: Re-mask lower-confidence adjacent duplicate tokens during
                intermediate steps and resolve collisions on the final step.
            dedup_prob_gap: Maximum ``top1_prob - alt_prob`` gap allowed when
                replacing a colliding duplicate token on the final step.
            adjacent_rep_penalty: Multiplicative penalty (>1.0) applied to logits
                matching already-unmasked immediate neighbors.
            ngram_rep_penalty: Multiplicative penalty (>1.0) applied to logits
                that would repeat an already-unmasked n-gram.
            ngram_size: N-gram order for ``ngram_rep_penalty`` (default 2).
            window_rep_penalty: Multiplicative penalty (>1.0) applied to logits
                that repeat a non-stopword content token within ``rep_window_size``.
            rep_window_size: Half-window radius (tokens) for ``window_rep_penalty``.
            window_rep_exempt_ids: Optional set of token IDs (special, punctuation,
                stopwords) exempt from ``window_rep_penalty``.

        Returns:
            Updated decoder state namedtuple.
        """
        if self.remask_head is not None:
            return self.learned_denoise_step(
                decoder_out,
                partial_masks,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
            )
        output_tokens = decoder_out.output_tokens
        output_scores = decoder_out.output_scores
        prev_step, cur_step = decoder_out.step, decoder_out.step + 1
        max_step = decoder_out.max_step

        attention_mask = (
            (partial_masks | decoder_out.non_fixed_sym_masks).int()
            if self._is_train_buffer_enabled()
            else None
        )
        logits = self.forward(
            output_tokens,
            partial_masks,
            attention_mask=attention_mask,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
            precomputed_audio_embeds=precomputed_audio_embeds,
            precomputed_audio_mask=precomputed_audio_mask,
        )

        logits[..., self.mask_id] = -math.inf
        logits = self._apply_repetition_penalties(
            logits,
            output_tokens,
            decoder_out.non_fixed_sym_masks,
            adjacent_rep_penalty=adjacent_rep_penalty,
            ngram_rep_penalty=ngram_rep_penalty,
            ngram_size=ngram_size,
            window_rep_penalty=window_rep_penalty,
            rep_window_size=rep_window_size,
            window_rep_exempt_ids=window_rep_exempt_ids,
        )
        scores = torch.log_softmax(logits, dim=-1)
        use_argmax, eff_temp = self._resolve_argmax_and_temperature(
            temperature=temperature,
            argmax_decoding=argmax_decoding,
            temperature_annealing=temperature_annealing,
            prev_step=prev_step,
            max_step=max_step,
        )

        if strategy == "cmlm":
            output_masks = output_tokens.eq(self.mask_id)
            unmask_prob = 1 / max(1, max_step - prev_step)
            changes = (
                torch.rand(output_tokens.shape, device=output_tokens.device)
                < unmask_prob
            )
            changes = torch.bitwise_and(changes, output_masks)

            if use_argmax:
                step_scores, new_tokens = scores.max(-1)
            else:
                import torch.distributions as dists

                new_tokens = dists.Categorical(logits=scores / eff_temp).sample()
                step_scores = torch.gather(
                    scores, -1, new_tokens.unsqueeze(-1)
                ).squeeze(-1)
            output_tokens[changes] = new_tokens[changes]
            output_scores[changes] = step_scores[changes].to(output_scores)
            output_masks = (
                output_tokens.eq(self.mask_id) & decoder_out.non_fixed_sym_masks
            )
        elif strategy == "ar":
            output_masks = output_tokens.eq(self.mask_id)
            unmask_indices = (
                output_tokens.ne(self.mask_id)
                & output_tokens.ne(self.eos_id)
                & output_tokens.ne(self.pad_id)
            ).sum(dim=-1)
            indices = (
                torch.arange(output_tokens.size(-1))
                .expand(output_tokens.shape)
                .to(output_masks.device)
            )
            if use_argmax:
                step_scores, new_tokens = scores.max(-1)
            else:
                import torch.distributions as dists

                new_tokens = dists.Categorical(logits=scores / eff_temp).sample()
                step_scores = torch.gather(
                    scores, -1, new_tokens.unsqueeze(-1)
                ).squeeze(-1)
            pick = unmask_indices[:, None] == indices
            output_tokens[pick] = new_tokens[pick]
            output_scores[pick] = step_scores[pick].to(output_scores)
            output_masks = (
                output_tokens.eq(self.mask_id) & decoder_out.non_fixed_sym_masks
            )
        else:
            if use_argmax:
                cur_scores, cur_tokens = scores.max(-1)
            else:
                import torch.distributions as dists

                cur_tokens = dists.Categorical(logits=scores / eff_temp).sample()
                cur_scores = torch.gather(scores, -1, cur_tokens.unsqueeze(-1)).squeeze(
                    -1
                )
            cur_scores = cur_scores.to(output_scores)
            selection_scores = self._compute_confidence_scores(
                logits, scores, cur_scores, confidence_criterion
            )

            output_masks = self._reparam_decoding(
                output_tokens=output_tokens,
                output_scores=output_scores,
                cur_tokens=cur_tokens,
                cur_scores=cur_scores,
                decoding_strategy=strategy,
                xt_neq_x0=decoder_out.output_masks,
                non_special_sym_mask=decoder_out.non_fixed_sym_masks,
                t=cur_step,
                max_step=max_step,
                noise=self.mask_id,
                selection_scores=selection_scores,
            )

            is_final_step = cur_step >= max_step
            if remask_ratio > 0.0 and not is_final_step:
                unmasked_content = (
                    ~output_masks
                    & decoder_out.non_fixed_sym_masks
                    & output_tokens.ne(self.pad_id)
                    & output_tokens.ne(self.bos_id)
                )
                for b in range(output_tokens.size(0)):
                    pos_idx = unmasked_content[b].nonzero(as_tuple=True)[0]
                    n_unmasked = int(pos_idx.numel())
                    if n_unmasked <= 1:
                        continue
                    n_remask = min(
                        n_unmasked - 1, max(1, round(remask_ratio * n_unmasked))
                    )
                    low_order = selection_scores[b, pos_idx].argsort()[:n_remask]
                    remask_pos = pos_idx[low_order]
                    output_tokens[b, remask_pos] = self.mask_id
                    output_scores[b, remask_pos] = -math.inf
                    output_masks[b, remask_pos] = True

            if dedup_adjacent:
                self._apply_adjacent_dedup(
                    output_tokens=output_tokens,
                    output_scores=output_scores,
                    output_masks=output_masks,
                    non_fixed_sym_masks=decoder_out.non_fixed_sym_masks,
                    logits=logits,
                    log_probs=scores,
                    is_final_step=is_final_step,
                    dedup_prob_gap=dedup_prob_gap,
                )

        history = (
            ([] if decoder_out.history is None else decoder_out.history)
            + [output_tokens.clone()]
            if decoder_out.history is not None
            else None
        )

        return decoder_out._replace(
            step=cur_step,
            output_tokens=output_tokens,
            output_scores=output_scores,
            output_masks=output_masks,
            history=history,
        )

    @torch.no_grad()
    def polish_decode_state(
        self,
        decoder_out,
        partial_masks,
        *,
        polish_steps: int = 1,
        polish_ratio: float = 0.15,
        temperature: float = 1.0,
        argmax_decoding: bool | None = None,
        dedup_adjacent: bool = False,
        dedup_prob_gap: float = 0.5,
        adjacent_rep_penalty: float = 1.0,
        ngram_rep_penalty: float = 1.0,
        ngram_size: int = 2,
        window_rep_penalty: float = 1.0,
        rep_window_size: int = 8,
        window_rep_exempt_ids: set[int] | None = None,
        audio_features=None,
        audio_attention_mask=None,
        precomputed_audio_embeds=None,
        precomputed_audio_mask=None,
    ):
        """Run low-confidence polish refinement passes on an unmasked canvas.

        Each pass scores all active generated tokens in full bidirectional
        context, re-masks the lowest-confidence fraction (plus any adjacent
        duplicate losers when ``dedup_adjacent=True``), and re-predicts those
        masked positions.
        """
        steps = max(0, int(polish_steps))
        if steps == 0:
            return decoder_out

        output_tokens = decoder_out.output_tokens.clone()
        output_scores = decoder_out.output_scores.clone()
        non_fixed = decoder_out.non_fixed_sym_masks
        use_buffer = self._is_train_buffer_enabled()
        attention_mask = (partial_masks | non_fixed).int() if use_buffer else None
        use_argmax, eff_temp = self._resolve_argmax_and_temperature(
            temperature=temperature,
            argmax_decoding=argmax_decoding,
            temperature_annealing=False,
            prev_step=0,
            max_step=1,
        )

        for p_idx in range(steps):
            score_logits = self.forward(
                output_tokens,
                partial_masks,
                attention_mask=attention_mask,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
            )
            score_logits[..., self.mask_id] = -math.inf
            full_log_probs = torch.log_softmax(score_logits.float(), dim=-1)
            cur_tok_logprob = full_log_probs.gather(
                -1, output_tokens.unsqueeze(-1)
            ).squeeze(-1)

            remask_mask = torch.zeros_like(output_tokens, dtype=torch.bool)
            for b in range(output_tokens.size(0)):
                eligible = (
                    non_fixed[b]
                    & output_tokens[b].ne(self.pad_id)
                    & output_tokens[b].ne(self.bos_id)
                )
                eos_pos = (eligible & output_tokens[b].eq(self.eos_id)).nonzero(
                    as_tuple=True
                )[0]
                if len(eos_pos) > 0:
                    first_eos = int(eos_pos[0].item())
                    eligible = eligible & (
                        torch.arange(output_tokens.size(1), device=output_tokens.device)
                        <= first_eos
                    )
                elig_idx = eligible.nonzero(as_tuple=True)[0]
                if elig_idx.numel() == 0:
                    continue
                k = max(1, math.ceil(float(polish_ratio) * int(elig_idx.numel())))
                k = min(k, int(elig_idx.numel()))
                low_idx = cur_tok_logprob[b, elig_idx].argsort()[:k]
                remask_mask[b, elig_idx[low_idx]] = True

                if dedup_adjacent:
                    special_ids = {self.pad_id, self.bos_id, self.eos_id, self.mask_id}
                    for j in range(output_tokens.size(1) - 1):
                        if not (eligible[j] and eligible[j + 1]):
                            continue
                        tok = int(output_tokens[b, j].item())
                        if tok not in special_ids and tok == int(
                            output_tokens[b, j + 1].item()
                        ):
                            loser = (
                                j
                                if float(cur_tok_logprob[b, j].item())
                                < float(cur_tok_logprob[b, j + 1].item())
                                else j + 1
                            )
                            remask_mask[b, loser] = True

            if not remask_mask.any():
                break

            masked_canvas = output_tokens.masked_fill(remask_mask, self.mask_id)
            refill_logits = self.forward(
                masked_canvas,
                partial_masks,
                attention_mask=attention_mask,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
            )
            refill_logits[..., self.mask_id] = -math.inf
            refill_logits = self._apply_repetition_penalties(
                refill_logits,
                masked_canvas,
                non_fixed,
                adjacent_rep_penalty=adjacent_rep_penalty,
                ngram_rep_penalty=ngram_rep_penalty,
                ngram_size=ngram_size,
                window_rep_penalty=window_rep_penalty,
                rep_window_size=rep_window_size,
                window_rep_exempt_ids=window_rep_exempt_ids,
            )
            refill_scores = torch.log_softmax(refill_logits, dim=-1)
            if use_argmax:
                new_scores, new_tokens = refill_scores.max(-1)
            else:
                import torch.distributions as dists

                new_tokens = dists.Categorical(logits=refill_scores / eff_temp).sample()
                new_scores = torch.gather(
                    refill_scores, -1, new_tokens.unsqueeze(-1)
                ).squeeze(-1)

            output_tokens[remask_mask] = new_tokens[remask_mask]
            output_scores[remask_mask] = new_scores[remask_mask].to(output_scores)

            if dedup_adjacent and p_idx == steps - 1:
                self._apply_adjacent_dedup(
                    output_tokens=output_tokens,
                    output_scores=output_scores,
                    output_masks=torch.zeros_like(remask_mask),
                    non_fixed_sym_masks=non_fixed,
                    logits=refill_logits,
                    log_probs=refill_scores,
                    is_final_step=True,
                    dedup_prob_gap=dedup_prob_gap,
                )

        return decoder_out._replace(
            output_tokens=output_tokens,
            output_scores=output_scores,
            output_masks=output_tokens.eq(self.mask_id) & non_fixed,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        attention_mask=None,
        max_iterations=10,
        strategy="reparam-uncond-deterministic-cosine",
        temperature=1.0,
        return_history=False,
        max_length=128,  # Fixed generation length hyperparameter (like LLaDA)
        **kwargs,
    ):
        """Generate text using iterative discrete diffusion.

        Args:
            input_ids: Input conditioning tokens.
            attention_mask: Optional attention mask.
            max_iterations: Maximum number of diffusion denoising iterations.
            strategy: Diffusion sampling strategy.
            temperature: Sampling temperature.
            return_history: Whether to return token trajectories across steps.
            max_length: Maximum generation length.
            **kwargs: Additional generation arguments.

        Returns:
            Generated token IDs tensor or dictionary with history.
        """
        # Prepare inputs
        src_tokens = input_ids
        audio_features = kwargs.get("audio_features")
        audio_attention_mask = kwargs.get("audio_attention_mask")
        precomputed_audio_embeds = kwargs.get("precomputed_audio_embeds")
        precomputed_audio_mask = kwargs.get("precomputed_audio_mask")
        length_beam = int(kwargs.get("length_beam", 1))
        mbr = int(kwargs.get("mbr", 1))

        use_syllable_length = (
            getattr(self.config, "length_mode", "legacy") == "syllable"
            and getattr(self, "syllable_length_predictor", None) is not None
            and not kwargs.get("oracle_length", False)
            and (audio_features is not None or precomputed_audio_embeds is not None)
        )

        if use_syllable_length:
            prefix_masks = (
                attention_mask.bool()
                if attention_mask is not None
                else src_tokens.ne(self.pad_id)
            ).clone()
            for i in range(src_tokens.size(0)):
                valid_pos = prefix_masks[i].nonzero(as_tuple=True)[0]
                if len(valid_pos) > 0 and src_tokens[i, valid_pos[-1]] == self.eos_id:
                    prefix_masks[i, valid_pos[-1]] = False

            partial_masks, prev_decoder_out = self.initialize_decode_samples(
                src_tokens,
                prefix_masks,
                prefix_masks,
                oracle_length=False,
                length_beam=length_beam,
                mbr=mbr,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
                infer_buffer_ratio=kwargs.get("infer_buffer_ratio"),
                infer_buffer_min=kwargs.get("infer_buffer_min"),
            )
            prev_decoder_out = prev_decoder_out._replace(max_step=max_iterations)

            repeat_factor = max(1, length_beam) * max(1, mbr)
            if repeat_factor > 1:
                if audio_features is not None:
                    audio_features = audio_features.repeat_interleave(
                        repeat_factor, dim=0
                    )
                if audio_attention_mask is not None:
                    audio_attention_mask = audio_attention_mask.repeat_interleave(
                        repeat_factor, dim=0
                    )
                if precomputed_audio_embeds is not None:
                    precomputed_audio_embeds = (
                        precomputed_audio_embeds.repeat_interleave(repeat_factor, dim=0)
                    )
                if precomputed_audio_mask is not None:
                    precomputed_audio_mask = precomputed_audio_mask.repeat_interleave(
                        repeat_factor, dim=0
                    )
        else:
            if attention_mask is None:
                partial_masks = torch.ones_like(src_tokens).bool()
            else:
                partial_masks = attention_mask.bool()

            # Initialize canvas with fixed length (LLaDA approach)
            # Instead of predicting length, use max_length as hyperparameter
            batch_size = src_tokens.size(0)
            src_length = src_tokens.ne(self.pad_id).sum(dim=-1)

            # Create fully masked response of fixed length
            output_tokens = []
            new_partial_masks = []

            use_buffer = self._is_train_buffer_enabled()
            buffer_len = (
                kwargs.get("buffer_length", self._compute_buffer_length(max_length))
                if use_buffer
                else 0
            )

            for i in range(batch_size):
                # Format: <source_without_eos> <mask>...<mask> [<eos> when buffer disabled]
                # Remove EOS from source if it exists
                src_len = src_length[i].item()
                src_seq = src_tokens[i, :src_len]

                # Remove trailing EOS from source
                if src_seq[-1] == self.eos_id:
                    src_seq = src_seq[:-1]
                    src_len -= 1

                if use_buffer:
                    canvas_len = max_length + buffer_len
                    seq = torch.cat(
                        [
                            src_seq,
                            torch.full(
                                (canvas_len,),
                                self.mask_id,
                                dtype=src_tokens.dtype,
                                device=src_tokens.device,
                            ),
                        ]
                    )
                    mask = torch.cat(
                        [
                            torch.ones(
                                src_len, dtype=torch.bool, device=src_tokens.device
                            ),
                            torch.zeros(
                                canvas_len, dtype=torch.bool, device=src_tokens.device
                            ),
                        ]
                    )
                else:
                    seq = torch.cat(
                        [
                            src_seq,
                            torch.full(
                                (max_length,),
                                self.mask_id,
                                dtype=src_tokens.dtype,
                                device=src_tokens.device,
                            ),
                            torch.tensor(
                                [self.eos_id],
                                dtype=src_tokens.dtype,
                                device=src_tokens.device,
                            ),
                        ]
                    )
                    mask = torch.cat(
                        [
                            torch.ones(
                                src_len, dtype=torch.bool, device=src_tokens.device
                            ),
                            torch.zeros(
                                max_length + 1,
                                dtype=torch.bool,
                                device=src_tokens.device,
                            ),  # +1 for eos
                        ]
                    )
                output_tokens.append(seq)
                new_partial_masks.append(mask)

            output_tokens = pad_sequence(
                output_tokens, batch_first=True, padding_value=self.pad_id
            )
            partial_masks = pad_sequence(
                new_partial_masks, batch_first=True, padding_value=(not use_buffer)
            )

            # Create masks for decoding
            output_mask = output_tokens.eq(self.mask_id)
            if use_buffer:
                non_fixed_sym_masks = output_mask.clone()
            else:
                non_fixed_sym_masks = (
                    output_tokens.ne(self.pad_id)
                    & output_tokens.ne(self.bos_id)
                    & output_tokens.ne(self.eos_id)
                    & ~partial_masks  # Not source tokens
                )

            output_scores = torch.zeros_like(output_tokens, dtype=torch.float)

            prev_decoder_out = decoder_out_t(
                output_tokens=output_tokens,
                output_scores=output_scores,
                output_masks=output_mask,
                non_fixed_sym_masks=non_fixed_sym_masks,
                attn=None,
                step=0,
                max_step=max_iterations,
                history=None,
            )

        if return_history:
            prev_decoder_out = prev_decoder_out._replace(history=[])

        confidence_criterion = str(kwargs.get("confidence_criterion", "log_prob"))
        argmax_decoding = kwargs.get("argmax_decoding")
        temperature_annealing = bool(kwargs.get("temperature_annealing", False))
        remask_ratio = float(kwargs.get("remask_ratio", 0.0))
        dedup_adjacent = bool(kwargs.get("dedup_adjacent", False))
        dedup_prob_gap = float(kwargs.get("dedup_prob_gap", 0.5))
        adjacent_rep_penalty = float(kwargs.get("adjacent_rep_penalty", 1.0))
        ngram_rep_penalty = float(kwargs.get("ngram_rep_penalty", 1.0))
        ngram_size = int(kwargs.get("ngram_size", 2))
        window_rep_penalty = float(kwargs.get("window_rep_penalty", 1.0))
        rep_window_size = int(kwargs.get("rep_window_size", 8))
        window_rep_exempt_ids = kwargs.get("window_rep_exempt_ids")
        polish_steps = int(kwargs.get("polish_steps", 0))
        polish_ratio = float(kwargs.get("polish_ratio", 0.15))

        for step in range(max_iterations):
            prev_decoder_out = self.denoise_step(
                prev_decoder_out,
                partial_masks,
                temperature=temperature,
                strategy=strategy,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
                confidence_criterion=confidence_criterion,
                argmax_decoding=argmax_decoding,
                temperature_annealing=temperature_annealing,
                remask_ratio=remask_ratio,
                dedup_adjacent=dedup_adjacent,
                dedup_prob_gap=dedup_prob_gap,
                adjacent_rep_penalty=adjacent_rep_penalty,
                ngram_rep_penalty=ngram_rep_penalty,
                ngram_size=ngram_size,
                window_rep_penalty=window_rep_penalty,
                rep_window_size=rep_window_size,
                window_rep_exempt_ids=window_rep_exempt_ids,
            )
            if (
                self.remask_head is not None
                and not prev_decoder_out.output_tokens.eq(self.mask_id).any()
                and not prev_decoder_out.output_masks.any()
            ):
                break

        if polish_steps > 0 and self.remask_head is None:
            prev_decoder_out = self.polish_decode_state(
                prev_decoder_out,
                partial_masks,
                polish_steps=polish_steps,
                polish_ratio=polish_ratio,
                temperature=temperature,
                argmax_decoding=argmax_decoding,
                dedup_adjacent=dedup_adjacent,
                dedup_prob_gap=dedup_prob_gap,
                adjacent_rep_penalty=adjacent_rep_penalty,
                ngram_rep_penalty=ngram_rep_penalty,
                ngram_size=ngram_size,
                window_rep_penalty=window_rep_penalty,
                rep_window_size=rep_window_size,
                window_rep_exempt_ids=window_rep_exempt_ids,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
            )

        # Finalize: cut at the first EOS or PAD in generated positions
        def finalized_hypos(tokens, scores, partial_mask, history=None):
            stop_mask = (~partial_mask) & (
                (tokens == self.eos_id) | (tokens == self.pad_id)
            )
            stop_positions = stop_mask.nonzero(as_tuple=True)[0]
            if len(stop_positions) > 0:
                first_stop = stop_positions[0].item()
                tokens = tokens[:first_stop]
                if scores is not None:
                    scores = scores[:first_stop]
                partial_mask = partial_mask[:first_stop]

            # Then apply cutoff logic: keep only generated tokens (not source, not special)
            cutoff = (
                tokens.ne(self.pad_id)
                & tokens.ne(self.bos_id)
                & tokens.ne(self.eos_id)
                & (
                    ~partial_mask
                )  # Not source tokens (partial_mask=False for generated)
            )
            tokens = tokens[cutoff]
            if scores is None:
                score = None
            else:
                scores = scores[cutoff]
                score = scores.mean().item() if len(scores) > 0 else float("-inf")
            ret_dict = {
                "tokens": tokens,
                "positional_scores": scores,
                "score": score,
                "alignment": None,
            }
            if history is not None:
                ret_dict["history"] = [
                    finalized_hypos(history_tokens, None, partial_mask, history=None)
                    for history_tokens in history
                ]
            return ret_dict

        def score_select(hyps):
            index = np.argmax([hyp["score"] for hyp in hyps])
            return hyps[index]

        output_tokens, output_scores = (
            prev_decoder_out.output_tokens,
            prev_decoder_out.output_scores,
        )

        # Handle history if needed
        if return_history and prev_decoder_out.history is not None:
            full_history = prev_decoder_out.history
            histories = [
                [full_history[j][i] for j in range(max_iterations)]
                for i in range(output_tokens.size(0))
            ]
            hyps = []
            for tokens, scores, partial_mask, history in zip(
                output_tokens, output_scores, partial_masks, histories
            ):
                hyps.append(finalized_hypos(tokens, scores, partial_mask, history))
        else:
            hyps = [
                finalized_hypos(tokens, scores, partial_mask, None)
                for tokens, scores, partial_mask in zip(
                    output_tokens, output_scores, partial_masks
                )
            ]

        repeatition = kwargs.get("mbr", 1) * kwargs.get("length_beam", 1)
        if repeatition > 1:
            hyps = [
                score_select(hyps[i : i + repeatition])
                for i in range(0, len(hyps), repeatition)
            ]

        finalized = pad_sequence(
            [h["tokens"] for h in hyps], batch_first=True, padding_value=self.pad_id
        )

        # If the user expects just tokens, we return finalized tokens.
        # The original model.generate returned just tokens.
        return finalized
