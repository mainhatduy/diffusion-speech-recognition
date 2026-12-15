"""Discrete diffusion model architecture components and argument definitions."""

import math
import warnings
from collections import namedtuple
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import Wav2Vec2Model

from .backbones import create_backbone_adapter
from .modeling_dlm import AudioDownsampleBridge, project_audio_embeds_with_bridge
from .remasking import LearnedRemaskingMixin
from .syllable_length_predictor import (
    SyllableLengthPredictor,
    apply_length_training_mode,
    build_syllable_decode_samples,
    project_audio_for_length,
)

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


@dataclass
class DiscreteDiffusionModelArguments:
    """Arguments defining discrete diffusion model configuration."""

    num_diffusion_timesteps: int = field(
        default=50,
        metadata={"help": "number of total timesteps for this diffusion model"},
    )
    diffusion_type: str = field(
        default="absorbing", metadata={"help": "diffusion type"}
    )
    pretrained: str = field(default=None)
    cache_dir: str = field(default="/mnt/bn/research/cache")
    config: str = field(default=None)
    prefix_lm: bool = field(default=False, metadata={"help": "deprecated"})
    attention_strategy: str = field(default="full")
    vocab_pad_to_multiple: int = field(default=1)  # 64
    lora: bool = field(default=False, metadata={"help": "whether to traing with lora"})
    lora_target_modules: list[str] = field(default_factory=lambda: ["query", "value"])
    lora_alpha: float = field(default=16)
    lora_rank: int = field(default=16)
    lora_bias: str = field(default="none")
    lora_dropout: float = field(default=0)
    dataset_type: str = field(
        default="bilingual",
        init=False,
        metadata={
            "help": "dataset type: bilingual, speech_recognition, amr_parsing, etc."
        },
    )
    audio_encoder_name: str = field(
        default="UsefulSensors/moonshine-streaming-medium",
        init=False,
        metadata={"help": "pretrained audio encoder model name"},
    )
    pretrained_audio_encoder: bool = field(
        default=True,
        metadata={"help": "whether to load pretrained weights for the audio encoder"},
    )
    audio_fusion_strategy: str = field(
        default="prefix",
        metadata={"help": "fusion strategy: 'prefix' or 'deep_cross_attn'"},
    )
    tokenizer_type: str = field(
        default="auto",
        metadata={"help": "Tokenizer type: 'auto' or 'pruned'"},
    )
    use_modality_embedding: bool | None = field(
        default=None,
        metadata={
            "help": "Whether to add learned [2, hidden] modality embedding in prefix fusion."
        },
    )
    use_train_buffer: bool | None = field(
        default=None,
        metadata={
            "help": "Whether to append random MASK buffer slots after EOS. Defaults to True for pruned/ModernBERT, False for legacy XLM-R."
        },
    )
    train_buffer_ratio: float = field(
        default=0.25,
        metadata={"help": "Maximum buffer slot ratio relative to target length."},
    )
    train_buffer_min: int = field(
        default=4,
        metadata={"help": "Minimum upper bound on random buffer slots."},
    )
    # Internal switch copied from data_args in train.py.
    enable_streaming_architecture: bool = field(
        default=False,
        init=False,
        metadata={"help": "Set from data_args in train.py"},
    )
    # Streaming backbone config fields (parsed from JSON)
    num_ergodic_layers: int = field(
        default=6,
        metadata={"help": "Number of ergodic (position-free) layers"},
    )
    num_ergodic_cross_attn_layers: int = field(
        default=0,
        metadata={"help": "Number of last ergodic layers with cross-attention"},
    )
    ergodic_window_left: int = field(default=64)
    ergodic_window_right: int = field(default=16)
    num_position_layers: int = field(
        default=6,
        metadata={"help": "Number of position-aware (RoPE) layers"},
    )
    position_window_left: int = field(default=128)
    position_window_right: int = field(default=32)
    rope_theta: float = field(default=10000.0)
    active_window_size: int = field(default=64)
    frozen_cache_size: int = field(default=128)
    streaming_denoise_steps: int = field(default=3)
    freeze_confidence_threshold: float = field(default=0.92)
    remask_confidence_threshold: float = field(default=0.30)
    learned_remasking: bool = field(default=False)
    remask_training_stage: str = field(default="disabled")
    remask_threshold: float = field(default=0.5)
    remask_rollout_steps: int = field(default=20)
    remask_loss_weight: float = field(default=1.0)
    remask_reconstruction_weight: float = field(default=1.0)
    remask_special_token_ids: list[int] = field(default_factory=list)
    loss_weight_supported: float = field(default=2.0)
    loss_weight_unsupported: float = field(default=0.3)
    use_confidence_calibration: bool = field(default=True)
    max_chunk_tokens: int = field(default=32)
    num_queries: int = field(
        default=32, metadata={"help": "Number of Q-Former query tokens"}
    )
    num_resampler_layers: int = field(
        default=2, metadata={"help": "Number of Q-Former cross-attention layers"}
    )
    resampler_nhead: int = field(
        default=8, metadata={"help": "Number of attention heads in Q-Former"}
    )
    length_mode: str = field(
        default="legacy",
        metadata={"help": "Length prediction mode: 'legacy' or 'syllable'."},
    )
    max_syllables: int = field(
        default=128,
        metadata={"help": "Maximum Vietnamese syllable count class."},
    )
    max_target_len: int = field(
        default=128,
        metadata={"help": "Maximum English token count class."},
    )
    syllable_length_nhead: int = field(
        default=4,
        metadata={"help": "Number of attention heads in SyllableLengthPredictor."},
    )
    syllable_length_dropout: float = field(
        default=0.1,
        metadata={"help": "Dropout probability in SyllableLengthPredictor."},
    )
    skip_legacy_length_head: bool = field(
        default=False,
        metadata={
            "help": "Skip instantiating legacy length_trm and length_predictor when train_length is False."
        },
    )
    load_audio_encoder: bool = field(
        default=True,
        metadata={
            "help": "Load the audio encoder module. Set False when training exclusively on precomputed audio embeddings."
        },
    )
    audio_hidden_size: int | None = field(
        default=None,
        metadata={
            "help": "Precomputed audio embedding hidden dimension used when load_audio_encoder=False."
        },
    )
    modernbert_local_attention: int | None = field(
        default=None,
        metadata={
            "help": "Optional ModernBERT total sliding-window local attention span override (e.g. 1024)."
        },
    )
    audio_downsample_factor: int = field(
        default=1,
        metadata={"help": "Temporal audio downsampling factor (1 or 2)."},
    )
    audio_projector_type: str = field(
        default="linear",
        metadata={"help": "Audio projector type ('linear' or 'conv_mlp')."},
    )

    def __post_init__(self):
        """Handle backward compatibility warnings and attribute validation."""
        if self.prefix_lm:
            warnings.warn(
                'option prefix_lm is deprecated, use attention_strategy="prefix_lm" instead.',
                stacklevel=2,
            )
            self.attention_strategy = "prefix_lm"
        self.audio_downsample_factor = int(self.audio_downsample_factor)
        self.audio_projector_type = str(self.audio_projector_type)
        if self.audio_downsample_factor not in (1, 2):
            raise ValueError(
                f"audio_downsample_factor must be 1 or 2, got {self.audio_downsample_factor}"
            )
        if self.audio_projector_type not in ("linear", "conv_mlp"):
            raise ValueError(
                f"audio_projector_type must be 'linear' or 'conv_mlp', got {self.audio_projector_type!r}"
            )


class DiscreteDiffusionBase(LearnedRemaskingMixin, nn.Module):
    """Base class providing common discrete diffusion routines and sampling logic."""

    def __init__(self, args, tokenizer) -> None:
        """Initialize DiscreteDiffusionBase.

        Args:
            args: Model configuration arguments.
            tokenizer: Tokenizer instance for token IDs and decoding.
        """
        super().__init__()
        self.args = args
        self._length_training_stage = False

        self.tokenizer = tokenizer
        self.mask_id = tokenizer.mask_token_id
        assert self.mask_id is not None, "mask token not found in tokenizer"
        self.bos_id = tokenizer.bos_token_id
        assert self.bos_id is not None, "bos token not found in tokenizer"
        self.eos_id = tokenizer.eos_token_id
        assert self.eos_id is not None, "eos token not found in tokenizer"
        self.pad_id = tokenizer.pad_token_id
        assert self.pad_id is not None, "pad token not found in tokenizer"
        self.line_splitter_id = tokenizer.encode("\n", add_special_tokens=True)[-1]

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

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing on the underlying backbone model."""
        if hasattr(self, "backbone_adapter") and self.backbone_adapter is not None:
            self.backbone_adapter.gradient_checkpointing_enable()
        else:
            assert hasattr(self, "model"), "self.model is not set"
            self.model.gradient_checkpointing_enable()

    def _is_train_buffer_enabled(self) -> bool:
        """Return whether random MASK buffer slots are enabled for this model."""
        flag = getattr(self.args, "use_train_buffer", None)
        if flag is not None:
            return bool(flag)
        adapter = getattr(self, "backbone_adapter", None)
        return bool(
            getattr(self.args, "tokenizer_type", "auto") == "pruned"
            or (adapter is not None and adapter.model_type == "modernbert")
        )

    def _compute_buffer_length(self, given_length: int) -> int:
        """Compute deterministic inference buffer size from target length and config."""
        if not self._is_train_buffer_enabled():
            return 0
        ratio = float(getattr(self.args, "train_buffer_ratio", 0.25))
        min_slots = int(getattr(self.args, "train_buffer_min", 4))
        return max(min_slots, math.ceil(ratio * max(0, int(given_length))))

    def num_parameters(
        self, only_trainable: bool = False, exclude_shared: bool = False
    ) -> int:
        """Get number of (optionally, trainable or non-shared) parameters in the module."""
        return sum(
            p.numel()
            for p in self.parameters()
            if not only_trainable or p.requires_grad
        )

    def add_fake_layer(self):
        """Add a dummy parameter layer for compatibility with certain distributed/LoRA setups."""
        assert hasattr(self, "config"), (
            "could not infer embedding dimension because self.config is not found."
        )
        self.fake_layer = nn.Parameter(torch.zeros((self.config.hidden_size,)))

    def q_sample_coupled(self, x_0, t1, t2, maskable_mask):
        """Sample coupled noisy tokens at timesteps t1 and t2.

        Args:
            x_0: Clean token sequence tensor.
            t1: First timestep tensor.
            t2: Second timestep tensor.
            maskable_mask: Boolean mask indicating which tokens may be corrupted.

        Returns:
            Dictionary containing noisy sequences, timesteps, and mask indicators.
        """
        assert self.args.diffusion_type == "absorbing", (
            "we only support absorbing diffusion temporarily"
        )
        # partial mask: True for the part should not be mask
        t1_eq_t2_mask = t1 == t2
        t1, t2 = torch.maximum(t1, t2).float(), torch.minimum(t1, t2).float()

        # sample t1
        u = torch.rand_like(x_0, dtype=torch.float)
        t1_mask = (
            u < (t1 / self.args.num_diffusion_timesteps)[:, None]
        ) & maskable_mask
        x_t1 = x_0.masked_fill(t1_mask, self.mask_id)

        # sample t2
        u = torch.rand_like(x_0, dtype=torch.float)
        t2_mask = t1_mask & (u > ((t1 - t2) / t1)[:, None])
        u = torch.rand_like(x_0[t1_eq_t2_mask], dtype=torch.float)
        t2_mask[t1_eq_t2_mask] = (
            u < (t1[t1_eq_t2_mask] / self.args.num_diffusion_timesteps)[:, None]
        ) & (maskable_mask[t1_eq_t2_mask])
        x_t2 = x_0.masked_fill(t2_mask, self.mask_id)

        return {
            "x_t": torch.cat([x_t1, x_t2], dim=0),
            "t": torch.cat([t1, t2]),
            "mask_mask": torch.cat([t1_mask, t2_mask], dim=0),
        }

    # FIXME: to design a more flexible interface for canvas initialization!
    # The flexible version should only require source tokens and prompt formats!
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
        """Initialize decode state canvas for diffusion generation.

        Args:
            tokens: Input token sequence.
            partial_masks: Boolean mask for unmaskable tokens.
            prefix_masks: Prefix token indicators.
            oracle_length: Whether to use ground truth sequence length.
            length_beam: Beam size for sequence length search.
            mbr: Minimum Bayes Risk sample count.
            audio_features: Optional raw audio features for syllable length predictor.
            audio_attention_mask: Optional raw audio attention mask.
            precomputed_audio_embeds: Optional precomputed audio embeddings.
            precomputed_audio_mask: Optional precomputed audio frame mask.
            infer_buffer_ratio: Optional override for multiplicative buffer ratio.
            infer_buffer_min: Optional override for additive minimum buffer slots.

        Returns:
            Tuple of ``(partial_masks, decoder_out_t)`` containing initial canvas state.
        """
        # if tokens is None, set the length of prediction as maximum length
        # if tokens is not None, set the length of prediction as oracle length temporarily.
        # TODO: Handle length predition
        if tokens is None:
            raise NotImplementedError
        if (
            not oracle_length
            and getattr(self.args, "length_mode", "legacy") == "syllable"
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
                length = torch.min(
                    length_logits.topk(length_beam, dim=-1).indices + 1,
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
                length = torch.min(
                    length_logits.topk(length_beam, dim=-1).indices
                    + 1,  # at least one token
                    self.config.max_position_embeddings
                    - 2
                    - src_length[:, None]
                    - 1,  # max_length - src_length - eos
                )
                output_tokens = []
                for i, token in enumerate(inputs_tokens):
                    for b in range(length_beam):
                        for m in range(mbr):
                            output_tokens.append(
                                torch.cat(
                                    [
                                        token[: src_length[i]],
                                        torch.tensor(
                                            [self.mask_id] * length[i][b]
                                            + [self.eos_id]
                                        ).to(token),
                                    ]
                                )
                            )
                output_tokens = pad_sequence(
                    output_tokens, batch_first=True, padding_value=self.pad_id
                )
                output_mask = output_tokens.eq(self.mask_id)
                partial_masks = (
                    output_tokens.ne(self.mask_id)
                    & output_tokens.ne(self.eos_id)
                    & output_tokens.ne(self.pad_id)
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


class DiscreteDiffusionXLMRModel(DiscreteDiffusionBase):
    """Discrete diffusion model backed by XLM-RoBERTa architecture."""

    _is_tokenizer_index_correct = True

    def __init__(self, args, tokenizer, model) -> None:
        """Initialize DiscreteDiffusionXLMRModel.

        Args:
            args: Model configuration arguments.
            tokenizer: Tokenizer instance.
            model: Pretrained backbone model.
        """
        super().__init__(args, tokenizer)
        self.model = model
        self.config = model.config
        self.backbone_adapter = create_backbone_adapter(model)
        local_attn = getattr(args, "modernbert_local_attention", None)
        if local_attn is not None:
            if hasattr(self.backbone_adapter, "set_local_attention"):
                self.backbone_adapter.set_local_attention(int(local_attn))
            self.config.local_attention = int(local_attn)
            self.model.config.local_attention = int(local_attn)
        self.backbone_adapter.tie_weights()
        if args.lora:
            self.add_fake_layer()

        # Audio encoder (for speech_recognition, speech_translation, speech_translation_multitask, vi2en_mmbert)
        self.has_audio_encoder = getattr(args, "dataset_type", "bilingual") in [
            "speech_recognition",
            "speech_translation",
            "speech_translation_multitask",
            "vi2en_mmbert",
        ]
        if self.has_audio_encoder:
            load_audio_encoder = getattr(args, "load_audio_encoder", True)
            if load_audio_encoder:
                audio_encoder_name = getattr(
                    args, "audio_encoder_name", "facebook/mms-300m"
                )
                pretrained_audio_encoder = getattr(
                    args, "pretrained_audio_encoder", True
                )
                if "moonshine" in audio_encoder_name:
                    from transformers import MoonshineStreamingModel

                    if pretrained_audio_encoder:
                        moonshine_model = MoonshineStreamingModel.from_pretrained(
                            audio_encoder_name, cache_dir=args.cache_dir
                        )
                    else:
                        from transformers import AutoConfig

                        moonshine_config = AutoConfig.from_pretrained(
                            audio_encoder_name, cache_dir=args.cache_dir
                        )
                        moonshine_model = MoonshineStreamingModel(moonshine_config)
                    self.audio_encoder = moonshine_model.encoder
                else:
                    if pretrained_audio_encoder:
                        self.audio_encoder = Wav2Vec2Model.from_pretrained(
                            audio_encoder_name, cache_dir=args.cache_dir
                        )
                    else:
                        from transformers import AutoConfig

                        wav2vec2_config = AutoConfig.from_pretrained(
                            audio_encoder_name, cache_dir=args.cache_dir
                        )
                        self.audio_encoder = Wav2Vec2Model(wav2vec2_config)
                # Freeze the audio encoder
                for param in self.audio_encoder.parameters():
                    param.requires_grad = False
                self.audio_encoder.eval()

                audio_hidden_size = (
                    self.audio_encoder.config.hidden_size
                )  # 1024 for mms-300m
            else:
                audio_hidden_size = getattr(args, "audio_hidden_size", None)
                if audio_hidden_size is None or int(audio_hidden_size) <= 0:
                    raise ValueError(
                        "audio_hidden_size must be set to a positive integer when "
                        "load_audio_encoder=False."
                    )
                audio_hidden_size = int(audio_hidden_size)
                self.audio_encoder = None

            self.audio_projector = nn.Linear(audio_hidden_size, self.config.hidden_size)
            downsample_factor = int(getattr(args, "audio_downsample_factor", 1) or 1)
            projector_type = str(getattr(args, "audio_projector_type", "linear"))
            if downsample_factor == 2 and projector_type == "conv_mlp":
                self.audio_bridge = AudioDownsampleBridge(
                    audio_hidden_size, self.config.hidden_size
                )
            else:
                self.audio_bridge = None

            audio_fusion_strategy = getattr(args, "audio_fusion_strategy", "prefix")
            use_mod_emb = getattr(args, "use_modality_embedding", None)
            if use_mod_emb is None:
                use_mod_emb = self.backbone_adapter.model_type == "modernbert"
            if audio_fusion_strategy == "prefix" and use_mod_emb:
                self.modality_embedding = nn.Parameter(
                    torch.randn(2, self.config.hidden_size) * 0.02
                )
            else:
                self.modality_embedding = None

            # Streaming audio adapter (richer than simple projector: adds position embeddings + downsampling)
            if getattr(args, "enable_streaming_architecture", False):
                try:
                    from .streaming_audio_adapter import StreamingAudioAdapter
                except ImportError:
                    from streaming_audio_adapter import StreamingAudioAdapter
                self.audio_adapter = StreamingAudioAdapter(
                    audio_hidden_size=audio_hidden_size,
                    text_hidden_size=self.config.hidden_size,
                    max_frames_per_chunk=256,
                    use_downsample=True,
                )

                try:
                    from .audio_query_resampler import AudioQueryResampler
                except ImportError:
                    from audio_query_resampler import AudioQueryResampler
                self.audio_resampler = AudioQueryResampler(
                    hidden_size=self.config.hidden_size,
                    num_queries=getattr(args, "num_queries", 32),
                    num_layers=getattr(args, "num_resampler_layers", 2),
                    nhead=getattr(args, "resampler_nhead", 8),
                )

                # Build StreamingDiffusionBackbone for the streaming trainer
                try:
                    from .streaming_backbone import (
                        StreamingBackboneConfig,
                        StreamingDiffusionBackbone,
                    )
                except ImportError:
                    from streaming_backbone import (
                        StreamingBackboneConfig,
                        StreamingDiffusionBackbone,
                    )
                backbone_config = StreamingBackboneConfig(
                    backbone=getattr(args, "pretrained", "FacebookAI/xlm-roberta-base"),
                    num_hidden_layers=getattr(args, "num_ergodic_layers", 6)
                    + getattr(args, "num_position_layers", 6),
                    hidden_size=self.config.hidden_size,
                    num_attention_heads=self.config.num_attention_heads,
                    intermediate_size=self.config.intermediate_size,
                    num_ergodic_layers=getattr(args, "num_ergodic_layers", 6),
                    num_ergodic_cross_attn_layers=getattr(
                        args, "num_ergodic_cross_attn_layers", 0
                    ),
                    ergodic_window_left=getattr(args, "ergodic_window_left", 64),
                    ergodic_window_right=getattr(args, "ergodic_window_right", 16),
                    num_position_layers=getattr(args, "num_position_layers", 6),
                    position_window_left=getattr(args, "position_window_left", 128),
                    position_window_right=getattr(args, "position_window_right", 32),
                    rope_theta=getattr(args, "rope_theta", 10000.0),
                    active_window_size=getattr(args, "active_window_size", 64),
                    frozen_cache_size=getattr(args, "frozen_cache_size", 128),
                )
                self.backbone = StreamingDiffusionBackbone.from_pretrained_xlmr(
                    backbone_config,
                    vocab_size=self.config.vocab_size,
                    cache_dir=getattr(args, "cache_dir", None),
                )

                # Store streaming config attributes for trainer access
                self.num_diffusion_timesteps = getattr(
                    args, "num_diffusion_timesteps", 50
                )
                self.loss_weight_supported = getattr(args, "loss_weight_supported", 2.0)
                self.loss_weight_unsupported = getattr(
                    args, "loss_weight_unsupported", 0.3
                )
                self.use_confidence_calibration = getattr(
                    args, "use_confidence_calibration", False
                )

        else:
            self.audio_bridge = None
            self.modality_embedding = None

        # length predictor
        skip_legacy_length = bool(
            getattr(args, "skip_legacy_length_head", False)
        ) and not bool(getattr(args, "train_length", False))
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
        audio_fusion_strategy = getattr(args, "audio_fusion_strategy", "prefix")
        if self.has_audio_encoder and audio_fusion_strategy == "deep_cross_attn":
            if not hasattr(self.backbone_adapter, "enable_deep_cross_attn"):
                raise ValueError(
                    f"deep_cross_attn is not supported for backbone '{self.backbone_adapter.model_type}'"
                )
            self.backbone_adapter.enable_deep_cross_attn(self.config)

        # Add the streaming length predictor when the streaming architecture is enabled.
        if getattr(args, "enable_streaming_architecture", False):
            try:
                from .streaming_length_predictor import StreamingLengthPredictor
            except ImportError:
                from streaming_length_predictor import StreamingLengthPredictor
            self.streaming_length_predictor = StreamingLengthPredictor(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                max_output_tokens=getattr(args, "max_chunk_tokens", 32),
            )
            # Free unused original model to save VRAM and avoid unused parameters in optimizer
            del self.model
            self.model = None
            self.backbone_adapter = None

        if getattr(args, "length_mode", "legacy") == "syllable":
            self.syllable_length_predictor = SyllableLengthPredictor(
                hidden_size=self.config.hidden_size,
                max_syllables=getattr(args, "max_syllables", 128),
                max_target_len=getattr(args, "max_target_len", 128),
                nhead=getattr(args, "syllable_length_nhead", 4),
                dropout=getattr(args, "syllable_length_dropout", 0.1),
            )
        else:
            self.syllable_length_predictor = None

        self.init_remasker()

    def resize_token_embeddings(self, new_num_tokens):
        """Resize token embeddings in the underlying model and/or backbone."""
        if self.backbone_adapter is not None:
            return self.backbone_adapter.resize_token_embeddings(new_num_tokens)
        if self.model is not None:
            return self.model.resize_token_embeddings(new_num_tokens)
        # For streaming backbone path: resize word_embeddings and lm_head directly
        if hasattr(self, "backbone") and self.backbone is not None:
            old_embeddings = self.backbone.word_embeddings
            old_vocab_size, embedding_dim = old_embeddings.weight.shape
            if new_num_tokens == old_vocab_size:
                return old_embeddings
            # Create new embedding table with zeros for new rows
            new_embeddings = nn.Embedding(new_num_tokens, embedding_dim)
            new_embeddings.weight.data[:old_vocab_size] = old_embeddings.weight.data
            self.backbone.word_embeddings = new_embeddings
            # Resize lm_head Linear too
            old_lm_head = self.backbone.lm_head
            new_lm_head = nn.Linear(embedding_dim, new_num_tokens, bias=False)
            new_lm_head.weight.data[:old_vocab_size] = old_lm_head.weight.data[
                :old_vocab_size
            ]
            self.backbone.lm_head = new_lm_head
            # Re-tie weights
            self.backbone.lm_head.weight = self.backbone.word_embeddings.weight
            return self.backbone.word_embeddings
        return None

    def remove_redundant_embeddings(self, dictionary):
        """Trim embedding layers to match a smaller sub-vocabulary dictionary.

        Args:
            dictionary: Sub-vocabulary dictionary object.
        """
        assert self._is_tokenizer_index_correct
        self._is_tokenizer_index_correct = False

        tokenizer = self.tokenizer
        vocab = tokenizer.get_vocab()
        vocab[dictionary.bos_word] = tokenizer.bos_token_id
        vocab[dictionary.pad_word] = tokenizer.pad_token_id
        vocab[dictionary.eos_word] = tokenizer.eos_token_id
        vocab[dictionary.unk_word] = tokenizer.unk_token_id
        subdict2modeldict = []
        for i in range(len(dictionary)):
            token = dictionary[i]
            subdict2modeldict.append(vocab.get(token, tokenizer.unk_token_id))
        if not hasattr(self.backbone_adapter, "trim_embeddings"):
            raise NotImplementedError(
                f"remove_redundant_embeddings is not supported for backbone '{self.backbone_adapter.model_type}'"
            )
        self.backbone_adapter.trim_embeddings(
            subdict2modeldict, padding_idx=dictionary.pad()
        )

        self.mask_id = dictionary.mask_index
        self.bos_id = dictionary.bos()
        self.eos_id = dictionary.eos()
        self.pad_id = dictionary.pad()
        self.line_splitter_id = dictionary.index("\n")

    def forward_lm_head(self, features):
        """Pass hidden representations through the language model head.

        Args:
            features: Hidden features tensor.

        Returns:
            Logits tensor over vocabulary.
        """
        return self.backbone_adapter.lm_head(features)

    def forward_length(self, input_ids):
        """Predict length distribution logits for target sequence.

        Args:
            input_ids: Input tokens tensor.

        Returns:
            Logits tensor over possible output lengths.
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
        if not (~feature.isnan()).all():
            raise RuntimeError("NaN detected in length_trm features")
        length = attention_mask.sum(dim=-1)
        pooled_feature = (
            feature.masked_fill((attention_mask == 0)[:, :, None], 0).float().sum(1)
            / length[:, None]
        )
        # assert len(feature.size()) == 2
        length_logits = self.length_predictor(pooled_feature.to(feature))
        return length_logits

    def project_audio_embeds(
        self,
        raw_audio_embeds: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project raw audio embeddings through ``audio_projector`` and optional 2x bridge.

        Args:
            raw_audio_embeds: Raw 50 Hz audio embeddings ``(B, T, D)``.
            audio_mask: Optional frame validity mask ``(B, T)``.

        Returns:
            Tuple of ``(projected_audio_embeds, audio_attention_mask)``.
        """
        return project_audio_embeds_with_bridge(
            self, raw_audio_embeds, audio_mask=audio_mask
        )

    def _resolve_raw_and_project_audio(
        self,
        *,
        precomputed_audio_embeds: torch.Tensor | None = None,
        precomputed_audio_mask: torch.Tensor | None = None,
        audio_features: torch.Tensor | None = None,
        audio_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Encode raw waveforms when needed and route audio through ``project_audio_embeds``."""
        if not self.has_audio_encoder:
            return None, None
        if precomputed_audio_embeds is not None:
            return self.project_audio_embeds(
                precomputed_audio_embeds, audio_mask=precomputed_audio_mask
            )
        if audio_features is None:
            return None, None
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
            raw_audio_embeds = audio_outputs.last_hidden_state
        if audio_attention_mask is not None:
            if (
                hasattr(audio_outputs, "attention_mask")
                and audio_outputs.attention_mask is not None
            ):
                raw_audio_attn = audio_outputs.attention_mask.int()
            else:
                raw_audio_attn = self.audio_encoder._get_feature_vector_attention_mask(
                    raw_audio_embeds.size(1), audio_attention_mask
                ).int()
        else:
            raw_audio_attn = None
        return self.project_audio_embeds(raw_audio_embeds, audio_mask=raw_audio_attn)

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
        projected_audio_hidden=None,
        projected_audio_mask=None,
    ):
        """Execute forward pass of the model.

        Args:
            prev_output_tokens: Corrupted input token sequence.
            partial_mask: Mask of context/prefix tokens that cannot be masked.
            attention_mask: Attention mask for text tokens.
            loss_mask: Mask indicating which tokens contribute to loss.
            cache: Cached representations for generation.
            audio_features: Raw input audio features.
            audio_attention_mask: Mask for input audio features.
            precomputed_audio_embeds: Precomputed audio embedding representations.
            precomputed_audio_mask: Mask for precomputed audio representations.

            remask_only: Return error logits from a fresh candidate evaluation.
            remask_training_labels: Aligned labels for rollout supervision, if training.
            remask_supported: Positions supported by the currently visible audio.
            remask_rollout_kwargs: Optional older audio context for draft rollouts.
            projected_audio_hidden: Already projected audio for streaming training.
            projected_audio_mask: Valid positions in projected streaming audio.

        Returns:
            Logits tensor over vocabulary for each sequence position.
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
                projected_audio_hidden=projected_audio_hidden,
                projected_audio_mask=projected_audio_mask,
            )
        input_ids = prev_output_tokens
        if attention_mask is None:
            attention_mask = prev_output_tokens.ne(self.pad_id).int()

        # If using StreamingDiffusionBackbone, route forward pass through backbone directly
        if hasattr(self, "backbone") and self.backbone is not None:
            audio_embeds = projected_audio_hidden
            audio_attn = projected_audio_mask
            if audio_embeds is None:
                audio_embeds, audio_attn = self._resolve_raw_and_project_audio(
                    precomputed_audio_embeds=precomputed_audio_embeds,
                    precomputed_audio_mask=precomputed_audio_mask,
                    audio_features=audio_features,
                    audio_attention_mask=audio_attention_mask,
                )

            if (
                projected_audio_hidden is None
                and audio_embeds is not None
                and hasattr(self, "audio_resampler")
            ):
                audio_embeds = self.audio_resampler(audio_embeds, audio_mask=audio_attn)
                audio_attn = None

            logits, _ = self.backbone(
                input_ids=input_ids,
                audio_hidden=audio_embeds,
                attention_mask=attention_mask,
                audio_attention_mask=audio_attn,
                return_hidden_states=remask_only,
            )
            if remask_only:
                return self.remask_head(logits).squeeze(-1)
            logits = logits[loss_mask] if loss_mask is not None else logits
            return logits

        # Build text embeddings via backbone adapter
        embeddings = self.backbone_adapter.embed_tokens(input_ids)

        # a trick to avoid the confliction between peft's LoRA implemention and gradient checkpointing
        if (
            hasattr(self, "fake_layer")
            and self.training
            and getattr(self.args, "remask_training_stage", "disabled") != "detector"
        ):
            self.fake_layer.requires_grad = True
            embeddings = (
                embeddings + self.fake_layer * 0
            )  # trick to support lora + gradient checkpointing

        audio_fusion_strategy = getattr(self.args, "audio_fusion_strategy", "prefix")

        # Resolve audio features
        audio_embeds, audio_attn = self._resolve_raw_and_project_audio(
            precomputed_audio_embeds=precomputed_audio_embeds,
            precomputed_audio_mask=precomputed_audio_mask,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
        )
        T_audio = audio_embeds.size(1) if audio_embeds is not None else 0

        if audio_embeds is not None and hasattr(self, "audio_resampler"):
            audio_embeds = self.audio_resampler(audio_embeds, audio_mask=audio_attn)
            T_audio = audio_embeds.size(1)
            audio_attn = torch.ones(
                audio_embeds.size(0),
                T_audio,
                dtype=torch.int,
                device=audio_embeds.device,
            )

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

            if self.args.prefix_lm:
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
                    ).int()  # B, T, T
                    ext_mask = attention_mask[:, None, :].repeat(
                        1, attention_mask.size(-1), 1
                    )
                    ext_mask[partial_mask] = ext_partial_mask[partial_mask]
                    encode_mask = ext_mask
            else:
                encode_mask = combined_attention_mask

            outputs = self.backbone_adapter.encode(
                embeddings,
                attention_mask=encode_mask,
            )

            # Extract the text portion of the encoder outputs before the LM head
            if T_audio > 0:
                outputs = outputs[:, T_audio:]

        if not self.training and not torch.isfinite(outputs).all():
            outputs = torch.nan_to_num(outputs, nan=0.0)

        outputs = outputs[loss_mask] if loss_mask is not None else outputs
        if remask_only:
            return self.remask_head(outputs).squeeze(-1)
        return self.backbone_adapter.lm_head(outputs)
