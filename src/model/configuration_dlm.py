"""Configuration classes for discrete diffusion models."""

from transformers import AutoConfig, PretrainedConfig


class DiscreteDiffusionConfig(PretrainedConfig):
    """Configuration class to store the configuration of a DiscreteDiffusionModel."""

    model_type = "discrete_diffusion"

    def __init__(
        self,
        backbone_config=None,
        num_diffusion_timesteps=50,
        diffusion_type="absorbing",
        attention_strategy="full",
        vocab_pad_to_multiple=1,
        lora=False,
        lora_target_modules=None,
        lora_alpha=16,
        lora_rank=16,
        lora_bias="none",
        lora_dropout=0,
        mask_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        argmax_decoding=True,  # Default to True for deterministic inference
        pretrained_audio_encoder=False,
        audio_fusion_strategy="prefix",
        tokenizer_type="auto",
        use_modality_embedding=None,
        use_train_buffer=False,
        train_buffer_ratio=0.25,
        train_buffer_min=4,
        length_mode="legacy",
        max_syllables=128,
        max_target_len=128,
        syllable_length_nhead=4,
        syllable_length_dropout=0.1,
        infer_buffer_ratio=0.1,
        infer_buffer_min=2,
        length_coverage_target=0.97,
        skip_legacy_length_head=False,
        load_audio_encoder=True,
        audio_hidden_size=None,
        modernbert_local_attention=None,
        audio_downsample_factor=1,
        audio_projector_type="linear",
        # === Streaming-specific fields ===
        num_ergodic_layers=6,
        ergodic_window_left=64,
        ergodic_window_right=16,
        num_position_layers=6,
        position_window_left=128,
        position_window_right=32,
        rope_theta=10000.0,
        active_window_size=64,
        frozen_cache_size=128,
        streaming_denoise_steps=3,
        freeze_confidence_threshold=0.92,
        remask_confidence_threshold=0.30,
        learned_remasking=False,
        remask_training_stage="disabled",
        remask_threshold=0.5,
        remask_rollout_steps=20,
        remask_loss_weight=1.0,
        remask_reconstruction_weight=1.0,
        remask_special_token_ids=None,
        loss_weight_supported=2.0,
        loss_weight_unsupported=0.3,
        use_confidence_calibration=True,
        audio_chunk_duration=2.0,
        audio_overlap_duration=0.5,
        **kwargs,
    ):
        """Initialize DiscreteDiffusionConfig.

        Args:
            backbone_config: Backbone model configuration.
            num_diffusion_timesteps: Total number of diffusion timesteps.
            diffusion_type: Type of diffusion process.
            attention_strategy: Attention strategy ('full', 'local', etc.).
            vocab_pad_to_multiple: Pad vocabulary size to multiple of this.
            lora: Whether to use LoRA fine-tuning.
            lora_target_modules: Module names to apply LoRA to.
            lora_alpha: Scaling factor for LoRA.
            lora_rank: Rank of LoRA update matrices.
            lora_bias: LoRA bias configuration.
            lora_dropout: Dropout probability for LoRA layers.
            mask_token_id: Mask token identifier.
            bos_token_id: Beginning-of-sequence token ID.
            eos_token_id: End-of-sequence token ID.
            pad_token_id: Padding token ID.
            argmax_decoding: Whether to use argmax decoding.
            pretrained_audio_encoder: Whether audio encoder is pretrained.
            audio_fusion_strategy: Strategy for audio conditioning fusion.
            tokenizer_type: Tokenizer type ('auto' or 'pruned').
            use_modality_embedding: Whether to add learned [2, hidden] modality embedding.
            use_train_buffer: Whether to use random MASK buffer slots after EOS.
            train_buffer_ratio: Maximum buffer length ratio relative to target length.
            train_buffer_min: Minimum upper bound on buffer slots when enabled.
            length_mode: Length prediction mode ('legacy' or 'syllable').
            max_syllables: Maximum Vietnamese syllable count class for syllable mode.
            max_target_len: Maximum English target token count class for syllable mode.
            syllable_length_nhead: Number of attention heads in SyllableLengthPredictor.
            syllable_length_dropout: Dropout probability in SyllableLengthPredictor.
            infer_buffer_ratio: Multiplicative inference canvas buffer ratio.
            infer_buffer_min: Additive minimum inference canvas buffer slots.
            length_coverage_target: Coverage target used for dev buffer calibration.
            skip_legacy_length_head: Whether to omit legacy ``length_trm`` and ``length_predictor`` modules.
            load_audio_encoder: Whether to load the audio encoder (set False for precomputed-only training).
            audio_hidden_size: Hidden dimension of precomputed audio embeddings when ``load_audio_encoder`` is False.
            modernbert_local_attention: Optional ModernBERT total sliding-window attention span override.
            audio_downsample_factor: Temporal audio downsampling factor (``1`` or ``2``).
            audio_projector_type: Audio projector architecture (``"linear"`` or ``"conv_mlp"``).
            num_ergodic_layers: Number of ergodic layers in streaming backbone.
            ergodic_window_left: Left context window for ergodic attention.
            ergodic_window_right: Right context window for ergodic attention.
            num_position_layers: Number of position-aware layers.
            position_window_left: Left context window for position-aware attention.
            position_window_right: Right context window for position-aware attention.
            rope_theta: Base period for rotary embeddings.
            active_window_size: Size of active streaming window.
            frozen_cache_size: Size of frozen context cache.
            streaming_denoise_steps: Denoising steps per chunk in streaming.
            freeze_confidence_threshold: Threshold to freeze tokens.
            remask_confidence_threshold: Threshold to remask low-confidence tokens.
            learned_remasking: Enable the learned error classifier and decoding policy.
            remask_training_stage: One of disabled, detector (frozen generator), joint.
            remask_threshold: Probability threshold for requesting token revision.
            remask_rollout_steps: Number of fresh generator rollout states per batch.
            remask_loss_weight: Multiplier for error classification loss.
            remask_reconstruction_weight: Multiplier for post-remask generator loss.
            remask_special_token_ids: Additional task and structural IDs to exclude.
            loss_weight_supported: Loss multiplier for supported tokens.
            loss_weight_unsupported: Loss multiplier for unsupported tokens.
            use_confidence_calibration: Whether to calibrate confidence.
            audio_chunk_duration: Audio chunk duration in seconds.
            audio_overlap_duration: Audio overlap duration in seconds.
            **kwargs: Additional keyword arguments passed to PretrainedConfig.
        """
        super().__init__(**kwargs)
        self.backbone_config = backbone_config
        self.num_diffusion_timesteps = num_diffusion_timesteps
        self.diffusion_type = diffusion_type
        self.attention_strategy = attention_strategy
        self.vocab_pad_to_multiple = vocab_pad_to_multiple
        self.lora = lora
        self.lora_target_modules = (
            lora_target_modules
            if lora_target_modules is not None
            else ["query", "value"]
        )
        self.lora_alpha = lora_alpha
        self.lora_rank = lora_rank
        self.lora_bias = lora_bias
        self.lora_dropout = lora_dropout
        self.mask_token_id = mask_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.argmax_decoding = argmax_decoding
        self.pretrained_audio_encoder = pretrained_audio_encoder
        self.audio_fusion_strategy = audio_fusion_strategy
        self.tokenizer_type = tokenizer_type
        self.use_modality_embedding = use_modality_embedding
        self.use_train_buffer = use_train_buffer
        self.train_buffer_ratio = train_buffer_ratio
        self.train_buffer_min = train_buffer_min
        self.length_mode = length_mode
        self.max_syllables = max_syllables
        self.max_target_len = max_target_len
        self.syllable_length_nhead = syllable_length_nhead
        self.syllable_length_dropout = syllable_length_dropout
        self.infer_buffer_ratio = infer_buffer_ratio
        self.infer_buffer_min = infer_buffer_min
        self.length_coverage_target = length_coverage_target
        self.skip_legacy_length_head = skip_legacy_length_head
        self.load_audio_encoder = load_audio_encoder
        self.audio_hidden_size = audio_hidden_size
        self.modernbert_local_attention = (
            int(modernbert_local_attention)
            if modernbert_local_attention is not None
            else None
        )
        self.audio_downsample_factor = int(audio_downsample_factor)
        self.audio_projector_type = str(audio_projector_type)
        if self.audio_downsample_factor not in (1, 2):
            raise ValueError(
                f"audio_downsample_factor must be 1 or 2, got {self.audio_downsample_factor}"
            )
        if self.audio_projector_type not in ("linear", "conv_mlp"):
            raise ValueError(
                f"audio_projector_type must be 'linear' or 'conv_mlp', got {self.audio_projector_type!r}"
            )

        # Streaming fields
        self.num_ergodic_layers = num_ergodic_layers
        self.ergodic_window_left = ergodic_window_left
        self.ergodic_window_right = ergodic_window_right
        self.num_position_layers = num_position_layers
        self.position_window_left = position_window_left
        self.position_window_right = position_window_right
        self.rope_theta = rope_theta
        self.active_window_size = active_window_size
        self.frozen_cache_size = frozen_cache_size
        self.streaming_denoise_steps = streaming_denoise_steps
        self.freeze_confidence_threshold = freeze_confidence_threshold
        self.remask_confidence_threshold = remask_confidence_threshold
        self.learned_remasking = learned_remasking
        self.remask_training_stage = remask_training_stage
        self.remask_threshold = remask_threshold
        self.remask_rollout_steps = remask_rollout_steps
        self.remask_loss_weight = remask_loss_weight
        self.remask_reconstruction_weight = remask_reconstruction_weight
        self.remask_special_token_ids = remask_special_token_ids or []
        self.loss_weight_supported = loss_weight_supported
        self.loss_weight_unsupported = loss_weight_unsupported
        self.use_confidence_calibration = use_confidence_calibration
        self.audio_chunk_duration = audio_chunk_duration
        self.audio_overlap_duration = audio_overlap_duration

        if backbone_config is None:
            self.backbone_config = AutoConfig.from_pretrained(
                "FacebookAI/xlm-roberta-large"
            ).to_dict()
        elif isinstance(backbone_config, PretrainedConfig):
            self.backbone_config = backbone_config.to_dict()
        else:
            self.backbone_config = backbone_config

        # Expose backbone attributes
        self.hidden_size = self.backbone_config.get("hidden_size", 1024)
        self.num_attention_heads = self.backbone_config.get("num_attention_heads", 16)
        self.intermediate_size = self.backbone_config.get("intermediate_size", 4096)
        self.max_position_embeddings = self.backbone_config.get(
            "max_position_embeddings", 514
        )
        self.tie_word_embeddings = self.backbone_config.get("tie_word_embeddings", True)
        self.vocab_size = self.backbone_config.get("vocab_size", 250002)
