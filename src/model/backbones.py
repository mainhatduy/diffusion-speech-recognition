"""Backbone adapter abstractions for discrete diffusion models.

Provides a unified interface over MaskedLM backbones (such as XLM-RoBERTa and
ModernBERT) so discrete diffusion wrappers can embed tokens, run the encoder
from ``inputs_embeds``, project hidden states through the LM head, and manage
weight tying and embedding resizing without hardcoding backbone internals.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn
from transformers.utils import is_flash_attn_2_available


def preferred_modernbert_attn_implementation(is_cuda: bool) -> str:
    """Return the attention backend for ModernBERT on the target device.

    Args:
        is_cuda: Whether tensors reside on a CUDA device.

    Returns:
        ``"flash_attention_2"`` when ``flash_attn`` is installed and running on
        CUDA; otherwise ``"sdpa"``.
    """
    if is_cuda and is_flash_attn_2_available():
        return "flash_attention_2"
    return "sdpa"


class BackboneAdapter(ABC):
    """Abstract adapter exposing a uniform interface over MaskedLM backbones."""

    def __init__(self, model: nn.Module) -> None:
        """Initialize the adapter around a Hugging Face MaskedLM model.

        Args:
            model: Underlying ``AutoModelForMaskedLM`` instance.
        """
        self.model = model

    @property
    def model_type(self) -> str:
        """Return the Hugging Face ``model_type`` string."""
        return str(getattr(self.model.config, "model_type", ""))

    @property
    def hidden_size(self) -> int:
        """Return the backbone hidden dimension."""
        return int(self.model.config.hidden_size)

    @property
    def vocab_size(self) -> int:
        """Return the backbone vocabulary size."""
        return int(self.model.config.vocab_size)

    @property
    @abstractmethod
    def tied_weights_keys(self) -> dict[str, str]:
        """Return ``{target_param: source_param}`` tied weight names on ``model``."""

    @abstractmethod
    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed input token IDs into hidden-size vectors.

        For RoPE backbones (such as ModernBERT), this returns word embeddings
        only without position embeddings. For learned-position backbones (such
        as XLM-RoBERTa), this preserves the backbone's embedding block.

        Args:
            input_ids: Token ID tensor of shape ``(batch, seq_len)``.

        Returns:
            Embedded tensor of shape ``(batch, seq_len, hidden_size)``.
        """

    @abstractmethod
    def encode(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run the backbone encoder starting from ``inputs_embeds``.

        Args:
            inputs_embeds: Input embeddings of shape ``(batch, seq_len, hidden_size)``.
            attention_mask: Padding mask of shape ``(batch, seq_len)`` (or 3D mask
                for legacy prefix-LM XLM-RoBERTa attention).
            **kwargs: Optional backbone-specific encoder arguments.

        Returns:
            Encoder ``last_hidden_state`` of shape ``(batch, seq_len, hidden_size)``.
        """

    @abstractmethod
    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project encoder hidden states to vocabulary logits.

        Args:
            hidden: Hidden states tensor of shape ``(..., hidden_size)``.

        Returns:
            Vocabulary logits tensor of shape ``(..., vocab_size)``.
        """

    def resize_token_embeddings(self, new_num_tokens: int):
        """Resize the backbone input and output token embeddings."""
        resized = self.model.resize_token_embeddings(new_num_tokens)
        self.tie_weights()
        return resized

    def gradient_checkpointing_enable(self) -> None:
        """Enable gradient checkpointing on the underlying backbone."""
        self.model.gradient_checkpointing_enable()

    @abstractmethod
    def tie_weights(self) -> None:
        """Tie input and output embedding weights when configured."""

    def get_input_embeddings(self) -> nn.Module:
        """Return the backbone input embedding module."""
        return self.model.get_input_embeddings()

    def get_output_embeddings(self) -> nn.Module:
        """Return the backbone output projection module."""
        return self.model.get_output_embeddings()

    def fix_tied_weights_in_state_dict(
        self, state_dict: dict[str, torch.Tensor], prefix: str = "model."
    ) -> None:
        """Restore empty tied weights in legacy checkpoints before loading.

        Args:
            state_dict: Loaded checkpoint state dictionary (modified in-place).
            prefix: Attribute prefix under which ``self.model`` is stored.
        """
        return


class XLMRobertaAdapter(BackboneAdapter):
    """Backbone adapter for XLM-RoBERTa / RoBERTa MaskedLM models."""

    @property
    def tied_weights_keys(self) -> dict[str, str]:
        """Return tied weight mapping relative to ``XLMRobertaForMaskedLM``."""
        if not getattr(self.model.config, "tie_word_embeddings", True):
            return {}
        return {
            "lm_head.decoder.weight": "roberta.embeddings.word_embeddings.weight",
            "lm_head.decoder.bias": "lm_head.bias",
        }

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute full XLM-RoBERTa text embeddings (word + position + norm + drop)."""
        return self.model.roberta.embeddings(
            input_ids=input_ids,
            position_ids=None,
            token_type_ids=None,
            inputs_embeds=None,
            past_key_values_length=0,
        )

    def encode(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Encode embeddings using RoBERTa attention masks and encoder layers."""
        encoder_hidden_states = kwargs.get("encoder_hidden_states")
        encoder_attention_mask = kwargs.get("encoder_attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones(
                inputs_embeds.shape[:2],
                dtype=torch.int,
                device=inputs_embeds.device,
            )
        attention_mask_converted, _ = self.model.roberta._create_attention_masks(
            attention_mask=attention_mask,
            encoder_attention_mask=None,
            embedding_output=inputs_embeds,
            encoder_hidden_states=None,
            past_key_values=None,
        )
        encoder_outputs = self.model.roberta.encoder(
            inputs_embeds,
            attention_mask=attention_mask_converted,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            past_key_values=None,
            use_cache=False,
            position_ids=None,
        )
        return encoder_outputs.last_hidden_state

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply the RoBERTa MLM prediction head."""
        return self.model.lm_head(hidden)

    def tie_weights(self) -> None:
        """Tie RoBERTa decoder weight and bias to input embeddings and head bias."""
        if getattr(self.model.config, "tie_word_embeddings", True):
            self.model.lm_head.decoder.weight = (
                self.model.roberta.embeddings.word_embeddings.weight
            )
            if hasattr(self.model.lm_head, "bias"):
                self.model.lm_head.decoder.bias = self.model.lm_head.bias

    def enable_deep_cross_attn(self, config) -> None:
        """Replace RoBERTa encoder layers with ``CrossAttnRobertaEncoder``."""
        try:
            from .cross_attn_roberta import CrossAttnRobertaEncoder
        except ImportError:
            from cross_attn_roberta import CrossAttnRobertaEncoder

        new_encoder = CrossAttnRobertaEncoder(config)
        new_encoder.load_state_dict(
            self.model.roberta.encoder.state_dict(), strict=False
        )
        self.model.roberta.encoder = new_encoder

    def trim_embeddings(
        self, subdict_to_model_ids: list[int], padding_idx: int
    ) -> None:
        """Trim word embeddings and LM head decoder to a sub-vocabulary mapping."""
        idx_tensor = torch.tensor(
            subdict_to_model_ids,
            dtype=torch.long,
            device=self.model.roberta.embeddings.word_embeddings.weight.device,
        )
        ori_emb_weight = self.model.roberta.embeddings.word_embeddings.weight
        ori_dec_weight = self.model.lm_head.decoder.weight
        ori_dec_bias = self.model.lm_head.decoder.bias

        new_emb_weight = ori_emb_weight[idx_tensor]
        new_dec_weight = ori_dec_weight[idx_tensor]
        new_dec_bias = ori_dec_bias[idx_tensor]

        self.model.roberta.embeddings.word_embeddings = nn.Embedding.from_pretrained(
            new_emb_weight, freeze=False, padding_idx=padding_idx
        )
        new_out_linear = nn.Linear(new_dec_weight.size(0), new_dec_weight.size(1))
        new_out_linear.weight.data = new_dec_weight
        new_out_linear.bias.data = new_dec_bias
        self.model.lm_head.decoder = new_out_linear

    def fix_tied_weights_in_state_dict(
        self, state_dict: dict[str, torch.Tensor], prefix: str = "model."
    ) -> None:
        """Populate empty ``lm_head.decoder.weight`` tensors from word embeddings."""
        dec_key = f"{prefix}lm_head.decoder.weight"
        emb_key = f"{prefix}roberta.embeddings.word_embeddings.weight"
        if (
            dec_key in state_dict
            and emb_key in state_dict
            and state_dict[dec_key].shape == torch.Size([0])
        ):
            state_dict[dec_key] = state_dict[emb_key]


class ModernBertAdapter(BackboneAdapter):
    """Backbone adapter for ModernBERT MaskedLM models."""

    def __init__(self, model: nn.Module) -> None:
        """Initialize the ModernBERT adapter and select attention backend."""
        super().__init__(model)
        first_param = next(model.parameters(), None)
        is_cuda = bool(first_param is not None and first_param.is_cuda)
        self.model.config._attn_implementation = (
            preferred_modernbert_attn_implementation(is_cuda)
        )

    @property
    def tied_weights_keys(self) -> dict[str, str]:
        """Return tied weight mapping relative to ``ModernBertForMaskedLM``."""
        if not getattr(self.model.config, "tie_word_embeddings", True):
            return {}
        return {"decoder.weight": "model.embeddings.tok_embeddings.weight"}

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return raw token embeddings without position embeddings (RoPE is in layers)."""
        return self.model.model.embeddings.tok_embeddings(input_ids)

    def encode(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Encode ``inputs_embeds`` through ModernBERT norm/dropout and RoPE layers.

        ``ModernBertModel`` runs ``self.embeddings(inputs_embeds=inputs_embeds)``,
        applying ``ModernBertEmbeddings.norm`` and ``ModernBertEmbeddings.drop``
        before passing through the RoPE attention layers (SDPA or FlashAttention-2).
        """
        if kwargs.get("encoder_hidden_states") is not None:
            raise ValueError(
                "ModernBertAdapter does not support cross-attention; use prefix fusion."
            )
        self.model.config._attn_implementation = (
            preferred_modernbert_attn_implementation(inputs_embeds.is_cuda)
        )
        outputs = self.model.model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
        )
        return outputs.last_hidden_state

    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Apply ModernBERT prediction head and vocabulary decoder."""
        return self.model.decoder(self.model.head(hidden))

    def tie_weights(self) -> None:
        """Tie ModernBERT decoder weights to input token embeddings."""
        if getattr(self.model.config, "tie_word_embeddings", True):
            self.model.tie_weights()

    def fix_tied_weights_in_state_dict(
        self, state_dict: dict[str, torch.Tensor], prefix: str = "model."
    ) -> None:
        """Populate empty ``decoder.weight`` tensors from token embeddings."""
        dec_key = f"{prefix}decoder.weight"
        emb_key = f"{prefix}model.embeddings.tok_embeddings.weight"
        if (
            dec_key in state_dict
            and emb_key in state_dict
            and state_dict[dec_key].shape == torch.Size([0])
        ):
            state_dict[dec_key] = state_dict[emb_key]


_ADAPTER_REGISTRY: dict[str, type[BackboneAdapter]] = {
    "xlm-roberta": XLMRobertaAdapter,
    "roberta": XLMRobertaAdapter,
    "camembert": XLMRobertaAdapter,
    "modernbert": ModernBertAdapter,
}


def create_backbone_adapter(model: nn.Module) -> BackboneAdapter:
    """Instantiate the appropriate ``BackboneAdapter`` from ``model.config.model_type``.

    Args:
        model: Underlying Hugging Face MaskedLM model.

    Returns:
        Configured ``BackboneAdapter`` instance.

    Raises:
        ValueError: If ``model.config.model_type`` is not supported.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    adapter_cls = _ADAPTER_REGISTRY.get(model_type)
    if adapter_cls is None:
        raise ValueError(
            f"Unsupported backbone model_type={model_type!r}. "
            f"Supported types: {sorted(_ADAPTER_REGISTRY)}"
        )
    return adapter_cls(model)
