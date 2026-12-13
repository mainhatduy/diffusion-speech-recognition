"""Wrapper around a Hugging Face tokenizer for a pruned vocabulary.

Maps token IDs between a pretrained base tokenizer (such as ``jhu-clsp/mmBERT-small``)
and a compact pruned vocabulary containing kept tokens and task special tokens.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import BatchEncoding, PreTrainedTokenizerBase

VOCAB_MAP_FILENAME = "vocab_map.json"
DEFAULT_TASK_TOKEN = "<vi_en>"


class PrunedTokenizer:
    """Tokenizer wrapper mapping a pretrained HF tokenizer to a pruned vocabulary.

    The wrapped base tokenizer handles text normalization, pre-tokenization,
    subword segmentation, and decoding, while ``PrunedTokenizer`` remaps token
    IDs between the base vocabulary and the compact pruned vocabulary.
    """

    def __init__(
        self,
        base_tokenizer: PreTrainedTokenizerBase,
        kept_old_ids: list[int],
        added_special_tokens: list[str] | None = None,
    ) -> None:
        """Initialize a PrunedTokenizer from a base tokenizer and kept IDs.

        Args:
            base_tokenizer: Original Hugging Face tokenizer instance.
            kept_old_ids: Sorted list of original token IDs to retain from the
                base vocabulary (excluding newly added special tokens).
            added_special_tokens: Optional list of extra special tokens (for
                example ``["<vi_en>"]``) appended to the pruned vocabulary.

        Raises:
            ValueError: If ``unk_token_id`` is missing or not in ``kept_old_ids``,
                or if ``kept_old_ids`` contains invalid or duplicate IDs.
        """
        self.base_tokenizer = base_tokenizer
        self.added_special_tokens = list(dict.fromkeys(added_special_tokens or []))

        if self.added_special_tokens:
            existing_extra = list(
                getattr(
                    self.base_tokenizer,
                    "additional_special_tokens",
                    getattr(self.base_tokenizer, "extra_special_tokens", []),
                )
                or []
            )
            base_vocab = self.base_tokenizer.get_vocab()
            missing_added = [
                tok for tok in self.added_special_tokens if tok not in base_vocab
            ]
            if missing_added:
                merged_extra = list(dict.fromkeys(existing_extra + missing_added))
                self.base_tokenizer.add_special_tokens(
                    {"additional_special_tokens": merged_extra}
                )

        if len(kept_old_ids) != len(set(kept_old_ids)):
            raise ValueError("kept_old_ids must not contain duplicate IDs.")
        self.kept_old_ids = [int(idx) for idx in kept_old_ids]

        orig_unk_id = self.base_tokenizer.unk_token_id
        if orig_unk_id is None:
            raise ValueError("base_tokenizer must define an unk_token_id.")

        # Append added special tokens after the kept original vocabulary IDs.
        added_old_ids: list[int] = []
        for tok in self.added_special_tokens:
            old_id = self.base_tokenizer.convert_tokens_to_ids(tok)
            if old_id is None or old_id == orig_unk_id:
                raise ValueError(
                    f"Added special token '{tok}' could not be resolved in base_tokenizer."
                )
            if old_id not in self.kept_old_ids and old_id not in added_old_ids:
                added_old_ids.append(int(old_id))

        self.new_to_old: list[int] = self.kept_old_ids + added_old_ids
        if len(self.new_to_old) != len(set(self.new_to_old)):
            raise ValueError("Duplicate old token IDs found in pruned vocabulary.")

        temp_old_to_new = {
            old_id: new_id for new_id, old_id in enumerate(self.new_to_old)
        }
        if orig_unk_id not in temp_old_to_new:
            raise ValueError(
                f"unk_token_id ({orig_unk_id}) must be included in kept_old_ids."
            )

        self._unk_token_id = temp_old_to_new[orig_unk_id]

        base_len = len(self.base_tokenizer)
        max_old_id = max(base_len - 1, max(self.new_to_old, default=0))
        self._old_to_new_table: list[int] = [self._unk_token_id] * (max_old_id + 1)
        for new_id, old_id in enumerate(self.new_to_old):
            self._old_to_new_table[old_id] = new_id

        self.old_to_new: dict[int, int] = {
            old_id: self._old_to_new_table[old_id] for old_id in range(max_old_id + 1)
        }

        # Build pruned token <-> ID lookup tables.
        old_id_to_token = {
            idx: tok for tok, idx in self.base_tokenizer.get_vocab().items()
        }
        self._vocab: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}
        for new_id, old_id in enumerate(self.new_to_old):
            tok = old_id_to_token.get(old_id)
            if tok is None:
                tok = self.base_tokenizer.convert_ids_to_tokens(old_id)
            self._vocab[tok] = new_id
            self._id_to_token[new_id] = tok

        self._pad_token_id = self._map_optional_special_id(
            self.base_tokenizer.pad_token_id
        )
        self._mask_token_id = self._map_optional_special_id(
            self.base_tokenizer.mask_token_id
        )
        self._bos_token_id = self._map_optional_special_id(
            self.base_tokenizer.bos_token_id
        )
        self._eos_token_id = self._map_optional_special_id(
            self.base_tokenizer.eos_token_id
        )
        self._cls_token_id = self._map_optional_special_id(
            self.base_tokenizer.cls_token_id
        )
        self._sep_token_id = self._map_optional_special_id(
            self.base_tokenizer.sep_token_id
        )

        base_additional = getattr(
            self.base_tokenizer, "additional_special_tokens", None
        )
        if base_additional is None:
            base_additional = getattr(self.base_tokenizer, "extra_special_tokens", [])
        self._additional_special_tokens: list[str] = list(
            dict.fromkeys(list(base_additional or []) + self.added_special_tokens)
        )

    def _map_optional_special_id(self, old_id: int | None) -> int | None:
        """Map an optional base special token ID into the pruned ID space."""
        if old_id is None:
            return None
        if old_id not in self.old_to_new:
            raise ValueError(
                f"Special token ID {old_id} is missing from the pruned vocabulary."
            )
        mapped = self.old_to_new[old_id]
        if mapped == self._unk_token_id and old_id != self.base_tokenizer.unk_token_id:
            raise ValueError(
                f"Special token ID {old_id} was mapped to unk_token_id instead of being kept."
            )
        return mapped

    def _map_old_id(self, old_id: int) -> int:
        """Map a single base vocabulary token ID to its pruned vocabulary ID."""
        if 0 <= old_id < len(self._old_to_new_table):
            return self._old_to_new_table[old_id]
        return self._unk_token_id

    def _map_old_ids(self, ids: Any) -> Any:
        """Recursively map nested lists of base token IDs to pruned token IDs."""
        if isinstance(ids, list):
            if not ids:
                return []
            if isinstance(ids[0], list):
                return [[self._map_old_id(i) for i in seq] for seq in ids]
            return [self._map_old_id(i) for i in ids]
        return self._map_old_id(int(ids))

    def _to_old_id_list(self, token_ids: Any) -> list[int]:
        """Convert tensor, array, int, or sequence of pruned IDs to base token IDs."""
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        elif isinstance(token_ids, np.ndarray):
            token_ids = token_ids.tolist()

        if isinstance(token_ids, int):
            token_ids = [token_ids]

        vocab_len = len(self.new_to_old)
        old_ids: list[int] = []
        for new_id in token_ids:
            idx = int(new_id)
            if idx < 0 or idx >= vocab_len:
                raise ValueError(
                    f"Pruned token ID {idx} is out of range [0, {vocab_len - 1}]."
                )
            old_ids.append(self.new_to_old[idx])
        return old_ids

    @property
    def mask_token_id(self) -> int | None:
        """Return the mask token ID in the pruned vocabulary."""
        return self._mask_token_id

    @property
    def pad_token_id(self) -> int | None:
        """Return the pad token ID in the pruned vocabulary."""
        return self._pad_token_id

    @property
    def bos_token_id(self) -> int | None:
        """Return the beginning-of-sequence token ID in the pruned vocabulary."""
        return self._bos_token_id

    @property
    def eos_token_id(self) -> int | None:
        """Return the end-of-sequence token ID in the pruned vocabulary."""
        return self._eos_token_id

    @property
    def unk_token_id(self) -> int:
        """Return the unknown token ID in the pruned vocabulary."""
        return self._unk_token_id

    @property
    def cls_token_id(self) -> int | None:
        """Return the classification token ID in the pruned vocabulary."""
        return self._cls_token_id

    @property
    def sep_token_id(self) -> int | None:
        """Return the separator token ID in the pruned vocabulary."""
        return self._sep_token_id

    @property
    def pad_token(self) -> str | None:
        """Return the pad token string."""
        return self.base_tokenizer.pad_token

    @property
    def bos_token(self) -> str | None:
        """Return the beginning-of-sequence token string."""
        return self.base_tokenizer.bos_token

    @property
    def eos_token(self) -> str | None:
        """Return the end-of-sequence token string."""
        return self.base_tokenizer.eos_token

    @property
    def unk_token(self) -> str | None:
        """Return the unknown token string."""
        return self.base_tokenizer.unk_token

    @property
    def mask_token(self) -> str | None:
        """Return the mask token string."""
        return self.base_tokenizer.mask_token

    @property
    def cls_token(self) -> str | None:
        """Return the classification token string."""
        return self.base_tokenizer.cls_token

    @property
    def sep_token(self) -> str | None:
        """Return the separator token string."""
        return self.base_tokenizer.sep_token

    @property
    def additional_special_tokens(self) -> list[str]:
        """Return the list of additional special token strings."""
        return list(self._additional_special_tokens)

    @property
    def all_special_tokens(self) -> list[str]:
        """Return all special token strings in the pruned vocabulary."""
        tokens = list(self.base_tokenizer.all_special_tokens)
        for tok in self._additional_special_tokens:
            if tok not in tokens:
                tokens.append(tok)
        return tokens

    @property
    def all_special_ids(self) -> list[int]:
        """Return all special token IDs in the pruned vocabulary."""
        ids: list[int] = []
        for old_id in self.base_tokenizer.all_special_ids:
            new_id = self._map_old_id(old_id)
            if new_id not in ids:
                ids.append(new_id)
        for tok in self._additional_special_tokens:
            if tok in self._vocab:
                new_id = self._vocab[tok]
                if new_id not in ids:
                    ids.append(new_id)
        return ids

    @property
    def vocab_size(self) -> int:
        """Return the pruned vocabulary size."""
        return len(self.new_to_old)

    @property
    def model_max_length(self) -> int:
        """Return the base tokenizer's maximum sequence length."""
        return self.base_tokenizer.model_max_length

    @model_max_length.setter
    def model_max_length(self, value: int) -> None:
        """Set the base tokenizer's maximum sequence length."""
        self.base_tokenizer.model_max_length = value

    @property
    def padding_side(self) -> str:
        """Return the base tokenizer's padding side."""
        return self.base_tokenizer.padding_side

    @padding_side.setter
    def padding_side(self, value: str) -> None:
        """Set the base tokenizer's padding side."""
        self.base_tokenizer.padding_side = value

    @property
    def truncation_side(self) -> str:
        """Return the base tokenizer's truncation side."""
        return self.base_tokenizer.truncation_side

    @truncation_side.setter
    def truncation_side(self, value: str) -> None:
        """Set the base tokenizer's truncation side."""
        self.base_tokenizer.truncation_side = value

    @property
    def is_fast(self) -> bool:
        """Return whether the underlying base tokenizer is Rust-backed fast."""
        return bool(getattr(self.base_tokenizer, "is_fast", False))

    def __len__(self) -> int:
        """Return total number of tokens in the pruned vocabulary."""
        return len(self.new_to_old)

    def get_vocab(self) -> dict[str, int]:
        """Return a mapping from token string to pruned token ID."""
        return dict(self._vocab)

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int] | None:
        """Convert a token string or list of tokens to pruned vocabulary IDs.

        Args:
            tokens: Single token string or list of token strings.

        Returns:
            Corresponding pruned token ID(s), or ``unk_token_id`` for unknown
            or pruned tokens.
        """
        if tokens is None:
            return None
        if isinstance(tokens, str):
            if tokens in self._vocab:
                return self._vocab[tokens]
            old_id = self.base_tokenizer.convert_tokens_to_ids(tokens)
            if old_id is None:
                return self._unk_token_id
            return self._map_old_id(int(old_id))
        return [self.convert_tokens_to_ids(tok) for tok in tokens]  # type: ignore[misc]

    def convert_ids_to_tokens(
        self, ids: int | list[int], skip_special_tokens: bool = False
    ) -> str | list[str]:
        """Convert a pruned token ID or list of IDs back to token strings.

        Args:
            ids: Single pruned token ID or list of pruned token IDs.
            skip_special_tokens: Whether to omit special tokens from list output.

        Returns:
            Corresponding token string or list of token strings.
        """
        if isinstance(ids, (int, np.integer)):
            old_id = self._to_old_id_list([int(ids)])[0]
            return self.base_tokenizer.convert_ids_to_tokens(old_id)
        old_ids = self._to_old_id_list(ids)
        return self.base_tokenizer.convert_ids_to_tokens(
            old_ids, skip_special_tokens=skip_special_tokens
        )

    def __call__(
        self,
        text: str | list[str] | list[int] | None = None,
        text_pair: str | list[str] | None = None,
        add_special_tokens: bool = True,
        padding: bool | str = False,
        truncation: bool | str | None = None,
        max_length: int | None = None,
        stride: int = 0,
        is_split_into_words: bool = False,
        pad_to_multiple_of: int | None = None,
        return_tensors: str | None = None,
        return_token_type_ids: bool | None = None,
        return_attention_mask: bool | None = None,
        return_overflowing_tokens: bool = False,
        return_special_tokens_mask: bool = False,
        return_offsets_mapping: bool = False,
        return_length: bool = False,
        verbose: bool = True,
        **kwargs: Any,
    ) -> BatchEncoding:
        """Tokenize input text(s) and remap IDs to the pruned vocabulary.

        Supports Hugging Face options such as ``padding``, ``truncation``,
        ``max_length``, ``add_special_tokens``, and ``return_tensors``.
        """
        call_kwargs: dict[str, Any] = {
            "text": text,
            "text_pair": text_pair,
            "add_special_tokens": add_special_tokens,
            "padding": padding,
            "truncation": truncation,
            "max_length": max_length,
            "stride": stride,
            "is_split_into_words": is_split_into_words,
            "pad_to_multiple_of": pad_to_multiple_of,
            "return_tensors": return_tensors,
            "return_overflowing_tokens": return_overflowing_tokens,
            "return_special_tokens_mask": return_special_tokens_mask,
            "return_offsets_mapping": return_offsets_mapping,
            "return_length": return_length,
            "verbose": verbose,
        }
        if return_token_type_ids is not None:
            call_kwargs["return_token_type_ids"] = return_token_type_ids
        if return_attention_mask is not None:
            call_kwargs["return_attention_mask"] = return_attention_mask
        call_kwargs.update(kwargs)

        encoding = self.base_tokenizer(**call_kwargs)
        ids = encoding["input_ids"]
        table_len = len(self._old_to_new_table)
        if isinstance(ids, torch.Tensor):
            table_t = torch.tensor(
                self._old_to_new_table, dtype=ids.dtype, device=ids.device
            )
            in_range = (ids >= 0) & (ids < table_len)
            safe_ids = ids.clamp(0, table_len - 1)
            encoding["input_ids"] = torch.where(
                in_range, table_t[safe_ids], torch.full_like(ids, self._unk_token_id)
            )
        elif isinstance(ids, np.ndarray):
            table_np = np.asarray(self._old_to_new_table, dtype=ids.dtype)
            in_range = (ids >= 0) & (ids < table_len)
            safe_ids = np.clip(ids, 0, table_len - 1)
            encoding["input_ids"] = np.where(
                in_range, table_np[safe_ids], self._unk_token_id
            )
        else:
            encoding["input_ids"] = self._map_old_ids(ids)
        return encoding

    def encode(
        self,
        text: str | list[str] | list[int],
        text_pair: str | list[str] | None = None,
        add_special_tokens: bool = True,
        padding: bool | str = False,
        truncation: bool | str | None = None,
        max_length: int | None = None,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> list[int] | Any:
        """Encode input text into pruned vocabulary token IDs.

        Args:
            text: Input text or pre-tokenized word sequence.
            text_pair: Optional second sequence for pair encoding.
            add_special_tokens: Whether to include model special tokens.
            padding: Padding strategy forwarded to the base tokenizer.
            truncation: Truncation strategy forwarded to the base tokenizer.
            max_length: Optional maximum sequence length.
            return_tensors: Optional tensor type (``"pt"`` or ``"np"``).
            **kwargs: Additional keyword arguments passed to ``base_tokenizer.encode``.

        Returns:
            List of pruned token IDs, or a 2D tensor/array when ``return_tensors``
            is specified.
        """
        old_ids = self.base_tokenizer.encode(
            text=text,
            text_pair=text_pair,
            add_special_tokens=add_special_tokens,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=None,
            **kwargs,
        )
        new_ids = self._map_old_ids(old_ids)
        if return_tensors == "pt":
            return torch.tensor([new_ids], dtype=torch.long)
        if return_tensors == "np":
            return np.asarray([new_ids], dtype=np.int64)
        if return_tensors is not None:
            raise ValueError(f"Unsupported return_tensors value: {return_tensors!r}")
        return new_ids

    def decode(
        self,
        token_ids: int | list[int] | np.ndarray | torch.Tensor,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        **kwargs: Any,
    ) -> str:
        """Decode a sequence of pruned token IDs back into text.

        Args:
            token_ids: Pruned token IDs as a list, NumPy array, or PyTorch tensor.
            skip_special_tokens: Whether to strip special tokens from output.
            clean_up_tokenization_spaces: Whether to clean spacing artifacts.
            **kwargs: Additional arguments forwarded to ``base_tokenizer.decode``.

        Returns:
            Decoded text string.
        """
        old_ids = self._to_old_id_list(token_ids)
        return self.base_tokenizer.decode(
            old_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    def batch_decode(
        self,
        sequences: list[list[int]] | np.ndarray | torch.Tensor,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Decode a batch of pruned token ID sequences into text strings.

        Args:
            sequences: Batch of pruned token ID sequences.
            skip_special_tokens: Whether to strip special tokens from outputs.
            clean_up_tokenization_spaces: Whether to clean spacing artifacts.
            **kwargs: Additional arguments forwarded to ``base_tokenizer.batch_decode``.

        Returns:
            List of decoded text strings.
        """
        if isinstance(sequences, torch.Tensor):
            sequences_iter = sequences.detach().cpu().tolist()
        elif isinstance(sequences, np.ndarray):
            sequences_iter = sequences.tolist()
        else:
            sequences_iter = sequences

        old_sequences = [self._to_old_id_list(seq) for seq in sequences_iter]
        return self.base_tokenizer.batch_decode(
            old_sequences,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )

    def save_pretrained(
        self, save_directory: str | os.PathLike[str], **kwargs: Any
    ) -> tuple[str, ...]:
        """Save base tokenizer files and ``vocab_map.json`` to a directory.

        Args:
            save_directory: Target directory where tokenizer files are saved.
            **kwargs: Additional arguments passed to ``base_tokenizer.save_pretrained``.

        Returns:
            Tuple of file paths written, including ``vocab_map.json``.
        """
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        saved_files = tuple(
            self.base_tokenizer.save_pretrained(str(save_dir), **kwargs)
        )

        vocab_map = {
            "version": 1,
            "kept_old_ids": self.kept_old_ids,
            "added_special_tokens": self.added_special_tokens,
            "new_to_old": self.new_to_old,
            "old_to_new": {str(k): v for k, v in self.old_to_new.items()},
            "unk_token_id": self._unk_token_id,
            "pruned_vocab_size": len(self.new_to_old),
        }
        vocab_map_path = save_dir / VOCAB_MAP_FILENAME
        with open(vocab_map_path, "w", encoding="utf-8") as f:
            json.dump(vocab_map, f, ensure_ascii=False, indent=2)

        return (*saved_files, str(vocab_map_path))

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | os.PathLike[str], **kwargs: Any
    ) -> PrunedTokenizer:
        """Load a saved ``PrunedTokenizer`` from a local folder or Hub repo.

        Args:
            pretrained_model_name_or_path: Directory path or Hugging Face repo ID.
            **kwargs: Additional arguments forwarded to ``AutoTokenizer.from_pretrained``
                and ``hf_hub_download``.

        Returns:
            Reconstructed ``PrunedTokenizer`` instance.

        Raises:
            FileNotFoundError: If ``vocab_map.json`` cannot be found locally or on Hub.
        """
        base_tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )
        local_dir = Path(pretrained_model_name_or_path)
        local_map_path = local_dir / VOCAB_MAP_FILENAME
        if local_map_path.is_file():
            vocab_map_path = str(local_map_path)
        else:
            hub_kwargs = {
                key: kwargs[key]
                for key in (
                    "cache_dir",
                    "force_download",
                    "local_files_only",
                    "revision",
                    "token",
                )
                if key in kwargs
            }
            vocab_map_path = hf_hub_download(
                repo_id=str(pretrained_model_name_or_path),
                filename=VOCAB_MAP_FILENAME,
                **hub_kwargs,
            )

        with open(vocab_map_path, encoding="utf-8") as f:
            vocab_map = json.load(f)

        return cls(
            base_tokenizer=base_tokenizer,
            kept_old_ids=vocab_map["kept_old_ids"],
            added_special_tokens=vocab_map.get("added_special_tokens", []),
        )
