"""Streaming and local Parquet dataset reader for vi-to-en mmBERT diffusion training."""

from __future__ import annotations

import glob
import json
import logging
import math
import os
import random

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download, list_repo_files
from torch.utils.data import IterableDataset


class StreamingVi2EnMmBertDataset(IterableDataset):
    """Dataset reading ``vietspeech-vi2en-mmbert`` Parquet shards for training and eval.

    Builds the ModernBERT prefix-fusion token layout:
        ``[<vi_en>] [BOS] target [EOS] [buffer slots] [PAD...]``
    where ``[buffer slots]`` are ``k ~ Uniform{0, ..., buffer_max}`` positions
    with ``PAD`` labels that remain maskable during diffusion training.
    """

    def __init__(
        self,
        args,
        hf_dataset,
        tokenizer,
        vi_en_token_id: int,
        save_dtype=np.float16,
        is_train: bool = True,
        buffer_size: int = 1000,
        max_samples: int | None = None,
        use_train_buffer: bool = True,
        train_buffer_ratio: float = 0.25,
        train_buffer_min: int = 4,
        seed: int = 42,
        group_by_length: bool = False,
        length_group_batch_size: int = 64,
        length_group_pool_batches: int = 16,
        extra_hf_dataset=None,
        extra_save_dtype=np.float16,
        extra_data_mix_ratio: float | None = None,
        stitch_prob_2: float | None = None,
        stitch_prob_3: float | None = None,
        stitch_max_audio_frames: int | None = None,
        stitch_pause_min_frames: int | None = None,
        stitch_pause_max_frames: int | None = None,
        allow_extra_mix: bool | None = None,
        allow_stitch: bool | None = None,
    ) -> None:
        """Initialize the vi-to-en mmBERT dataset.

        Args:
            args: Data configuration arguments.
            hf_dataset: Hugging Face dataset or iterable dataset yielding Parquet rows.
            tokenizer: Tokenizer instance (typically ``PrunedTokenizer``).
            vi_en_token_id: Token ID for ``<vi_en>``.
            save_dtype: Numpy dtype used to store ``embedding_bytes``.
            is_train: Whether this split is for training (enables shuffle & buffer).
            buffer_size: Shuffle buffer size for streaming training.
            max_samples: Optional maximum number of samples to yield.
            use_train_buffer: Whether to append random MASK buffer slots after EOS.
            train_buffer_ratio: Upper-bound ratio of buffer slots to target length.
            train_buffer_min: Minimum upper bound on buffer slots when enabled.
            seed: Random seed for shuffling and buffer length sampling.
            group_by_length: Whether to buffer and group samples by
                ``(audio_len + target_len)`` before yielding batches.
            length_group_batch_size: Per-device batch size for bucket slicing.
            length_group_pool_batches: Number of batches to sort per pool.
            extra_hf_dataset: Optional secondary streaming dataset for multi-domain mixing.
            extra_save_dtype: Numpy dtype for ``extra_hf_dataset`` embedding bytes.
            extra_data_mix_ratio: Probability of drawing a raw item from ``extra_hf_dataset``.
            stitch_prob_2: Probability of stitching 2 consecutive utterances during training.
            stitch_prob_3: Probability of stitching 3 consecutive utterances during training.
            stitch_max_audio_frames: Maximum 50 Hz audio frames allowed for stitched items.
            stitch_pause_min_frames: Minimum zero-frame pause gap inserted between utterances.
            stitch_pause_max_frames: Maximum zero-frame pause gap inserted between utterances.
            allow_extra_mix: Optional override enabling ``extra_hf_dataset`` mixing
                when ``is_train`` is False (e.g. deterministic dev splits).
            allow_stitch: Optional override enabling multi-utterance stitching
                when ``is_train`` is False (e.g. deterministic dev splits).
        """
        super().__init__()
        self.args = args
        self.hf_dataset = hf_dataset
        self.tokenizer = tokenizer
        self.vi_en_token_id = int(vi_en_token_id)
        self.save_dtype = save_dtype
        self.is_train = is_train
        self.max_length = int(getattr(args, "max_length", 128))
        self.buffer_size = int(buffer_size)
        self.max_samples = max_samples
        self.use_train_buffer = bool(use_train_buffer)
        self.train_buffer_ratio = float(train_buffer_ratio)
        self.train_buffer_min = int(train_buffer_min)
        self.seed = int(seed)
        self.group_by_length = bool(group_by_length)
        self.length_group_batch_size = max(1, int(length_group_batch_size))
        self.length_group_pool_batches = max(1, int(length_group_pool_batches))
        self.extra_hf_dataset = extra_hf_dataset
        self.extra_save_dtype = extra_save_dtype
        self.extra_data_mix_ratio = float(
            getattr(args, "extra_data_mix_ratio", 0.0)
            if extra_data_mix_ratio is None
            else extra_data_mix_ratio
        )
        self.stitch_prob_2 = float(
            getattr(args, "stitch_prob_2", 0.0)
            if stitch_prob_2 is None
            else stitch_prob_2
        )
        self.stitch_prob_3 = float(
            getattr(args, "stitch_prob_3", 0.0)
            if stitch_prob_3 is None
            else stitch_prob_3
        )
        self.stitch_max_audio_frames = int(
            getattr(args, "stitch_max_audio_frames", 900)
            if stitch_max_audio_frames is None
            else stitch_max_audio_frames
        )
        self.stitch_pause_min_frames = int(
            getattr(args, "stitch_pause_min_frames", 4)
            if stitch_pause_min_frames is None
            else stitch_pause_min_frames
        )
        self.stitch_pause_max_frames = int(
            getattr(args, "stitch_pause_max_frames", 16)
            if stitch_pause_max_frames is None
            else stitch_pause_max_frames
        )
        self.allow_extra_mix = (
            bool(self.is_train) if allow_extra_mix is None else bool(allow_extra_mix)
        )
        self.allow_stitch = (
            bool(self.is_train) if allow_stitch is None else bool(allow_stitch)
        )
        self._epoch = 0

    def _sample_buffer_len(
        self, target_len: int, max_room: int, rng: random.Random
    ) -> int:
        """Sample random training buffer length ``k ~ Uniform{0, ..., buffer_max}``."""
        if not (self.is_train and self.use_train_buffer) or max_room <= 0:
            return 0
        buffer_max = max(
            self.train_buffer_min,
            math.ceil(self.train_buffer_ratio * target_len),
        )
        upper = min(buffer_max, max_room)
        if upper <= 0:
            return 0
        return rng.randint(0, upper)

    def _parse_raw_row(self, row: dict, save_dtype=None) -> dict | None:
        """Decode and validate a single Parquet row before stitching or buffer sampling."""
        dtype = self.save_dtype if save_dtype is None else save_dtype
        embedding_bytes = row["embedding_bytes"]
        shape = row.get("shape")
        audio_arr = np.frombuffer(embedding_bytes, dtype=dtype)
        if audio_arr.size == 0:
            return None
        if shape is not None and len(shape) > 0:
            audio_arr = audio_arr.reshape(shape)
        else:
            audio_len = int(row.get("audio_length", len(audio_arr) // 768))
            if audio_len <= 0:
                return None
            audio_arr = audio_arr.reshape(audio_len, -1)
        if audio_arr.ndim != 2 or audio_arr.shape[0] <= 0 or audio_arr.shape[1] <= 0:
            return None
        audio_f32 = audio_arr.astype(np.float32)
        if not np.isfinite(audio_f32).all():
            return None
        audio_embeds_tensor = torch.from_numpy(audio_f32)

        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id

        tgt = [int(x) for x in row.get("en_input_ids", [])]
        if tgt and tgt[0] == bos_id:
            tgt = tgt[1:]
        if tgt and tgt[-1] == eos_id:
            tgt = tgt[:-1]
        if not tgt:
            return None

        src_length = 2  # [<vi_en>, BOS]
        if src_length + len(tgt) + 1 > self.max_length:
            return None

        raw_syl = row.get("vi_syllable_count")
        if raw_syl is not None:
            vi_syllable_count = int(raw_syl)
        else:
            vi_text = str(row.get("vi_text") or "").strip()
            vi_syllable_count = len(vi_text.split()) if vi_text else 0
        raw_en_count = row.get("en_token_count")
        en_token_count = int(raw_en_count) if raw_en_count is not None else len(tgt)

        return {
            "audio_embeds": audio_embeds_tensor,
            "tgt": tgt,
            "vi_syllable_count": vi_syllable_count,
            "en_token_count": en_token_count,
            "en_text": row.get("en_text"),
        }

    def _build_sample_from_raw(
        self, raw_item: dict, sample_counter: int, rng: random.Random
    ) -> dict:
        """Finalize token layout, random MASK buffer slots, and sample dict."""
        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id

        tgt = raw_item["tgt"]
        src = [self.vi_en_token_id, bos_id]
        src_length = len(src)
        max_room = self.max_length - (src_length + len(tgt) + 1)
        k = self._sample_buffer_len(len(tgt), max_room, rng)
        buffer_slots = [pad_id] * k

        concatenated = src + tgt + [eos_id] + buffer_slots
        active_length = len(concatenated)
        target_tgt = [bos_id] + tgt + [eos_id]

        return {
            "id": sample_counter,
            "source": torch.tensor(concatenated, dtype=torch.long),
            "target": torch.tensor(target_tgt, dtype=torch.long),
            "src_length": src_length,
            "active_length": active_length,
            "precomputed_audio_embeds": raw_item["audio_embeds"],
            "vi_syllable_count": raw_item["vi_syllable_count"],
            "en_token_count": raw_item["en_token_count"],
        }

    def _merge_segments_if_fits(
        self, segments: list[dict], pauses: list[int]
    ) -> dict | None:
        """Attempt to stitch ``segments`` separated by ``pauses`` within budgets.

        Returns ``None`` if total audio frames exceed ``stitch_max_audio_frames``
        or the re-tokenized English target exceeds ``max_length``.
        """
        if len(segments) == 1:
            return segments[0]

        total_frames = sum(int(s["audio_embeds"].size(0)) for s in segments) + sum(
            pauses
        )
        if total_frames > self.stitch_max_audio_frames:
            return None

        texts: list[str] = []
        for seg in segments:
            raw_en = seg.get("en_text")
            if raw_en is not None and str(raw_en).strip():
                txt = str(raw_en).strip()
            else:
                txt = str(
                    self.tokenizer.decode(seg["tgt"], skip_special_tokens=True)
                ).strip()
            if txt:
                texts.append(txt)
        merged_text = " ".join(texts).strip()
        if not merged_text:
            return None

        merged_tgt = [
            int(x) for x in self.tokenizer.encode(merged_text, add_special_tokens=False)
        ]
        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id
        if merged_tgt and merged_tgt[0] == bos_id:
            merged_tgt = merged_tgt[1:]
        if merged_tgt and merged_tgt[-1] == eos_id:
            merged_tgt = merged_tgt[:-1]
        if not merged_tgt or (2 + len(merged_tgt) + 1) > self.max_length:
            return None

        dim = int(segments[0]["audio_embeds"].size(-1))
        parts: list[torch.Tensor] = []
        for idx, seg in enumerate(segments):
            parts.append(seg["audio_embeds"])
            if idx < len(pauses) and pauses[idx] > 0:
                parts.append(torch.zeros((pauses[idx], dim), dtype=torch.float32))
        merged_audio = torch.cat(parts, dim=0)

        return {
            "audio_embeds": merged_audio,
            "tgt": merged_tgt,
            "vi_syllable_count": sum(int(s["vi_syllable_count"]) for s in segments),
            "en_token_count": len(merged_tgt) + 1,
            "en_text": merged_text,
        }

    def _process_row(
        self, row: dict, sample_counter: int, rng: random.Random
    ) -> dict | None:
        """Convert a Parquet row into model/collator tensors."""
        raw_item = self._parse_raw_row(row)
        if raw_item is None:
            return None
        return self._build_sample_from_raw(raw_item, sample_counter, rng)

    @staticmethod
    def _flush_length_pool(
        pool: list[dict], batch_size: int, rng: random.Random
    ) -> list[dict]:
        """Sort pooled samples by ``(audio_len + target_len)`` and shuffle batches."""
        pool.sort(
            key=lambda s: (
                int(s["precomputed_audio_embeds"].size(0)) + int(s["active_length"])
            )
        )
        batches = [pool[i : i + batch_size] for i in range(0, len(pool), batch_size)]
        rng.shuffle(batches)
        ordered: list[dict] = []
        for batch in batches:
            ordered.extend(batch)
        return ordered

    def _resolve_worker_sample_cap(self) -> int | None:
        """Split ``max_samples`` across active DataLoader workers without exceeding total."""
        if self.max_samples is None:
            return None
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            return self.max_samples
        n_shards = getattr(self.hf_dataset, "n_shards", worker_info.num_workers)
        active_workers = min(worker_info.num_workers, max(1, int(n_shards)))
        if worker_info.id >= active_workers:
            return 0
        base, rem = divmod(self.max_samples, active_workers)
        return base + (1 if worker_info.id < rem else 0)

    def _iter_shuffled_rows(self, dataset_stream, rng: random.Random):
        """Yield rows through a reservoir shuffle buffer without collapsing HF shards."""
        if not (self.is_train and self.buffer_size > 1):
            yield from dataset_stream
            return
        buf: list[dict] = []
        for row in dataset_stream:
            if len(buf) < self.buffer_size:
                buf.append(row)
                continue
            idx = rng.randrange(len(buf))
            yield buf[idx]
            buf[idx] = row
        rng.shuffle(buf)
        yield from buf

    def _iter_mixed_raw_items(self, base_seed: int, rng: random.Random):
        """Yield parsed raw items, optionally interleaving primary and extra shards."""
        primary_iter = iter(self._iter_shuffled_rows(self.hf_dataset, rng))
        use_extra = (
            self.allow_extra_mix
            and self.extra_hf_dataset is not None
            and self.extra_data_mix_ratio > 0.0
        )
        if not use_extra:
            for row in primary_iter:
                item = self._parse_raw_row(row, save_dtype=self.save_dtype)
                if item is not None:
                    yield item
            return

        mix_ratio = min(1.0, max(0.0, self.extra_data_mix_ratio))
        extra_cycle = 0

        def _new_extra_iter():
            nonlocal extra_cycle
            extra_rng = random.Random(base_seed + 10007 + extra_cycle * 1009)
            extra_cycle += 1
            return iter(self._iter_shuffled_rows(self.extra_hf_dataset, extra_rng))

        if mix_ratio >= 1.0:
            for row in _new_extra_iter():
                item = self._parse_raw_row(row, save_dtype=self.extra_save_dtype)
                if item is not None:
                    yield item
            return

        extra_iter = _new_extra_iter()
        extra_available = True
        extra_yielded_in_cycle = 0

        while True:
            if extra_available and rng.random() < mix_ratio:
                row = None
                while extra_available:
                    try:
                        row = next(extra_iter)
                        extra_yielded_in_cycle += 1
                        break
                    except StopIteration:
                        if extra_yielded_in_cycle == 0:
                            extra_available = False
                            break
                        extra_yielded_in_cycle = 0
                        extra_iter = _new_extra_iter()
                if row is not None:
                    item = self._parse_raw_row(row, save_dtype=self.extra_save_dtype)
                    if item is not None:
                        yield item
                    continue
            try:
                row = next(primary_iter)
            except StopIteration:
                break
            item = self._parse_raw_row(row, save_dtype=self.save_dtype)
            if item is not None:
                yield item

    def _iter_stitched_raw_items(self, raw_items_iter, rng: random.Random):
        """Optionally stitch 2-3 consecutive utterances within frame/token budgets."""
        do_stitch = self.allow_stitch and (
            self.stitch_prob_2 > 0.0 or self.stitch_prob_3 > 0.0
        )
        if not do_stitch:
            yield from raw_items_iter
            return

        pause_min = max(0, self.stitch_pause_min_frames)
        pause_max = max(pause_min, self.stitch_pause_max_frames)
        carry: dict | None = None

        while True:
            if carry is not None:
                first = carry
                carry = None
            else:
                try:
                    first = next(raw_items_iter)
                except StopIteration:
                    break

            u = rng.random()
            if u < self.stitch_prob_3:
                target_k = 3
            elif u < self.stitch_prob_3 + self.stitch_prob_2:
                target_k = 2
            else:
                target_k = 1

            if (
                target_k == 1
                or int(first["audio_embeds"].size(0)) >= self.stitch_max_audio_frames
            ):
                yield first
                continue

            group = [first]
            pauses: list[int] = []
            merged_current = first
            while len(group) < target_k:
                try:
                    nxt = next(raw_items_iter)
                except StopIteration:
                    break
                pause = rng.randint(pause_min, pause_max)
                candidate = self._merge_segments_if_fits(
                    group + [nxt], pauses + [pause]
                )
                if candidate is None:
                    carry = nxt
                    break
                group.append(nxt)
                pauses.append(pause)
                merged_current = candidate

            yield merged_current

    def __iter__(self):
        """Stream rows from the dataset, yielding processed samples."""
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        epoch = self._epoch
        self._epoch += 1
        # Keep non-training (e.g. mixed/stitched dev) streams deterministic across passes.
        base_seed = (
            self.seed + worker_id + epoch * 997
            if self.is_train
            else self.seed + worker_id
        )
        rng = random.Random(base_seed)
        worker_cap = self._resolve_worker_sample_cap()
        if worker_cap == 0:
            return

        raw_stream = self._iter_mixed_raw_items(base_seed, rng)
        item_stream = self._iter_stitched_raw_items(raw_stream, rng)

        use_length_grouping = (
            self.is_train
            and self.group_by_length
            and self.length_group_batch_size > 1
            and self.length_group_pool_batches > 1
        )
        pool_size = self.length_group_batch_size * self.length_group_pool_batches
        pool: list[dict] = []

        yielded = 0
        for sample_counter, raw_item in enumerate(item_stream, 1):
            sample = self._build_sample_from_raw(raw_item, sample_counter, rng)
            if use_length_grouping:
                pool.append(sample)
                if len(pool) >= pool_size:
                    for item in self._flush_length_pool(
                        pool, self.length_group_batch_size, rng
                    ):
                        yield item
                        yielded += 1
                        if worker_cap is not None and yielded >= worker_cap:
                            return
                    pool.clear()
            else:
                yield sample
                yielded += 1
                if worker_cap is not None and yielded >= worker_cap:
                    return

        if use_length_grouping and pool:
            for item in self._flush_length_pool(
                pool, self.length_group_batch_size, rng
            ):
                yield item
                yielded += 1
                if worker_cap is not None and yielded >= worker_cap:
                    return

    @staticmethod
    def _resolve_buffer_settings(args, model_args=None) -> tuple[bool, float, int]:
        """Resolve training buffer configuration from model/data arguments."""
        use_buf = getattr(args, "use_train_buffer", None)
        if use_buf is None and model_args is not None:
            use_buf = getattr(model_args, "use_train_buffer", None)
        if use_buf is None:
            use_buf = True

        ratio = getattr(
            model_args if model_args is not None else args,
            "train_buffer_ratio",
            getattr(args, "train_buffer_ratio", 0.25),
        )
        min_slots = getattr(
            model_args if model_args is not None else args,
            "train_buffer_min",
            getattr(args, "train_buffer_min", 4),
        )
        return bool(use_buf), float(ratio), int(min_slots)

    @staticmethod
    def _resolve_source_and_dtype(args):
        """Resolve local data directory (or HF repo) and embedding ``save_dtype``."""
        hf_token = getattr(args, "hf_token", None) or os.getenv("HF_TOKEN")
        local_dir = getattr(args, "precomputed_data_dir", "") or ""
        if (
            not local_dir
            and getattr(args, "data_path", "")
            and os.path.exists(args.data_path)
        ):
            local_dir = args.data_path

        save_dtype = np.float16
        if local_dir and os.path.exists(local_dir):
            meta_path = os.path.join(local_dir, "metadata.json")
            if os.path.isfile(meta_path):
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                save_dtype = (
                    np.float16
                    if meta.get("save_dtype", "float16") == "float16"
                    else np.float32
                )
            return local_dir, None, hf_token, save_dtype

        repo_id = getattr(
            args, "streaming_repo_id", "aiai-laboratory/vietspeech-vi2en-mmbert"
        )
        try:
            meta_file = hf_hub_download(
                repo_id=repo_id,
                filename="metadata.json",
                repo_type="dataset",
                token=hf_token,
            )
            with open(meta_file, encoding="utf-8") as f:
                meta = json.load(f)
            save_dtype = (
                np.float16
                if meta.get("save_dtype", "float16") == "float16"
                else np.float32
            )
        except Exception:  # noqa: BLE001
            save_dtype = np.float16
        return "", repo_id, hf_token, save_dtype

    @staticmethod
    def load_dev_data(args, tokenizer, model_args=None):
        """Load the ``data/dev`` split for buffer calibration without touching validation.

        Returns ``None`` when no ``data/dev/*.parquet`` files exist so callers
        never accidentally calibrate on the held-out ``data/validation`` split.
        """
        tokenizer.model_max_length = args.max_length
        logging.getLogger("transformers.tokenization_utils_base").setLevel(
            logging.ERROR
        )
        vi_en_id = tokenizer.convert_tokens_to_ids("<vi_en>")
        if vi_en_id is None or vi_en_id == tokenizer.unk_token_id:
            raise RuntimeError("Task token '<vi_en>' was not found in tokenizer vocab.")

        _use_buf, buf_ratio, buf_min = (
            StreamingVi2EnMmBertDataset._resolve_buffer_settings(args, model_args)
        )
        local_dir, repo_id, hf_token, save_dtype = (
            StreamingVi2EnMmBertDataset._resolve_source_and_dtype(args)
        )

        if local_dir:
            dev_files = sorted(
                glob.glob(os.path.join(local_dir, "data", "dev", "*.parquet"))
                or glob.glob(os.path.join(local_dir, "dev", "*.parquet"))
            )
        else:
            repo_files = set(
                list_repo_files(repo_id=repo_id, repo_type="dataset", token=hf_token)
            )
            dev_files = sorted(
                f"hf://datasets/{repo_id}/{f}"
                for f in repo_files
                if f.startswith("data/dev/") and f.endswith(".parquet")
            )

        if not dev_files:
            return None

        dev_hf = load_dataset(
            "parquet", data_files=dev_files, streaming=True, split="train"
        )
        extra_dev_hf = None
        extra_save_dtype = np.float16
        extra_dir = getattr(args, "extra_precomputed_data_dir", None) or ""
        extra_mix_ratio = float(getattr(args, "extra_data_mix_ratio", 0.0) or 0.0)
        if extra_dir and extra_mix_ratio > 0.0 and os.path.exists(extra_dir):
            extra_dev_files = sorted(
                glob.glob(os.path.join(extra_dir, "data", "dev", "*.parquet"))
                or glob.glob(os.path.join(extra_dir, "dev", "*.parquet"))
            )
            if extra_dev_files:
                extra_meta_path = os.path.join(extra_dir, "metadata.json")
                if os.path.isfile(extra_meta_path):
                    with open(extra_meta_path, encoding="utf-8") as f:
                        extra_meta = json.load(f)
                    extra_save_dtype = (
                        np.float16
                        if extra_meta.get("save_dtype", "float16") == "float16"
                        else np.float32
                    )
                extra_dev_hf = load_dataset(
                    "parquet",
                    data_files=extra_dev_files,
                    streaming=True,
                    split="train",
                )

        dev_cap = getattr(args, "dev_streaming_size", None)
        max_dataset_samples = getattr(args, "max_dataset_samples", None)
        if dev_cap is not None and max_dataset_samples is not None:
            eval_cap = min(int(dev_cap), int(max_dataset_samples))
        elif dev_cap is not None:
            eval_cap = int(dev_cap)
        elif max_dataset_samples is not None:
            eval_cap = int(max_dataset_samples)
        else:
            eval_cap = None

        allow_stitch = (
            float(getattr(args, "stitch_prob_2", 0.0) or 0.0) > 0.0
            or float(getattr(args, "stitch_prob_3", 0.0) or 0.0) > 0.0
        )

        return StreamingVi2EnMmBertDataset(
            args=args,
            hf_dataset=dev_hf,
            tokenizer=tokenizer,
            vi_en_token_id=vi_en_id,
            save_dtype=save_dtype,
            is_train=False,
            buffer_size=0,
            max_samples=eval_cap,
            use_train_buffer=False,
            train_buffer_ratio=buf_ratio,
            train_buffer_min=buf_min,
            extra_hf_dataset=extra_dev_hf,
            extra_save_dtype=extra_save_dtype,
            extra_data_mix_ratio=extra_mix_ratio,
            allow_extra_mix=bool(extra_dev_hf is not None and extra_mix_ratio > 0.0),
            allow_stitch=allow_stitch,
        )

    @staticmethod
    def load_data(args, tokenizer, train=True, valid=True, test=False, model_args=None):
        """Load train/validation/test splits from local directory or HF Hub."""
        tokenizer.model_max_length = args.max_length
        logging.getLogger("transformers.tokenization_utils_base").setLevel(
            logging.ERROR
        )

        vi_en_id = tokenizer.convert_tokens_to_ids("<vi_en>")
        if vi_en_id is None or vi_en_id == tokenizer.unk_token_id:
            raise RuntimeError("Task token '<vi_en>' was not found in tokenizer vocab.")

        use_buf, buf_ratio, buf_min = (
            StreamingVi2EnMmBertDataset._resolve_buffer_settings(args, model_args)
        )
        buffer_size = int(getattr(args, "streaming_buffer_size", 1000))
        val_samples = int(getattr(args, "val_streaming_size", 500))
        max_dataset_samples = getattr(args, "max_dataset_samples", None)
        local_dir, repo_id, hf_token, save_dtype = (
            StreamingVi2EnMmBertDataset._resolve_source_and_dtype(args)
        )
        train_hf = None
        val_hf = None

        if local_dir:
            train_files = sorted(
                glob.glob(os.path.join(local_dir, "data", "train", "*.parquet"))
                or glob.glob(os.path.join(local_dir, "train", "*.parquet"))
                or glob.glob(os.path.join(local_dir, "*.parquet"))
            )
            val_files = sorted(
                glob.glob(os.path.join(local_dir, "data", "validation", "*.parquet"))
                or glob.glob(os.path.join(local_dir, "validation", "*.parquet"))
            )
            if not train_files:
                raise FileNotFoundError(
                    f"No training Parquet files found in '{local_dir}'."
                )
            train_hf = load_dataset(
                "parquet", data_files=train_files, streaming=True, split="train"
            )
            val_hf = (
                load_dataset(
                    "parquet", data_files=val_files, streaming=True, split="train"
                )
                if val_files
                else train_hf
            )
        else:
            repo_files = set(
                list_repo_files(repo_id=repo_id, repo_type="dataset", token=hf_token)
            )
            train_data_files = sorted(
                f"hf://datasets/{repo_id}/{f}"
                for f in repo_files
                if f.startswith("data/train/") and f.endswith(".parquet")
            )
            val_data_files = sorted(
                f"hf://datasets/{repo_id}/{f}"
                for f in repo_files
                if f.startswith("data/validation/") and f.endswith(".parquet")
            )
            if not train_data_files:
                train_data_files = f"hf://datasets/{repo_id}/data/train/*.parquet"

            train_hf = load_dataset(
                "parquet", data_files=train_data_files, streaming=True, split="train"
            )
            val_hf = (
                load_dataset(
                    "parquet", data_files=val_data_files, streaming=True, split="train"
                )
                if val_data_files
                else train_hf
            )

        group_by_length = bool(
            getattr(
                args,
                "streaming_length_grouping",
                getattr(args, "group_by_length", False),
            )
        )
        length_group_batch_size = int(getattr(args, "length_group_batch_size", 64))
        length_group_pool_batches = int(getattr(args, "length_group_pool_batches", 16))

        extra_hf = None
        extra_save_dtype = np.float16
        extra_dir = getattr(args, "extra_precomputed_data_dir", None) or ""
        extra_mix_ratio = float(getattr(args, "extra_data_mix_ratio", 0.0) or 0.0)
        if train and extra_dir and extra_mix_ratio > 0.0 and os.path.exists(extra_dir):
            extra_train_files = sorted(
                glob.glob(os.path.join(extra_dir, "data", "train", "*.parquet"))
                or glob.glob(os.path.join(extra_dir, "train", "*.parquet"))
                or glob.glob(os.path.join(extra_dir, "*.parquet"))
            )
            if extra_train_files:
                extra_meta_path = os.path.join(extra_dir, "metadata.json")
                if os.path.isfile(extra_meta_path):
                    with open(extra_meta_path, encoding="utf-8") as f:
                        extra_meta = json.load(f)
                    extra_save_dtype = (
                        np.float16
                        if extra_meta.get("save_dtype", "float16") == "float16"
                        else np.float32
                    )
                extra_hf = load_dataset(
                    "parquet",
                    data_files=extra_train_files,
                    streaming=True,
                    split="train",
                )

        train_ds = (
            StreamingVi2EnMmBertDataset(
                args=args,
                hf_dataset=train_hf,
                tokenizer=tokenizer,
                vi_en_token_id=vi_en_id,
                save_dtype=save_dtype,
                is_train=True,
                buffer_size=buffer_size,
                max_samples=max_dataset_samples,
                use_train_buffer=use_buf,
                train_buffer_ratio=buf_ratio,
                train_buffer_min=buf_min,
                group_by_length=group_by_length,
                length_group_batch_size=length_group_batch_size,
                length_group_pool_batches=length_group_pool_batches,
                extra_hf_dataset=extra_hf,
                extra_save_dtype=extra_save_dtype,
                extra_data_mix_ratio=extra_mix_ratio,
            )
            if train
            else None
        )

        eval_cap = (
            min(val_samples, max_dataset_samples)
            if max_dataset_samples is not None
            else val_samples
        )
        val_ds = (
            StreamingVi2EnMmBertDataset(
                args=args,
                hf_dataset=val_hf,
                tokenizer=tokenizer,
                vi_en_token_id=vi_en_id,
                save_dtype=save_dtype,
                is_train=False,
                buffer_size=0,
                max_samples=eval_cap,
                use_train_buffer=False,
                train_buffer_ratio=buf_ratio,
                train_buffer_min=buf_min,
            )
            if valid
            else None
        )

        test_ds = (
            StreamingVi2EnMmBertDataset(
                args=args,
                hf_dataset=val_hf,
                tokenizer=tokenizer,
                vi_en_token_id=vi_en_id,
                save_dtype=save_dtype,
                is_train=False,
                buffer_size=0,
                max_samples=eval_cap,
                use_train_buffer=False,
                train_buffer_ratio=buf_ratio,
                train_buffer_min=buf_min,
            )
            if test
            else None
        )

        return train_ds, val_ds, test_ds
