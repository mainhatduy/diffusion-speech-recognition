"""General utility functions and model checkpoint loading routines."""

import json
import math
import os

import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoConfig,
    AutoModelForMaskedLM,
    AutoTokenizer,
    PretrainedConfig,
)
from transformers.utils import logging

from model.backbones import preferred_modernbert_attn_implementation
from model.dd_model import DiscreteDiffusionXLMRModel
from model.pruned_tokenizer import PrunedTokenizer

logger = logging.get_logger(__name__)


def is_master():
    """Check if current process is rank 0 or non-distributed."""
    return (not dist.is_initialized()) or (dist.get_rank() == 0)


def serialized_func(enable=False):
    """Decorator to serialize function execution across distributed ranks."""

    def _serialized_func(func):
        def wrapped_func(*args, **kwargs):
            local_rank = int(os.environ["LOCAL_RANK"]) if dist.is_initialized() else 0
            local_world_size = (
                int(os.environ["LOCAL_WORLD_SIZE"]) if dist.is_initialized() else 1
            )
            ret = None
            for i in range(local_world_size):
                if dist.is_initialized() and enable:
                    dist.barrier()
                if i == local_rank:
                    ret = func(*args, **kwargs)
                    logger.info(f"Local rank {local_rank} is done")
            return ret

        return wrapped_func

    return _serialized_func


def mean_ds(x, dim=None):
    """Compute mean in float precision while preserving output tensor dtype."""
    return (
        x.float().mean().type_as(x) if dim is None else x.float().mean(dim).type_as(x)
    )


def argument_filter(arguments):
    """Filter arguments to keep only primitive types (int, float, str, list, dict)."""
    if isinstance(arguments, list):
        arg_list = []
        for item in arguments:
            if isinstance(item, (int, float, str)):
                arg_list.append(item)
            elif isinstance(item, list):
                arg_list.append(argument_filter(item))
        return arg_list
    elif isinstance(arguments, dict):
        arg_dict = {}
        for key, value in arguments.items():
            assert isinstance(key, str)
            if isinstance(value, (int, float, str)):
                arg_dict[key] = value
            elif isinstance(value, (dict, list)):
                arg_dict[key] = argument_filter(value)
        return arg_dict


@serialized_func()
def load_ckpt(model, ckpt_path, do_train=False):
    """Load model checkpoint weights from PyTorch, LoRA, or DeepSpeed ZeRO."""
    files = os.listdir(ckpt_path)
    # lora
    if "adapter_model.bin" in files:
        model = PeftModel.from_pretrained(model, ckpt_path, is_trainable=do_train)
    # pytorch_model.bin
    else:
        if "pytorch_model.bin" in files:
            state_dict = torch.load(
                f"{ckpt_path}/pytorch_model.bin", map_location="cpu"
            )
        elif "model.safetensors" in files:
            from safetensors.torch import load_file

            state_dict = load_file(f"{ckpt_path}/model.safetensors", device="cpu")
        # deepspeed
        else:
            from deepspeed.utils.zero_to_fp32 import (
                get_fp32_state_dict_from_zero_checkpoint,
            )

            state_dict = get_fp32_state_dict_from_zero_checkpoint(ckpt_path)
        if hasattr(model, "backbone_adapter") and model.backbone_adapter is not None:
            model.backbone_adapter.fix_tied_weights_in_state_dict(
                state_dict, prefix="model."
            )

        incompatible = model.load_state_dict(state_dict, strict=False)
        if hasattr(model, "backbone_adapter") and model.backbone_adapter is not None:
            model.backbone_adapter.tie_weights()
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        logger.info(incompatible)
        print(
            f"[load_ckpt] Loaded '{ckpt_path}' (strict=False): "
            f"missing_keys={len(missing)}, unexpected_keys={len(unexpected)}",
            flush=True,
        )
        if missing:
            print(f"[load_ckpt] missing_keys sample: {missing[:20]}", flush=True)
        if unexpected:
            print(f"[load_ckpt] unexpected_keys sample: {unexpected[:20]}", flush=True)

        has_core_weights = any(k.startswith("model.") for k in state_dict)
        if has_core_weights:
            tied_keys = set()
            if (
                hasattr(model, "backbone_adapter")
                and model.backbone_adapter is not None
            ):
                tied_keys = {
                    f"model.{k}" for k in model.backbone_adapter.tied_weights_keys
                }
            core_missing = [
                k
                for k in missing
                if k not in tied_keys
                and (
                    k.startswith(("model.", "audio_projector."))
                    or k == "modality_embedding"
                )
            ]
            if core_missing:
                raise RuntimeError(
                    f"Checkpoint '{ckpt_path}' is missing core weights: {core_missing[:10]}"
                )

    _apply_checkpoint_buffer_config(model, ckpt_path)
    return model  # , tokenizer


def _apply_checkpoint_buffer_config(model, ckpt_path: str) -> None:
    """Restore calibrated ``infer_buffer_ratio`` / ``infer_buffer_min`` from checkpoint JSON."""
    if not os.path.isdir(ckpt_path):
        return
    for filename in ("config.json", "length_calibration.json"):
        cfg_file = os.path.join(ckpt_path, filename)
        if not os.path.isfile(cfg_file):
            continue
        with open(cfg_file, encoding="utf-8") as f:
            payload = json.load(f)
        ratio = payload.get("infer_buffer_ratio", payload.get("chosen_ratio"))
        buf_min = payload.get("infer_buffer_min", payload.get("chosen_min"))
        if ratio is not None:
            if getattr(model, "args", None) is not None:
                model.args.infer_buffer_ratio = float(ratio)
            if getattr(model, "config", None) is not None:
                model.config.infer_buffer_ratio = float(ratio)
        if buf_min is not None:
            if getattr(model, "args", None) is not None:
                model.args.infer_buffer_min = int(buf_min)
            if getattr(model, "config", None) is not None:
                model.config.infer_buffer_min = int(buf_min)
        if ratio is not None or buf_min is not None:
            return


def _get_missing_special_tokens(tokenizer, tokenizer_pad_to_multiple):
    # add special tokens
    special_token_dict, padding_tokens = {}, []
    if tokenizer.pad_token is None:
        special_token_dict["pad_token"] = "<pad>"
    if tokenizer.bos_token is None:
        special_token_dict["bos_token"] = "<s>"
    if tokenizer.eos_token is None:
        special_token_dict["eos_token"] = "<s>"
    if tokenizer.unk_token is None:
        special_token_dict["unk_token"] = "<unk>"
    if tokenizer.mask_token is None:
        special_token_dict["mask_token"] = "<mask>"
    current_vocab_size = len(tokenizer.get_vocab()) + len(special_token_dict)
    target_vocab_size = (
        math.ceil(current_vocab_size / tokenizer_pad_to_multiple)
        * tokenizer_pad_to_multiple
    )
    for i in range(target_vocab_size - current_vocab_size):
        assert f"<unused{i}>" not in tokenizer.get_vocab(), (
            f"unused_{i} already exists in the vocabulary"
        )
        padding_tokens.append(f"<unused{i}>")
    return special_token_dict, padding_tokens


# Task tokens that are permanently reserved for multi-task speech translation.
# These are added to EVERY tokenizer load so that model vocab and tokenizer
# are always in sync regardless of dataset_type or checkpoint resume.
RAINBOW_PAD_TOKENS = [f"<rpad_{i}>" for i in range(7)]
TASK_SPECIAL_TOKENS = ["<vi_en>", "<vi_zh>", "<vi_ko>"] + RAINBOW_PAD_TOKENS


# @serialized_func
def load_model_tokenizer(model_args, do_train):
    """Load pretrained backbone model and tokenizer configured with task tokens."""
    pretrained, config = model_args.pretrained, model_args.config
    source = pretrained if pretrained is not None else config

    if isinstance(source, PretrainedConfig):
        backbone_cfg = source
    else:
        backbone_cfg = AutoConfig.from_pretrained(
            source, cache_dir=model_args.cache_dir
        )

    model_type = getattr(backbone_cfg, "model_type", "xlm-roberta")
    model_kwargs = {"cache_dir": model_args.cache_dir}
    if model_type == "modernbert":
        model_kwargs["attn_implementation"] = preferred_modernbert_attn_implementation(
            torch.cuda.is_available()
        )

    if pretrained is not None:
        model = AutoModelForMaskedLM.from_pretrained(pretrained, **model_kwargs)
    else:
        model_kwargs.pop("cache_dir", None)
        if isinstance(config, PretrainedConfig):
            model = AutoModelForMaskedLM.from_config(config, **model_kwargs)
        else:
            model = AutoModelForMaskedLM.from_config(backbone_cfg, **model_kwargs)

    tokenizer_type = getattr(model_args, "tokenizer_type", "auto")
    if tokenizer_type == "pruned":
        tokenizer = PrunedTokenizer.from_pretrained(
            source, cache_dir=model_args.cache_dir
        )
        tokenizer.padding_side = "right"
        if "<vi_en>" not in tokenizer.get_vocab():
            tokenizer = PrunedTokenizer(
                base_tokenizer=tokenizer.base_tokenizer,
                kept_old_ids=tokenizer.kept_old_ids,
                added_special_tokens=list(
                    dict.fromkeys([*tokenizer.added_special_tokens, "<vi_en>"])
                ),
            )
            logger.info(
                f"[load_model_tokenizer] Added <vi_en> to pruned tokenizer "
                f"(vocab size: {len(tokenizer)})"
            )
        else:
            logger.info(
                f"[load_model_tokenizer] Loaded PrunedTokenizer with <vi_en> "
                f"(vocab size: {len(tokenizer)})"
            )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            source,
            padding_side="right",
            use_fast=False,
            cache_dir=model_args.cache_dir,
        )

        # ---------------------------------------------------------------
        # Permanently add the task special tokens to the tokenizer and
        # resize model embeddings accordingly.  We do this here — before
        # any dataset is loaded — so that:
        #   1. The vocab size is fixed and deterministic.
        #   2. Resuming from a checkpoint (where the tokenizer was saved
        #      with these tokens) stays consistent.
        #   3. Inference scripts that call load_model_tokenizer() directly
        #      automatically get the correct vocabulary.
        # ---------------------------------------------------------------
        tokens_to_add = [
            tok for tok in TASK_SPECIAL_TOKENS if tok not in tokenizer.get_vocab()
        ]
        if tokens_to_add:
            num_added = tokenizer.add_special_tokens(
                {"additional_special_tokens": tokens_to_add}
            )
            logger.info(
                f"[load_model_tokenizer] Added {num_added} task token(s) as special tokens: "
                f"{tokens_to_add}  (new vocab size: {len(tokenizer)})"
            )
        else:
            logger.info(
                f"[load_model_tokenizer] Task tokens already in vocab: {TASK_SPECIAL_TOKENS}"
            )

    dd_model = DiscreteDiffusionXLMRModel(model_args, tokenizer, model)

    # Resize model token embeddings only if vocabulary sizes differ (or non-pruned).
    if len(tokenizer) != dd_model.backbone_adapter.vocab_size:
        dd_model.resize_token_embeddings(len(tokenizer))
        logger.info(
            f"[load_model_tokenizer] Model embeddings resized to vocab size: {len(tokenizer)}"
        )

    dd_model.configure_remask_training()
    if model_args.lora and model_args.remask_training_stage != "disabled":
        raise ValueError("Learned remask training currently requires lora=false")
    if model_args.lora:
        lora_config = LoraConfig(
            TaskType.TOKEN_CLS,
            r=model_args.lora_rank,
            lora_alpha=model_args.lora_alpha,
            target_modules=model_args.lora_target_modules,
            bias=model_args.lora_bias,
            lora_dropout=model_args.lora_dropout,
            inference_mode=(not do_train),
        )
        dd_model = get_peft_model(dd_model, lora_config)

    return dd_model, tokenizer
