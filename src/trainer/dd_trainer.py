"""Custom Trainer, callbacks, and training arguments for discrete diffusion."""

import contextlib
import json
import math
import os
import threading
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import Trainer, TrainingArguments
from transformers.data.data_collator import DataCollator
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import (
    EvalPrediction,
    seed_worker,
)
from transformers.utils import logging

from data.sampler import TokenSizeDistributedLengthGroupSampler
from dd_generator import DiscreteDiffusionGenerator
from model.syllable_length_predictor import (
    calibrate_inference_buffer,
    compute_canvas_length,
    resolve_infer_buffer_params,
)
from utils import is_master


@dataclass
class DiscreteDiffusionArguments(TrainingArguments):
    """Arguments configuring discrete diffusion evaluation and training behavior."""

    batch_by_tokens: bool = field(default=False)
    eval_metric: str = field(default="none")
    eval_metrics: list[str] = field(
        default_factory=list,
        metadata={
            "help": "list of metrics to compute, e.g. ['wer', 'bleu']. Overrides eval_metric when non-empty."
        },
    )
    weighting: str = field(
        default="linear", metadata={"help": "weighting for training losses"}
    )
    mask_on_source: bool = field(
        default=False, metadata={"help": "whether masking is performed on source side"}
    )
    mask_on_paddings: bool = field(
        default=False, metadata={"help": "whether apply masking on paddings"}
    )
    normalize_diffusion_loss: bool = field(
        default=False,
        metadata={
            "help": "Divide diffusion timestep loss weight by num_diffusion_timesteps so loss is on ~cross-entropy scale."
        },
    )
    antithetic_timesteps: bool = field(
        default=False,
        metadata={
            "help": "Pair coupled diffusion timesteps as t2 = (T + 1) - t1 while preserving Uniform{1..T} marginals."
        },
    )
    audio_time_mask_prob: float = field(
        default=0.0,
        metadata={
            "help": "Probability of applying time masking SpecAugment per sequence."
        },
    )
    audio_num_time_masks: int = field(
        default=2,
        metadata={
            "help": "Number of contiguous time spans zeroed when SpecAugment triggers."
        },
    )
    audio_max_time_mask_ratio: float = field(
        default=0.10,
        metadata={
            "help": "Maximum single time-mask width as a fraction of valid audio frames."
        },
    )
    audio_channel_dropout: float = field(
        default=0.0,
        metadata={
            "help": "Feature-channel dropout probability applied across valid audio frames."
        },
    )
    audio_noise_std: float = field(
        default=0.0,
        metadata={
            "help": "Stddev of additive Gaussian noise applied to valid audio embedding frames."
        },
    )
    use_ema: bool = field(
        default=False,
        metadata={
            "help": "Maintain EMA shadow weights updated on accepted optimizer steps."
        },
    )
    ema_decay: float = field(
        default=0.999,
        metadata={"help": "Target EMA decay rate (with bias-corrected warmup)."},
    )


@dataclass
class DiscreteDiffusionTrainingArguments(DiscreteDiffusionArguments):
    """Training arguments specific to discrete diffusion training stages."""

    finetune_from_model: str = field(
        default=None,
        metadata={
            "help": "results from previous stage, used for multiple stage training"
        },
    )
    mask_ratio_sampler: str = field(
        default="diffusion",
        metadata={
            "help": "diffusion|fixed[mask-ratio]. to decide whether fixed mask ratio mlm or diffusion trianing"
        },
    )
    train_length: bool = field(default=False)
    length_training_stage: bool = field(
        default=False,
        metadata={
            "help": "Freeze generator weights and train only SyllableLengthPredictor."
        },
    )
    length_coverage_target: float = field(
        default=0.97,
        metadata={
            "help": "Target fraction of dev samples with canvas_len >= en_token_count + 1."
        },
    )
    audio_lr_multiplier: float = field(
        default=1.0,
        metadata={
            "help": "Learning rate multiplier applied to audio_projector and modality_embedding parameters."
        },
    )
    wandb_project: str = field(
        default="mlm-to-dlm", metadata={"help": "wandb project name"}
    )
    optimizer: torch.optim.Optimizer = field(
        default=None, metadata={"help": "optimizer for training"}
    )
    lr_scheduler: torch.optim.lr_scheduler.LambdaLR = field(
        default=None, metadata={"help": "learning rate scheduler for training"}
    )

    def __post_init__(self):
        """Map legacy lr_scheduler string to lr_scheduler_type."""
        super().__post_init__()
        # If lr_scheduler is specified as a string in the config, map it to lr_scheduler_type
        if isinstance(self.lr_scheduler, str):
            self.lr_scheduler_type = self.lr_scheduler
            self.lr_scheduler = None


class HuggingFacePushCallback(TrainerCallback):
    """Callback pushing checkpoints to Hugging Face Hub on evaluation."""

    def __init__(self, trainer=None):
        """Initialize HuggingFacePushCallback.

        Args:
            trainer: Trainer instance.
        """
        self.trainer = trainer
        self._upload_thread = None

    def on_evaluate(self, args, state, control, **kwargs):
        """Trigger asynchronous model push to Hugging Face Hub after evaluation.

        Args:
            args: Training arguments.
            state: Trainer state.
            control: Trainer control.
            **kwargs: Additional callback keyword arguments.
        """
        push_to_hub = getattr(args, "push_to_hub", False)
        hub_model_id = getattr(args, "hub_model_id", None)
        if not push_to_hub or not hub_model_id:
            return

        if not is_master():
            return

        import importlib.util
        import json
        import os

        import torch

        checkpoint_dir = os.path.join(
            args.output_dir, f"checkpoint-{state.global_step}"
        )
        os.makedirs(checkpoint_dir, exist_ok=True)

        try:
            # 1. Save model
            model = kwargs.get("model", None)
            if model is not None:
                if hasattr(model, "save_pretrained"):
                    model.save_pretrained(checkpoint_dir)
                else:
                    torch.save(
                        model.state_dict(),
                        os.path.join(checkpoint_dir, "pytorch_model.bin"),
                    )

            # 2. Save tokenizer/processing_class
            tokenizer = kwargs.get("processing_class", None) or kwargs.get(
                "tokenizer", None
            )
            if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
                tokenizer.save_pretrained(checkpoint_dir)
            elif self.trainer is not None:
                if getattr(self.trainer, "processing_class", None) is not None:
                    self.trainer.processing_class.save_pretrained(checkpoint_dir)
                elif getattr(self.trainer, "tokenizer", None) is not None:
                    self.trainer.tokenizer.save_pretrained(checkpoint_dir)

            # 3. Save training state and metrics
            state.save_to_json(os.path.join(checkpoint_dir, "trainer_state.json"))

            metrics = kwargs.get("metrics", None)
            if metrics is not None:
                with open(os.path.join(checkpoint_dir, "eval_metrics.json"), "w") as f:
                    json.dump(metrics, f, indent=4)

            # 4. Import push_checkpoint_to_hub dynamically from scripts/model-manager/push_checkpoint.py
            try:
                script_path = os.path.join(
                    os.path.dirname(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    ),
                    "scripts",
                    "model-manager",
                    "push_checkpoint.py",
                )
                spec = importlib.util.spec_from_file_location(
                    "push_checkpoint", script_path
                )
                push_checkpoint_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(push_checkpoint_module)
                push_checkpoint_to_hub = push_checkpoint_module.push_checkpoint_to_hub
            except Exception as e:
                print(f"\n[HF Push Warning] Failed to import push_checkpoint: {e}")
                raise

            # 5. Trigger asynchronous upload
            token = os.getenv("HF_TOKEN")

            def upload_task():
                try:
                    push_checkpoint_to_hub(
                        repo_id=hub_model_id,
                        checkpoint_dir=checkpoint_dir,
                        repo_type=getattr(args, "hub_model_repo_type", "model"),
                        token=token,
                    )
                    print(
                        f"\n[HF Push] Successfully uploaded checkpoint and code to Hugging Face repository '{hub_model_id}' at step {state.global_step}"
                    )
                except Exception as ex:  # noqa: BLE001
                    print(
                        f"\n[HF Push Warning] Failed to upload output to Hugging Face: {ex}"
                    )

            self._upload_thread = threading.Thread(target=upload_task, daemon=True)
            self._upload_thread.start()

        except Exception as ex:  # noqa: BLE001
            print(
                f"\n[HF Push Warning] Failed to prepare files for Hugging Face upload: {ex}"
            )


class DiscreteDiffusionTrainer(Trainer):
    """Custom Hugging Face Trainer for discrete diffusion models."""

    def __init__(
        self,
        model: PreTrainedModel | nn.Module = None,
        args: DiscreteDiffusionTrainingArguments = None,
        generator: DiscreteDiffusionGenerator = None,
        data_collator: DataCollator | None = None,
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        model_init: Callable[[], PreTrainedModel] | None = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (
            None,
            None,
        ),
        preprocess_logits_for_metrics: Callable[
            [torch.Tensor, torch.Tensor], torch.Tensor
        ]
        | None = None,
    ):
        """Initialize DiscreteDiffusionTrainer.

        Args:
            model: Model to train or evaluate.
            args: Training arguments.
            generator: Generator instance for decoding evaluation.
            data_collator: Data collator instance.
            train_dataset: Training dataset split.
            eval_dataset: Evaluation dataset split(s).
            tokenizer: Tokenizer or processing class.
            model_init: Model initializer callable.
            compute_metrics: Metrics computation callable.
            callbacks: List of trainer callbacks.
            optimizers: Tuple of optimizer and scheduler.
            preprocess_logits_for_metrics: Callable to preprocess logits before metric computation.
        """
        # SỬA FILE: src/trainer/dd_trainer.py

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            model_init=model_init,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        )
        self.generator = generator
        self.eval_compute_loss = True
        self._consecutive_nonfinite_steps = 0
        self._total_nonfinite_skipped_steps = 0
        self._max_consecutive_nonfinite_steps = 5
        self._ema_shadow: dict[str, torch.Tensor] = {}
        self._ema_accepted_steps = 0
        self._ema_swapped = False
        if self.optimizer is not None:
            self._wrap_optimizer_with_nan_guard()
        if getattr(self.args, "push_to_hub", False):
            self.add_callback(HuggingFacePushCallback(self))
        # self.dictionary = generator.dictionary

    @staticmethod
    def _has_nonfinite_grads(optimizer: torch.optim.Optimizer) -> bool:
        """Return True if any parameter gradient in ``optimizer`` contains NaN or Inf."""
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    return True
        return False

    def _wrap_optimizer_with_nan_guard(self) -> None:
        """Wrap ``self.optimizer.step`` to skip non-finite gradient updates."""
        if self.optimizer is None or getattr(
            self.optimizer, "_diffspeech_nan_guarded", False
        ):
            return
        optimizer = self.optimizer
        orig_step = optimizer.step

        def _guarded_step(opt_self, *args, **kwargs):
            if self._has_nonfinite_grads(opt_self):
                self._consecutive_nonfinite_steps += 1
                self._total_nonfinite_skipped_steps += 1
                opt_self.zero_grad(set_to_none=True)
                step_num = getattr(getattr(self, "state", None), "global_step", "?")
                print(
                    f"[DiscreteDiffusionTrainer] Skipping optimizer.step() at step "
                    f"{step_num} due to non-finite gradients "
                    f"({self._consecutive_nonfinite_steps}/"
                    f"{self._max_consecutive_nonfinite_steps} consecutive).",
                    flush=True,
                )
                if (
                    self._consecutive_nonfinite_steps
                    > self._max_consecutive_nonfinite_steps
                ):
                    raise RuntimeError(
                        f"Aborting training: {self._consecutive_nonfinite_steps} "
                        "consecutive steps had non-finite gradients."
                    )
                return None
            self._consecutive_nonfinite_steps = 0
            step_result = orig_step(*args, **kwargs)
            self._update_ema()
            return step_result

        optimizer.step = types.MethodType(_guarded_step, optimizer)
        optimizer._diffspeech_nan_guarded = True

    def _update_ema(self) -> None:
        """Update float32 EMA shadow weights after an accepted optimizer step."""
        if not bool(getattr(self.args, "use_ema", False)):
            return
        raw_model = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
        if not self._ema_shadow:
            self._ema_shadow = {
                name: param.detach().float().clone()
                for name, param in raw_model.named_parameters()
                if param.requires_grad
            }
        step = self._ema_accepted_steps
        target_decay = float(getattr(self.args, "ema_decay", 0.999))
        effective_decay = min(target_decay, (1.0 + step) / (10.0 + step))
        one_minus_decay = 1.0 - effective_decay
        with torch.no_grad():
            for name, param in raw_model.named_parameters():
                if not param.requires_grad:
                    continue
                shadow = self._ema_shadow.get(name)
                if shadow is None or shadow.device != param.device:
                    self._ema_shadow[name] = param.detach().float().clone()
                else:
                    shadow.lerp_(param.detach().float(), one_minus_decay)
        self._ema_accepted_steps += 1

    @contextlib.contextmanager
    def _use_ema_weights(self):
        """Temporarily swap EMA shadow weights into the model and always restore."""
        if (
            not bool(getattr(self.args, "use_ema", False))
            or not self._ema_shadow
            or self._ema_swapped
        ):
            yield
            return
        raw_model = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
        backups: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in raw_model.named_parameters():
                if name in self._ema_shadow:
                    backups[name] = param.detach().clone()
                    param.data.copy_(
                        self._ema_shadow[name].to(
                            device=param.device, dtype=param.dtype
                        )
                    )
        self._ema_swapped = True
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in raw_model.named_parameters():
                    if name in backups:
                        param.data.copy_(backups[name])
            self._ema_swapped = False

    @staticmethod
    def _is_audio_bridge_param(name: str) -> bool:
        """Return True when ``name`` belongs to ``audio_projector``, ``audio_bridge``, or ``modality_embedding``."""
        parts = name.split(".")
        return (
            "audio_projector" in parts
            or "audio_bridge" in parts
            or "modality_embedding" in parts
        )

    def create_optimizer(self, model=None):
        """Build optimizer with decay/no-decay groups and differential audio-bridge LR.

        Excludes bias and LayerNorm/norm parameters from weight decay via
        ``get_decay_parameter_names``, and scales learning rate by
        ``args.audio_lr_multiplier`` for ``audio_projector`` and
        ``modality_embedding`` parameters.

        Args:
            model: Optional model override passed by Hugging Face Trainer.

        Returns:
            Configured PyTorch optimizer instance.
        """
        if self.optimizer is not None:
            return self.optimizer

        opt_model = self.model if model is None else model
        decay_parameters = set(self.get_decay_parameter_names(opt_model))
        base_lr = float(self.args.learning_rate)
        weight_decay = float(self.args.weight_decay)
        audio_mult = float(getattr(self.args, "audio_lr_multiplier", 1.0))

        backbone_decay: list[torch.nn.Parameter] = []
        backbone_no_decay: list[torch.nn.Parameter] = []
        audio_decay: list[torch.nn.Parameter] = []
        audio_no_decay: list[torch.nn.Parameter] = []

        for name, param in opt_model.named_parameters():
            if not param.requires_grad:
                continue
            is_decay = name in decay_parameters
            if self._is_audio_bridge_param(name):
                if is_decay:
                    audio_decay.append(param)
                else:
                    audio_no_decay.append(param)
            else:
                if is_decay:
                    backbone_decay.append(param)
                else:
                    backbone_no_decay.append(param)

        if audio_mult == 1.0:
            candidate_groups = [
                (
                    {
                        "params": backbone_decay + audio_decay,
                        "weight_decay": weight_decay,
                        "lr": base_lr,
                    },
                    False,
                ),
                (
                    {
                        "params": backbone_no_decay + audio_no_decay,
                        "weight_decay": 0.0,
                        "lr": base_lr,
                    },
                    False,
                ),
            ]
        else:
            candidate_groups = [
                (
                    {
                        "params": backbone_decay,
                        "weight_decay": weight_decay,
                        "lr": base_lr,
                    },
                    False,
                ),
                (
                    {
                        "params": backbone_no_decay,
                        "weight_decay": 0.0,
                        "lr": base_lr,
                    },
                    False,
                ),
                (
                    {
                        "params": audio_decay,
                        "weight_decay": weight_decay,
                        "lr": base_lr * audio_mult,
                    },
                    True,
                ),
                (
                    {
                        "params": audio_no_decay,
                        "weight_decay": 0.0,
                        "lr": base_lr * audio_mult,
                    },
                    True,
                ),
            ]
        non_empty = [(g, is_aud) for g, is_aud in candidate_groups if g["params"]]
        optimizer_grouped_parameters = [g for g, _ in non_empty]
        self._group_is_audio_bridge = [is_aud for _, is_aud in non_empty]

        if self.optimizer_cls_and_kwargs is not None:
            optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
        else:
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
                self.args, opt_model
            )

        kwargs = dict(optimizer_kwargs)
        for key in ("params", "model", "optimizer_dict"):
            if key in kwargs:
                optimizer_grouped_parameters = kwargs.pop(key)

        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **kwargs)
        self._wrap_optimizer_with_nan_guard()
        return self.optimizer

    def _load_optimizer_and_scheduler(self, checkpoint):
        """Load optimizer/scheduler state and rescale LR groups if config LR changed."""
        super()._load_optimizer_and_scheduler(checkpoint)
        if self.optimizer is None or not hasattr(self, "_group_is_audio_bridge"):
            return
        base_lr = float(self.args.learning_rate)
        audio_mult = float(getattr(self.args, "audio_lr_multiplier", 1.0))
        new_base_lrs: list[float] = []
        for idx, group in enumerate(self.optimizer.param_groups):
            is_audio = (
                self._group_is_audio_bridge[idx]
                if idx < len(self._group_is_audio_bridge)
                else False
            )
            target_base_lr = base_lr * audio_mult if is_audio else base_lr
            old_base_lr = float(group.get("initial_lr", target_base_lr))
            if old_base_lr > 0 and abs(old_base_lr - target_base_lr) > 1e-12:
                scale = target_base_lr / old_base_lr
                group["lr"] = float(group["lr"]) * scale
                group["initial_lr"] = target_base_lr
            new_base_lrs.append(target_base_lr)
        if self.lr_scheduler is not None and hasattr(self.lr_scheduler, "base_lrs"):
            self.lr_scheduler.base_lrs = new_base_lrs
            if hasattr(self.lr_scheduler, "_last_lr"):
                self.lr_scheduler._last_lr = [
                    float(g["lr"]) for g in self.optimizer.param_groups
                ]

    def get_token_batched_dataloader(self, dataset, train=False):
        """Build a DataLoader batched dynamically by token count.

        Args:
            dataset: Dataset to sample batches from.
            train: Whether the DataLoader is for training.

        Returns:
            Configured DataLoader instance.
        """
        lengths = [dataset.size(i) for i in tqdm(range(len(dataset)))]
        batch_sampler = TokenSizeDistributedLengthGroupSampler(
            (
                self.args.train_batch_size if train else self.args.eval_batch_size
            ),  # max_tokens
            self.args.max_length,
            dataset=dataset,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            model_input_name=None,
            lengths=lengths,
            infinite=train,
        )
        prefetch_factor = getattr(self.args, "dataloader_prefetch_factor", None)
        if self.args.dataloader_num_workers == 0:
            prefetch_factor = None

        dataloader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=seed_worker,
            prefetch_factor=prefetch_factor,
            persistent_workers=getattr(
                self.args, "dataloader_persistent_workers", False
            )
            and self.args.dataloader_num_workers > 0,
        )
        return dataloader

    def get_train_dataloader(self):
        """Construct the training DataLoader, optionally token-batched.

        Returns:
            Training DataLoader instance.
        """
        # self.train_dataset.set_max_length(self.args.max_length)
        if self.args.batch_by_tokens:
            return self.get_token_batched_dataloader(self.train_dataset, train=True)
        else:
            return super().get_train_dataloader()

    def get_eval_dataloader(self, eval_dataset: Dataset | None = None) -> DataLoader:
        """Construct the evaluation DataLoader, optionally token-batched.

        Args:
            eval_dataset: Optional dataset to evaluate on.

        Returns:
            Evaluation DataLoader instance.
        """
        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")
        # if eval_dataset is not None:
        #     eval_dataset.set_max_length(self.args.max_length)
        # else:
        #     self.eval_dataset.set_max_length(self.args.max_length)
        if self.args.batch_by_tokens:
            eval_dataset = (
                eval_dataset if eval_dataset is not None else self.eval_dataset
            )
            return self.get_token_batched_dataloader(eval_dataset)
        else:
            return super().get_eval_dataloader(eval_dataset)

    def get_test_dataloader(self, test_dataset: Dataset) -> DataLoader:
        """Construct the test DataLoader, optionally token-batched.

        Args:
            test_dataset: Dataset to test on.

        Returns:
            Test DataLoader instance.
        """
        # test_dataset.set_max_length(self.args.max_length)
        if self.args.batch_by_tokens:
            return self.get_token_batched_dataloader(test_dataset)
        else:
            return super().get_test_dataloader(test_dataset)

    def _sample_coupled_timesteps(
        self, batch_size: int, num_timesteps: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample coupled diffusion timesteps ``(t1, t2)`` in ``{1..num_timesteps}``."""
        if self.args.mask_ratio_sampler == "diffusion":
            if bool(getattr(self.args, "antithetic_timesteps", False)):
                t1 = torch.randint(1, num_timesteps + 1, (batch_size,), device=device)
                t2 = (num_timesteps + 1) - t1
                return t1, t2
            t1, t2 = torch.randint(
                1, num_timesteps + 1, (2 * batch_size,), device=device
            ).chunk(2)
            return t1, t2
        if self.args.mask_ratio_sampler.startswith("fixed"):
            ratio = float(self.args.mask_ratio_sampler[5:])
            t1, t2 = torch.tensor(
                [math.ceil(ratio * num_timesteps)] * (2 * batch_size),
                device=device,
                dtype=torch.long,
            ).chunk(2)
            return t1, t2
        raise ValueError(
            f"Unsupported mask_ratio_sampler={self.args.mask_ratio_sampler!r}"
        )

    def _apply_audio_specaugment(
        self,
        audio_embeds: torch.Tensor,
        audio_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply SpecAugment (time mask, channel dropout, Gaussian noise) within valid frames."""
        time_mask_prob = float(getattr(self.args, "audio_time_mask_prob", 0.0))
        num_time_masks = int(getattr(self.args, "audio_num_time_masks", 2))
        max_time_ratio = float(getattr(self.args, "audio_max_time_mask_ratio", 0.10))
        channel_dropout = float(getattr(self.args, "audio_channel_dropout", 0.0))
        noise_std = float(getattr(self.args, "audio_noise_std", 0.0))

        if time_mask_prob <= 0.0 and channel_dropout <= 0.0 and noise_std <= 0.0:
            return audio_embeds

        bsz, seq_len, dim = audio_embeds.shape
        aug = audio_embeds.clone()
        if audio_mask is not None:
            valid_mask = audio_mask.bool()
        else:
            valid_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=aug.device)
        valid_f = valid_mask.unsqueeze(-1).to(dtype=aug.dtype)

        if 0.0 < channel_dropout < 1.0:
            keep_prob = 1.0 - channel_dropout
            ch_mask = (
                torch.rand((bsz, 1, dim), device=aug.device, dtype=torch.float32)
                >= channel_dropout
            ).to(dtype=aug.dtype) / keep_prob
            aug = aug * ch_mask
        elif channel_dropout >= 1.0:
            aug = aug * 0.0

        if noise_std > 0.0:
            aug = aug + (torch.randn_like(aug) * noise_std) * valid_f

        if time_mask_prob > 0.0 and num_time_masks > 0 and max_time_ratio > 0.0:
            for idx in range(bsz):
                valid_len = int(valid_mask[idx].sum().item())
                if valid_len <= 1:
                    continue
                if torch.rand((), device=aug.device).item() >= time_mask_prob:
                    continue
                max_w = max(1, int(valid_len * max_time_ratio))
                is_contiguous = bool(valid_mask[idx, :valid_len].all().item())
                valid_positions = (
                    None if is_contiguous else valid_mask[idx].nonzero(as_tuple=True)[0]
                )
                for _ in range(num_time_masks):
                    width = min(
                        valid_len,
                        int(torch.randint(1, max_w + 1, (), device=aug.device).item()),
                    )
                    max_start = valid_len - width
                    start = (
                        int(
                            torch.randint(
                                0, max_start + 1, (), device=aug.device
                            ).item()
                        )
                        if max_start > 0
                        else 0
                    )
                    if valid_positions is None:
                        aug[idx, start : start + width] = 0.0
                    else:
                        aug[idx, valid_positions[start : start + width]] = 0.0

        return aug * valid_f

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute training or evaluation loss for discrete diffusion.

        Args:
            model: Model under training.
            inputs: Batch inputs dictionary.
            return_outputs: Whether to return model outputs alongside loss.
            **kwargs: Additional keyword arguments.

        Returns:
            Loss tensor, or tuple of (loss, logits) if return_outputs is True.
        """
        raw_model = model.module if hasattr(model, "module") else model
        target = inputs["net_input"]["src_tokens"]
        partial_masks = (
            inputs["net_input"]["partial_masks"]
            if not self.args.mask_on_source
            else torch.zeros_like(target).bool()
        )

        remask_output = None
        remask_stage = getattr(raw_model.args, "remask_training_stage", "disabled")
        if remask_stage != "disabled":
            audio_kwargs = {
                key: inputs["net_input"].get(key)
                for key in (
                    "audio_features",
                    "audio_attention_mask",
                    "precomputed_audio_embeds",
                    "precomputed_audio_mask",
                )
            }
            remask_output = model(
                target,
                inputs["net_input"]["partial_masks"],
                remask_training_labels=target,
                **audio_kwargs,
            )
            if remask_stage == "detector":
                return (
                    (remask_output["loss"], remask_output)
                    if return_outputs
                    else remask_output["loss"]
                )

        # couple
        t1, t2 = self._sample_coupled_timesteps(
            target.size(0),
            raw_model.args.num_diffusion_timesteps,
            target.device,
        )

        if "maskable_mask" in inputs["net_input"]:
            maskable_mask = inputs["net_input"]["maskable_mask"].bool()
            if self.args.mask_on_source:
                maskable_mask = maskable_mask | partial_masks
            if self.args.mask_on_paddings:
                maskable_mask = ~partial_masks
        else:
            maskable_mask = ~partial_masks
            if not self.args.mask_on_paddings:
                maskable_mask = maskable_mask & target.ne(self.generator.pad_id)
        x_t, t, loss_mask = list(
            raw_model.q_sample_coupled(
                target, t1, t2, maskable_mask=maskable_mask
            ).values()
        )

        target = target.repeat(2, 1)
        partial_masks = partial_masks.repeat(2, 1)

        # Extract audio features if present (for speech_recognition)
        audio_features = inputs["net_input"].get("audio_features", None)
        audio_attention_mask = inputs["net_input"].get("audio_attention_mask", None)
        precomputed_audio_embeds = inputs["net_input"].get(
            "precomputed_audio_embeds", None
        )
        precomputed_audio_mask = inputs["net_input"].get("precomputed_audio_mask", None)
        if audio_features is not None:
            audio_features = audio_features.repeat(2, 1)
        if audio_attention_mask is not None:
            audio_attention_mask = audio_attention_mask.repeat(2, 1)
        if precomputed_audio_embeds is not None:
            precomputed_audio_embeds = precomputed_audio_embeds.repeat(2, 1, 1)
        if precomputed_audio_mask is not None:
            precomputed_audio_mask = precomputed_audio_mask.repeat(2, 1)
        if model.training and precomputed_audio_embeds is not None:
            precomputed_audio_embeds = self._apply_audio_specaugment(
                precomputed_audio_embeds, precomputed_audio_mask
            )

        if self.args.mask_on_paddings:
            attention_mask = torch.ones_like(x_t)
        elif "attention_mask" in inputs["net_input"]:
            attention_mask = inputs["net_input"]["attention_mask"].repeat(2, 1)
        else:
            attention_mask = None
        logits = model(
            x_t,
            partial_masks,
            attention_mask=attention_mask,
            loss_mask=loss_mask,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
            precomputed_audio_embeds=precomputed_audio_embeds,
            precomputed_audio_mask=precomputed_audio_mask,
        )

        num_timesteps = raw_model.args.num_diffusion_timesteps
        if self.args.weighting == "linear":
            weight = (num_timesteps - (t - 1))[:, None].float()
        elif self.args.weighting in ("constant", "elbo"):
            weight = torch.full(
                (t.size(0), 1), float(num_timesteps), device=t.device, dtype=torch.float
            )
        else:
            raise ValueError(f"Unsupported loss weighting={self.args.weighting!r}")
        normalize_loss = bool(getattr(self.args, "normalize_diffusion_loss", False))
        if normalize_loss:
            weight = weight / float(num_timesteps)
        weight = weight.expand(loss_mask.size())[loss_mask]
        if self.args.weighting == "elbo":
            cnt_weight = (
                loss_mask.sum(dim=-1, keepdim=True)
                .expand(loss_mask.size())[loss_mask]
                .clamp(min=1)
            )
        else:
            cnt_weight = (
                maskable_mask.repeat(2, 1)
                .sum(dim=-1)[:, None]
                .expand(loss_mask.size())[loss_mask]
                .clamp(min=1)
            )
        if not loss_mask.any():
            diffusion_loss = logits.sum() * 0.0
        else:
            ce = F.cross_entropy(
                logits, target[loss_mask], reduction="none"
            ).float()  # num_masked samples
            ce = (ce * weight / cnt_weight).sum() / x_t.size(0)
            # /  mean_ds(ce.mean(-1) * weight * num_timesteps)
            ls = self.args.label_smoothing_factor
            if ls > 0:
                logit_loss = -F.log_softmax(logits, dim=-1).mean(dim=-1).float()
                ls_scale = 1.0 if normalize_loss else num_timesteps
                logit_loss = ls_scale * (logit_loss / cnt_weight).sum() / x_t.size(0)

                diffusion_loss = (1 - ls) * ce + ls * logit_loss
            else:
                diffusion_loss = ce
        if remask_output is not None:
            diffusion_loss = diffusion_loss + remask_output["loss"]
        return (diffusion_loss, logits) if return_outputs else diffusion_loss

    def set_eval_compute_loss(self, value):
        """Set flag whether to compute loss during evaluation.

        Args:
            value: Boolean flag value.
        """
        self.eval_compute_loss = value

    def begin_write_prediction(self, prediction_write_to):
        """Open output file for streaming decoded predictions during evaluation.

        Args:
            prediction_write_to: Path prefix for output file.
        """
        if prediction_write_to is None:
            return
        assert not hasattr(self, "write_to"), "writo file already exists"
        if torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            file_name = f"{prediction_write_to}.{rank}"
        else:
            file_name = prediction_write_to
        self.prediction_write_to = prediction_write_to
        self.write_to = open(file_name, "w")  # noqa: SIM115

    def end_write_prediction(self):
        """Close prediction file and synchronize across distributed ranks."""
        if not hasattr(self, "write_to"):
            return
        self.write_to.close()
        delattr(self, "write_to")
        if not torch.distributed.is_initialized():
            return
        torch.distributed.barrier()
        if torch.distributed.get_rank() == 0:  # aggregate all
            lines = []
            for i in range(torch.distributed.get_world_size()):
                with open(f"{self.prediction_write_to}.{i}", "r") as f:
                    lines = lines + [line.strip() for line in f]
                os.remove(f"{self.prediction_write_to}.{i}")

            with open(self.prediction_write_to, "w") as f:
                f.write("\n".join(lines))

        delattr(self, "prediction_write_to")

    def _save(
        self,
        output_dir: str | None = None,
        state_dict: dict[str, Any] | None = None,
    ):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        logger = logging.get_logger(__name__)
        logger.info(f"Saving model checkpoint to {output_dir}")

        from transformers.modeling_utils import PreTrainedModel
        from transformers.utils import WEIGHTS_NAME, is_peft_available

        if is_peft_available():
            from peft import PeftModel

            supported_classes = (PreTrainedModel, PeftModel)
        else:
            supported_classes = (PreTrainedModel,)

        with self._use_ema_weights():
            if not isinstance(self.model, supported_classes):
                if state_dict is None:
                    state_dict = self.model.state_dict()

                if isinstance(
                    self.accelerator.unwrap_model(self.model, keep_torch_compile=False),
                    supported_classes,
                ):
                    self.accelerator.unwrap_model(
                        self.model, keep_torch_compile=False
                    ).save_pretrained(output_dir, state_dict=state_dict)
                else:
                    logger.info(
                        "Trainer.model is not a `PreTrainedModel`, saving its state dict with torch.save to avoid safetensors shared memory error."
                    )
                    torch.save(state_dict, os.path.join(output_dir, WEIGHTS_NAME))
            else:
                self.model.save_pretrained(output_dir, state_dict=state_dict)

        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        elif (
            self.data_collator is not None
            and hasattr(self.data_collator, "tokenizer")
            and self.data_collator.tokenizer is not None
        ):
            logger.info(
                "Saving Trainer.data_collator.tokenizer by default as Trainer.processing_class is `None`"
            )
            self.data_collator.tokenizer.save_pretrained(output_dir)

        # Good practice: save your training arguments together with the trained model
        os.makedirs(output_dir, exist_ok=True)
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

        raw_model = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
        raw_args = getattr(raw_model, "args", None)
        if not isinstance(raw_model, PreTrainedModel) and (
            getattr(raw_args, "length_mode", "legacy") == "syllable"
            or getattr(raw_args, "tokenizer_type", "auto") == "pruned"
            or getattr(raw_args, "dataset_type", "") == "vi2en_mmbert"
            or getattr(raw_args, "modernbert_local_attention", None) is not None
            or int(getattr(raw_args, "audio_downsample_factor", 1) or 1) != 1
            or getattr(raw_args, "audio_projector_type", "linear") != "linear"
        ):
            _save_xlmr_checkpoint_config(raw_model, output_dir, self.args)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """Run evaluation loop and compute metrics.

        Args:
            eval_dataset: Dataset to evaluate on.
            ignore_keys: Keys in outputs to ignore.
            metric_key_prefix: Prefix for metric names in results.

        Returns:
            Dictionary of evaluation results.
        """
        self.has_printed_sample = False
        self._current_eval_dataset = (
            eval_dataset if eval_dataset is not None else self.eval_dataset
        )
        try:
            with self._use_ema_weights():
                result = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        finally:
            self._current_eval_dataset = None
        return result

    @torch.no_grad()
    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Perform evaluation prediction step and compute metrics/loss.

        Args:
            model: Model being evaluated.
            inputs: Batch dictionary.
            prediction_loss_only: Whether to only return loss.
            ignore_keys: Keys to ignore.

        Returns:
            Tuple of (loss, predictions, labels) tensors.
        """
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            if not self.eval_compute_loss:
                loss = torch.tensor([0.0]).to(inputs["target"].device)
            else:
                loss = self.compute_loss(model, inputs)

            hyps, history = self.generator.generate(model, inputs)
        refs = inputs["target"]

        if is_master() and (
            not hasattr(self, "has_printed_sample") or not self.has_printed_sample
        ):
            try:
                import json
                import os

                import miniaudio
                import numpy as np

                json_path = "test/test_data/test_sample.json"
                mp3_path = "test/test_data/test_sample.mp3"

                raw_model = model.module if hasattr(model, "module") else model
                is_speech = (
                    getattr(raw_model, "has_audio_encoder", False)
                    or "audio_features" in inputs["net_input"]
                    or (
                        hasattr(self, "eval_dataset")
                        and self.eval_dataset is not None
                        and hasattr(self.eval_dataset, "feature_extractor")
                    )
                )

                if is_speech and os.path.exists(json_path) and os.path.exists(mp3_path):
                    with open(json_path, "r", encoding="utf-8") as f:
                        sample_info = json.load(f)
                    target_text = sample_info["text"]

                    data = miniaudio.decode_file(mp3_path)
                    waveform = np.array(data.samples, dtype=np.float32)
                    if data.nchannels > 1:
                        waveform = waveform.reshape(-1, data.nchannels).mean(axis=1)
                    waveform = waveform / 32768.0

                    target_sample_rate = 16000
                    if data.sample_rate != target_sample_rate:
                        ratio = target_sample_rate / data.sample_rate
                        new_length = int(len(waveform) * ratio)
                        indices = np.linspace(0, len(waveform) - 1, new_length)
                        waveform = np.interp(
                            indices, np.arange(len(waveform)), waveform
                        )

                    if (
                        hasattr(self, "eval_dataset")
                        and self.eval_dataset is not None
                        and hasattr(self.eval_dataset, "feature_extractor")
                    ):
                        feature_extractor = self.eval_dataset.feature_extractor
                    else:
                        from transformers import Wav2Vec2FeatureExtractor

                        audio_encoder_name = getattr(
                            raw_model.args, "audio_encoder_name", "facebook/mms-300m"
                        )
                        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                            audio_encoder_name
                        )

                    audio_inputs = feature_extractor(
                        waveform,
                        sampling_rate=target_sample_rate,
                        return_tensors="pt",
                        padding=True,
                    )

                    device = inputs["net_input"]["src_tokens"].device
                    audio_values = audio_inputs.input_values.to(device)

                    # Round up audio length to a multiple of 80 if we are using Moonshine encoder
                    audio_encoder_name = getattr(
                        raw_model.args, "audio_encoder_name", "facebook/mms-300m"
                    )
                    if "moonshine" in audio_encoder_name.lower():
                        audio_len = audio_values.size(-1)
                        padded_len = ((audio_len + 79) // 80) * 80

                        padded_audio = torch.zeros(1, padded_len, device=device)
                        padded_audio[0, :audio_len] = audio_values[0]
                        audio_values = padded_audio

                        padded_mask = torch.zeros(
                            1, padded_len, dtype=torch.long, device=device
                        )
                        padded_mask[0, :audio_len] = 1
                        audio_attention_mask = padded_mask
                    else:
                        if "attention_mask" in audio_inputs:
                            audio_attention_mask = audio_inputs.attention_mask.to(
                                device
                            )
                        else:
                            audio_attention_mask = torch.ones_like(
                                audio_values, dtype=torch.long
                            ).to(device)

                    tokenizer = self.generator.tokenizer
                    is_multitask = (
                        hasattr(self, "_current_eval_dataset")
                        and self._current_eval_dataset is not None
                        and hasattr(self._current_eval_dataset, "task_configs")
                    ) or (
                        hasattr(self, "eval_dataset")
                        and self.eval_dataset is not None
                        and hasattr(self.eval_dataset, "task_configs")
                    )

                    if is_multitask:
                        task_configs = (
                            self._current_eval_dataset.task_configs
                            if (
                                hasattr(self, "_current_eval_dataset")
                                and self._current_eval_dataset is not None
                                and hasattr(self._current_eval_dataset, "task_configs")
                            )
                            else self.eval_dataset.task_configs
                        )

                        print("\n" + "=" * 80)
                        print(
                            f"VALIDATION SAMPLE PREDICTIONS (Fixed Audio Sample from {mp3_path})"
                        )
                        print(f"INPUT: [Audio File: {mp3_path}]")

                        for tgt_field, task_token_id in task_configs:
                            # 1. Get reference (target) text if available in sample_info
                            ref_str = sample_info.get(
                                tgt_field, sample_info.get("text", "")
                            )
                            from data.utils import normalize_text

                            ref_str = normalize_text(ref_str)

                            # 2. Encode source prefix with the task token: [BOS, task_token_id]
                            src = [tokenizer.bos_token_id, task_token_id]
                            tgt = tokenizer.encode(ref_str, add_special_tokens=True)
                            if len(tgt) > 0 and tgt[0] == tokenizer.bos_token_id:
                                tgt = tgt[1:]

                            sources = [torch.tensor(src + tgt)]
                            targets = [torch.tensor([tokenizer.bos_token_id] + tgt)]
                            src_lengths = [len(src)]

                            source_padded = torch.nn.utils.rnn.pad_sequence(
                                sources,
                                batch_first=True,
                                padding_value=tokenizer.pad_token_id,
                            ).to(device)
                            target_padded = torch.nn.utils.rnn.pad_sequence(
                                targets,
                                batch_first=True,
                                padding_value=tokenizer.pad_token_id,
                            ).to(device)

                            batch_size_dummy, seq_len = source_padded.size()
                            src_lengths_tensor = torch.tensor(
                                src_lengths, dtype=torch.long
                            )
                            position_ids = (
                                torch.arange(seq_len)
                                .unsqueeze(0)
                                .expand(batch_size_dummy, -1)
                            )
                            partial_masks = (
                                position_ids < src_lengths_tensor.unsqueeze(1)
                            ).to(device)

                            test_batch = {
                                "id": torch.tensor([0]).to(device),
                                "net_input": {
                                    "src_tokens": source_padded,
                                    "src_lengths": torch.tensor(
                                        [len(s) for s in sources]
                                    ).to(device),
                                    "partial_masks": partial_masks,
                                    "audio_features": audio_values,
                                    "audio_attention_mask": audio_attention_mask,
                                },
                                "target": target_padded,
                                "nsentences": 1,
                                "ntokens": len(targets[0]),
                            }

                            test_hyps, _ = self.generator.generate(
                                raw_model, test_batch
                            )
                            hyp_str = self.generator.decode(test_hyps)[0]

                            print(f"--- Language: {tgt_field} ---")
                            print("TARGET:", ref_str)
                            print("PRED:", hyp_str)
                        print("=" * 80 + "\n")
                        self.has_printed_sample = True
                    else:
                        tgt = tokenizer.encode(target_text, add_special_tokens=True)
                        if len(tgt) > 0 and tgt[0] == tokenizer.bos_token_id:
                            tgt = tgt[1:]
                        src = [tokenizer.bos_token_id]

                        sources = [torch.tensor(src + tgt)]
                        targets = [torch.tensor([tokenizer.bos_token_id] + tgt)]
                        src_lengths = [len(src)]

                        source_padded = torch.nn.utils.rnn.pad_sequence(
                            sources,
                            batch_first=True,
                            padding_value=tokenizer.pad_token_id,
                        ).to(device)
                        target_padded = torch.nn.utils.rnn.pad_sequence(
                            targets,
                            batch_first=True,
                            padding_value=tokenizer.pad_token_id,
                        ).to(device)

                        batch_size, seq_len = source_padded.size()
                        src_lengths_tensor = torch.tensor(src_lengths, dtype=torch.long)
                        position_ids = (
                            torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
                        )
                        partial_masks = (
                            position_ids < src_lengths_tensor.unsqueeze(1)
                        ).to(device)

                        test_batch = {
                            "id": torch.tensor([0]).to(device),
                            "net_input": {
                                "src_tokens": source_padded,
                                "src_lengths": torch.tensor(
                                    [len(s) for s in sources]
                                ).to(device),
                                "partial_masks": partial_masks,
                                "audio_features": audio_values,
                                "audio_attention_mask": audio_attention_mask,
                            },
                            "target": target_padded,
                            "nsentences": 1,
                            "ntokens": len(targets[0]),
                        }

                        test_hyps, _ = self.generator.generate(raw_model, test_batch)

                        ref_str = target_text
                        hyp_str = self.generator.decode(test_hyps)[0]

                        print("\n" + "=" * 80)
                        print(
                            f"VALIDATION SAMPLE PREDICTION (Fixed Audio Sample from {mp3_path})"
                        )
                        print(f"INPUT: [Audio File: {mp3_path}]")
                        print("TARGET:", ref_str)
                        print("PRED:", hyp_str)
                        print("=" * 80 + "\n")

                        self.has_printed_sample = True
                else:
                    tokenizer = self.generator.tokenizer
                    is_multitask = (
                        hasattr(self, "_current_eval_dataset")
                        and self._current_eval_dataset is not None
                        and hasattr(self._current_eval_dataset, "task_configs")
                    ) or (
                        hasattr(self, "eval_dataset")
                        and self.eval_dataset is not None
                        and hasattr(self.eval_dataset, "task_configs")
                    )

                    if is_multitask:
                        task_configs = (
                            self._current_eval_dataset.task_configs
                            if (
                                hasattr(self, "_current_eval_dataset")
                                and self._current_eval_dataset is not None
                                and hasattr(self._current_eval_dataset, "task_configs")
                            )
                            else self.eval_dataset.task_configs
                        )

                        batch_size = inputs["net_input"]["src_tokens"].size(0)
                        random_idx = torch.randint(0, batch_size, (1,)).item()

                        audio_features = inputs["net_input"].get("audio_features", None)
                        audio_attention_mask = inputs["net_input"].get(
                            "audio_attention_mask", None
                        )
                        if audio_features is not None:
                            sample_audio_features = audio_features[
                                random_idx : random_idx + 1
                            ]
                            sample_audio_attention_mask = (
                                audio_attention_mask[random_idx : random_idx + 1]
                                if audio_attention_mask is not None
                                else None
                            )
                        else:
                            sample_audio_features = None
                            sample_audio_attention_mask = None

                        flat_index = inputs["id"][random_idx].item()
                        sample_idx = flat_index // len(task_configs)

                        dataset_obj = (
                            self._current_eval_dataset
                            if (
                                hasattr(self, "_current_eval_dataset")
                                and self._current_eval_dataset is not None
                            )
                            else self.eval_dataset
                        )
                        raw_item = dataset_obj.raw_data[sample_idx]
                        device = inputs["net_input"]["src_tokens"].device

                        print("\n" + "=" * 80)
                        print(
                            f"VALIDATION SAMPLE PREDICTIONS (Random base sample {sample_idx} from batch of {batch_size})"
                        )

                        for tgt_field, task_token_id in task_configs:
                            ref_str = raw_item.get(tgt_field, "")
                            from data.utils import normalize_text

                            ref_str = normalize_text(ref_str)

                            src = [tokenizer.bos_token_id, task_token_id]
                            tgt = tokenizer.encode(ref_str, add_special_tokens=True)
                            if len(tgt) > 0 and tgt[0] == tokenizer.bos_token_id:
                                tgt = tgt[1:]

                            sources = [torch.tensor(src + tgt)]
                            targets = [torch.tensor([tokenizer.bos_token_id] + tgt)]
                            src_lengths = [len(src)]

                            source_padded = torch.nn.utils.rnn.pad_sequence(
                                sources,
                                batch_first=True,
                                padding_value=tokenizer.pad_token_id,
                            ).to(device)
                            target_padded = torch.nn.utils.rnn.pad_sequence(
                                targets,
                                batch_first=True,
                                padding_value=tokenizer.pad_token_id,
                            ).to(device)

                            batch_size_dummy, seq_len = source_padded.size()
                            src_lengths_tensor = torch.tensor(
                                src_lengths, dtype=torch.long
                            )
                            position_ids = (
                                torch.arange(seq_len)
                                .unsqueeze(0)
                                .expand(batch_size_dummy, -1)
                            )
                            partial_masks = (
                                position_ids < src_lengths_tensor.unsqueeze(1)
                            ).to(device)

                            test_batch = {
                                "id": torch.tensor([0]).to(device),
                                "net_input": {
                                    "src_tokens": source_padded,
                                    "src_lengths": torch.tensor(
                                        [len(s) for s in sources]
                                    ).to(device),
                                    "partial_masks": partial_masks,
                                    "audio_features": sample_audio_features,
                                    "audio_attention_mask": sample_audio_attention_mask,
                                },
                                "target": target_padded,
                                "nsentences": 1,
                                "ntokens": len(targets[0]),
                            }

                            test_hyps, _ = self.generator.generate(
                                raw_model, test_batch
                            )
                            hyp_str = self.generator.decode(test_hyps)[0]

                            print(f"--- Language: {tgt_field} ---")
                            print("TARGET:", ref_str)
                            print("PRED:", hyp_str)
                        print("=" * 80 + "\n")
                        self.has_printed_sample = True
                    else:
                        batch_size = inputs["net_input"]["src_tokens"].size(0)
                        random_idx = torch.randint(0, batch_size, (1,)).item()

                        mask = inputs["net_input"]["partial_masks"][random_idx]
                        src_tokens = inputs["net_input"]["src_tokens"][random_idx]
                        real_src_tokens = src_tokens[mask]

                        src_str = self.generator.decode(real_src_tokens[None, :])[0]
                        ref_str = self.generator.decode(
                            refs[random_idx : random_idx + 1]
                        )[0]
                        hyp_str = self.generator.decode(
                            hyps[random_idx : random_idx + 1]
                        )[0]

                        print("\n" + "=" * 80)
                        print(
                            f"VALIDATION SAMPLE PREDICTION (Random sample {random_idx} from batch of {batch_size})"
                        )
                        print("INPUT:", src_str)
                        print("TARGET:", ref_str)
                        print("PRED:", hyp_str)
                        print("=" * 80 + "\n")

                        self.has_printed_sample = True
            except Exception as e:  # noqa: BLE001
                print(f"Failed to print validation sample: {e}")
                try:
                    tokenizer = self.generator.tokenizer
                    is_multitask = (
                        hasattr(self, "_current_eval_dataset")
                        and self._current_eval_dataset is not None
                        and hasattr(self._current_eval_dataset, "task_configs")
                    ) or (
                        hasattr(self, "eval_dataset")
                        and self.eval_dataset is not None
                        and hasattr(self.eval_dataset, "task_configs")
                    )

                    if is_multitask:
                        task_configs = (
                            self._current_eval_dataset.task_configs
                            if (
                                hasattr(self, "_current_eval_dataset")
                                and self._current_eval_dataset is not None
                                and hasattr(self._current_eval_dataset, "task_configs")
                            )
                            else self.eval_dataset.task_configs
                        )

                        batch_size = inputs["net_input"]["src_tokens"].size(0)
                        random_idx = torch.randint(0, batch_size, (1,)).item()

                        audio_features = inputs["net_input"].get("audio_features", None)
                        audio_attention_mask = inputs["net_input"].get(
                            "audio_attention_mask", None
                        )
                        if audio_features is not None:
                            sample_audio_features = audio_features[
                                random_idx : random_idx + 1
                            ]
                            sample_audio_attention_mask = (
                                audio_attention_mask[random_idx : random_idx + 1]
                                if audio_attention_mask is not None
                                else None
                            )
                        else:
                            sample_audio_features = None
                            sample_audio_attention_mask = None

                        flat_index = inputs["id"][random_idx].item()
                        sample_idx = flat_index // len(task_configs)

                        dataset_obj = (
                            self._current_eval_dataset
                            if (
                                hasattr(self, "_current_eval_dataset")
                                and self._current_eval_dataset is not None
                            )
                            else self.eval_dataset
                        )
                        raw_item = dataset_obj.raw_data[sample_idx]
                        device = inputs["net_input"]["src_tokens"].device

                        print("\n" + "=" * 80)
                        print(
                            f"VALIDATION SAMPLE PREDICTIONS (Fallback Random base sample {sample_idx} from batch of {batch_size})"
                        )

                        for tgt_field, task_token_id in task_configs:
                            ref_str = raw_item.get(tgt_field, "")
                            from data.utils import normalize_text

                            ref_str = normalize_text(ref_str)

                            src = [tokenizer.bos_token_id, task_token_id]
                            tgt = tokenizer.encode(ref_str, add_special_tokens=True)
                            if len(tgt) > 0 and tgt[0] == tokenizer.bos_token_id:
                                tgt = tgt[1:]

                            sources = [torch.tensor(src + tgt)]
                            targets = [torch.tensor([tokenizer.bos_token_id] + tgt)]
                            src_lengths = [len(src)]

                            source_padded = torch.nn.utils.rnn.pad_sequence(
                                sources,
                                batch_first=True,
                                padding_value=tokenizer.pad_token_id,
                            ).to(device)
                            target_padded = torch.nn.utils.rnn.pad_sequence(
                                targets,
                                batch_first=True,
                                padding_value=tokenizer.pad_token_id,
                            ).to(device)

                            batch_size_dummy, seq_len = source_padded.size()
                            src_lengths_tensor = torch.tensor(
                                src_lengths, dtype=torch.long
                            )
                            position_ids = (
                                torch.arange(seq_len)
                                .unsqueeze(0)
                                .expand(batch_size_dummy, -1)
                            )
                            partial_masks = (
                                position_ids < src_lengths_tensor.unsqueeze(1)
                            ).to(device)

                            test_batch = {
                                "id": torch.tensor([0]).to(device),
                                "net_input": {
                                    "src_tokens": source_padded,
                                    "src_lengths": torch.tensor(
                                        [len(s) for s in sources]
                                    ).to(device),
                                    "partial_masks": partial_masks,
                                    "audio_features": sample_audio_features,
                                    "audio_attention_mask": sample_audio_attention_mask,
                                },
                                "target": target_padded,
                                "nsentences": 1,
                                "ntokens": len(targets[0]),
                            }

                            test_hyps, _ = self.generator.generate(
                                raw_model, test_batch
                            )
                            hyp_str = self.generator.decode(test_hyps)[0]

                            print(f"--- Language: {tgt_field} ---")
                            print("TARGET:", ref_str)
                            print("PRED:", hyp_str)
                        print("=" * 80 + "\n")
                        self.has_printed_sample = True
                    else:
                        batch_size = inputs["net_input"]["src_tokens"].size(0)
                        random_idx = torch.randint(0, batch_size, (1,)).item()

                        mask = inputs["net_input"]["partial_masks"][random_idx]
                        src_tokens = inputs["net_input"]["src_tokens"][random_idx]
                        real_src_tokens = src_tokens[mask]

                        src_str = self.generator.decode(real_src_tokens[None, :])[0]
                        ref_str = self.generator.decode(
                            refs[random_idx : random_idx + 1]
                        )[0]
                        hyp_str = self.generator.decode(
                            hyps[random_idx : random_idx + 1]
                        )[0]

                        print("\n" + "=" * 80)
                        print(
                            f"VALIDATION SAMPLE PREDICTION (Fallback Random sample {random_idx} from batch of {batch_size})"
                        )
                        print("INPUT:", src_str)
                        print("TARGET:", ref_str)
                        print("PRED:", hyp_str)
                        print("=" * 80 + "\n")
                        self.has_printed_sample = True
                except Exception as e2:  # noqa: BLE001
                    print(f"Fallback failed too: {e2}")

        if hasattr(self, "write_to") or not prediction_loss_only:
            hyps_seqs = self.generator.decode(hyps)
            refs_seqs = self.generator.decode(refs)

            if hasattr(self, "write_to"):
                inputs_seqs = self.generator.decode(inputs["net_input"]["src_tokens"])
                if history is not None:
                    # import ipdb; ipdb.set_trace()
                    history_seqs = [
                        [
                            self.generator.decode(step[None, :], preserve_special=True)[
                                0
                            ]
                            for step in his
                        ]
                        for his in history
                    ]
                    for index, src, hyp, ref, his in zip(
                        inputs["id"], inputs_seqs, hyps_seqs, refs_seqs, history_seqs
                    ):
                        index = index.item()
                        self.write_to.write(
                            f"SRC-{index}\t{src}\nHYP-{index}\t{hyp}\nREF-{index}\t{ref}\n"
                        )
                        for i, his_seq in enumerate(his):
                            self.write_to.write(f"STEP{i}-{index}\t{his_seq}\n")
                else:
                    for index, src, hyp, ref in zip(
                        inputs["id"], inputs_seqs, hyps_seqs, refs_seqs
                    ):
                        index = index.item()
                        self.write_to.write(
                            f"SRC-{index}\t{src}\nHYP-{index}\t{hyp}\nREF-{index}\t{ref}\n"
                        )

            if (not prediction_loss_only) and (self.compute_metrics is not None):
                # ── Determine which metrics to compute ──────────────────────
                active_metrics = (
                    self.args.eval_metrics
                    if self.args.eval_metrics
                    else (
                        [self.args.eval_metric]
                        if self.args.eval_metric != "none"
                        else []
                    )
                )

                if active_metrics:
                    sys_parts = []
                    ref_parts = []

                    for metric in active_metrics:
                        if metric == "bleu":
                            bleu = self.generator.compute_bleu(hyps_seqs, refs_seqs)
                            sys_parts.append(
                                torch.tensor(
                                    [*bleu.counts, bleu.sys_len], dtype=torch.float32
                                ).to(loss)
                            )
                            ref_parts.append(
                                torch.tensor(
                                    [*bleu.totals, bleu.ref_len], dtype=torch.float32
                                ).to(loss)
                            )
                        elif metric == "wer":
                            edit_dist, ref_words = self.generator.compute_wer(
                                hyps_seqs, refs_seqs
                            )
                            sys_parts.append(
                                torch.tensor([edit_dist], dtype=torch.float32).to(loss)
                            )
                            ref_parts.append(
                                torch.tensor(
                                    [float(ref_words)], dtype=torch.float32
                                ).to(loss)
                            )
                        elif metric == "rouge":
                            rouge = self.generator.compute_rouge(hyps_seqs, refs_seqs)
                            sys_parts.append(
                                torch.tensor([rouge], dtype=torch.float32).to(loss)
                            )
                            ref_parts.append(
                                torch.tensor(
                                    [float(len(hyps_seqs))], dtype=torch.float32
                                ).to(loss)
                            )

                    sys_stat = torch.cat(sys_parts).unsqueeze(0)
                    ref_stat = torch.cat(ref_parts).unsqueeze(0)
                    return (loss, sys_stat, ref_stat)

        return (loss, None, None)


class DiscreteDiffusionLengthTrainer(DiscreteDiffusionTrainer):
    """Trainer specialized for training the sequence length predictor."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute cross-entropy loss for sequence length prediction.

        Args:
            model: Model with length predictor.
            inputs: Batch dictionary.
            return_outputs: Whether to return logits.
            **kwargs: Additional keyword arguments.

        Returns:
            Loss tensor, or tuple of (loss, logits) if return_outputs is True.
        """
        # global global_step_step
        # global_step_step += 1
        # if global_step_step % 2 == 0:
        #     return super().compute_loss(model, inputs)
        raw_model = model.module if hasattr(model, "module") else model
        partial_masks = inputs["net_input"]["partial_masks"]
        partial_masks[:, 0] = True
        input_tokens = inputs["net_input"]["src_tokens"].masked_fill(
            ~partial_masks, raw_model.pad_id
        )
        max_index = input_tokens.ne(raw_model.pad_id).sum(dim=-1).max()
        input_tokens = input_tokens[:, :max_index]

        target = (
            (~partial_masks) & inputs["net_input"]["src_tokens"].ne(raw_model.pad_id)
        ).sum(-1).clamp(2) - 2  # -eos, 1->0
        logits = raw_model.forward_length(input_tokens)
        loss = F.cross_entropy(logits, target)
        return (loss, logits) if return_outputs else loss


def compute_length_metrics(
    eval_preds: EvalPrediction | tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    """Compute syllable and English length prediction metrics for the length stage.

    Args:
        eval_preds: ``EvalPrediction`` or tuple ``(predictions, label_ids)`` where
            ``predictions`` has shape ``[N, 3]`` (``pred_syl, pred_en, canvas_len``)
            and ``label_ids`` has shape ``[N, 2]`` (``true_syl, true_en``).

    Returns:
        Dictionary containing ``syl_mae``, ``syl_exact_acc``, ``syl_acc_pm1``,
        ``syl_acc_pm2``, ``en_mae``, ``coverage_rate``, and ``mean_wasted_slots``.
    """
    if isinstance(eval_preds, tuple):
        preds, labels = eval_preds
    else:
        preds, labels = eval_preds.predictions, eval_preds.label_ids

    preds = np.asarray(preds, dtype=np.float64).reshape(-1, 3)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1, 2)
    if len(preds) == 0:
        return {
            "syl_mae": 0.0,
            "syl_exact_acc": 0.0,
            "syl_acc_pm1": 0.0,
            "syl_acc_pm2": 0.0,
            "en_mae": 0.0,
            "coverage_rate": 0.0,
            "mean_wasted_slots": 0.0,
        }

    pred_syl = preds[:, 0]
    pred_en = preds[:, 1]
    canvas_len = preds[:, 2]
    true_syl = labels[:, 0]
    true_en = labels[:, 1]

    syl_err = np.abs(pred_syl - true_syl)
    en_err = np.abs(pred_en - true_en)
    required_len = true_en + 1.0  # +1 for EOS

    return {
        "syl_mae": float(np.mean(syl_err)),
        "syl_exact_acc": float(np.mean(syl_err == 0)),
        "syl_acc_pm1": float(np.mean(syl_err <= 1)),
        "syl_acc_pm2": float(np.mean(syl_err <= 2)),
        "en_mae": float(np.mean(en_err)),
        "coverage_rate": float(np.mean(canvas_len >= required_len)),
        "mean_wasted_slots": float(np.mean(canvas_len - required_len)),
    }


class SyllableLengthTrainer(DiscreteDiffusionTrainer):
    """Trainer for the separate Vietnamese syllable-count length predictor stage.

    Skips the diffusion forward pass entirely and trains only
    ``SyllableLengthPredictor`` on projected audio embeddings.
    """

    def __init__(self, *args, compute_metrics=None, **kwargs):
        """Initialize SyllableLengthTrainer with default length-stage metrics."""
        if compute_metrics is None:
            compute_metrics = compute_length_metrics
        train_args = (
            kwargs.get("args")
            if "args" in kwargs
            else (args[1] if len(args) > 1 else None)
        )
        if train_args is not None:
            train_args.remove_unused_columns = False
        super().__init__(*args, compute_metrics=compute_metrics, **kwargs)

    @staticmethod
    def _resolve_true_en_count(
        inputs: dict[str, Any], raw_model: nn.Module, device: torch.device
    ) -> torch.Tensor:
        """Return ground-truth English content token count ``[B]``."""
        net_input = inputs["net_input"]
        if "en_token_count" in net_input:
            return net_input["en_token_count"].to(device=device, dtype=torch.long)
        tgt = inputs["target"].to(device=device)
        valid_tgt = (
            tgt.ne(raw_model.pad_id)
            & tgt.ne(raw_model.bos_id)
            & tgt.ne(raw_model.eos_id)
        )
        return valid_tgt.sum(dim=-1).long()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute ``CE_syl + CE_en + 0.1 * SmoothL1_syl`` without running diffusion.

        Args:
            model: Diffusion model owning a frozen generator and trainable
                ``syllable_length_predictor``.
            inputs: Collated batch dictionary.
            return_outputs: Whether to return predictor outputs alongside loss.
            **kwargs: Unused additional Trainer arguments.

        Returns:
            Scalar loss tensor, or ``(loss, outputs)`` if ``return_outputs`` is True.
        """
        raw_model = model.module if hasattr(model, "module") else model
        net_input = inputs["net_input"]
        with torch.no_grad():
            audio_embeds, audio_mask = raw_model.encode_audio_for_length(
                audio_features=net_input.get("audio_features"),
                audio_attention_mask=net_input.get("audio_attention_mask"),
                precomputed_audio_embeds=net_input.get("precomputed_audio_embeds"),
                precomputed_audio_mask=net_input.get("precomputed_audio_mask"),
            )

        predictor = raw_model.syllable_length_predictor
        pred_dtype = next(predictor.parameters()).dtype
        true_syl = net_input["vi_syllable_count"].to(
            device=audio_embeds.device, dtype=torch.long
        )
        true_en = self._resolve_true_en_count(inputs, raw_model, audio_embeds.device)

        outputs = predictor(
            audio_embeds.to(dtype=pred_dtype),
            audio_mask,
            true_syllable_count=true_syl,
        )
        loss, loss_parts = predictor.compute_loss(outputs, true_syl, true_en)
        outputs["loss_parts"] = loss_parts
        return (loss, outputs) if return_outputs else loss

    @torch.no_grad()
    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate length predictor end-to-end without teacher forcing on syllables.

        Args:
            model: Model being evaluated.
            inputs: Collated evaluation batch.
            prediction_loss_only: Whether to skip metric tensor construction.
            ignore_keys: Unused keys to ignore.

        Returns:
            Tuple of ``(loss, preds, labels)`` tensors for ``compute_length_metrics``.
        """
        inputs = self._prepare_inputs(inputs)
        raw_model = model.module if hasattr(model, "module") else model
        net_input = inputs["net_input"]

        audio_embeds, audio_mask = raw_model.encode_audio_for_length(
            audio_features=net_input.get("audio_features"),
            audio_attention_mask=net_input.get("audio_attention_mask"),
            precomputed_audio_embeds=net_input.get("precomputed_audio_embeds"),
            precomputed_audio_mask=net_input.get("precomputed_audio_mask"),
        )
        predictor = raw_model.syllable_length_predictor
        pred_dtype = next(predictor.parameters()).dtype
        audio_embeds_cast = audio_embeds.to(dtype=pred_dtype)

        true_syl = net_input["vi_syllable_count"].to(
            device=audio_embeds.device, dtype=torch.long
        )
        true_en = self._resolve_true_en_count(inputs, raw_model, audio_embeds.device)

        tf_outputs = predictor(
            audio_embeds_cast, audio_mask, true_syllable_count=true_syl
        )
        loss, _ = predictor.compute_loss(tf_outputs, true_syl, true_en)

        if prediction_loss_only:
            return (loss.detach(), None, None)

        infer_outputs = predictor(
            audio_embeds_cast, audio_mask, true_syllable_count=None
        )
        pred_syl = infer_outputs["pred_syllable_count"]
        pred_en = infer_outputs["pred_en_len"]

        gen_args = getattr(self.generator, "args", None)
        ratio, buf_min, max_tgt = resolve_infer_buffer_params(
            raw_model,
            infer_buffer_ratio=getattr(gen_args, "infer_buffer_ratio", None),
            infer_buffer_min=getattr(gen_args, "infer_buffer_min", None),
        )

        canvas_lens = torch.tensor(
            [
                compute_canvas_length(
                    int(p.item()),
                    infer_buffer_ratio=ratio,
                    infer_buffer_min=buf_min,
                    max_target_len=max_tgt,
                )
                for p in pred_en
            ],
            device=loss.device,
            dtype=torch.float32,
        )

        preds = torch.stack(
            [pred_syl.float(), pred_en.float(), canvas_lens], dim=-1
        ).to(loss.device)
        labels = torch.stack([true_syl.float(), true_en.float()], dim=-1).to(
            loss.device
        )
        return (loss.detach(), preds, labels)

    @torch.no_grad()
    def collect_length_predictions(
        self, dataset: Dataset
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run ``SyllableLengthPredictor`` in inference mode over ``dataset``.

        Args:
            dataset: Evaluation/dev dataset yielding audio and target counts.

        Returns:
            Tuple of ``(pred_en_lens, true_en_lens)`` integer numpy arrays.
        """
        _, _, pred_en, true_en = self._collect_full_length_predictions(dataset)
        return pred_en, true_en

    @torch.no_grad()
    def _collect_full_length_predictions(
        self, dataset: Dataset
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Collect predicted and true syllable + English token counts over ``dataset``."""
        pred_syl, true_syl, pred_en, true_en, _ = (
            self._collect_full_length_predictions_with_frames(dataset)
        )
        return pred_syl, true_syl, pred_en, true_en

    @torch.no_grad()
    def _collect_full_length_predictions_with_frames(
        self, dataset: Dataset
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Collect predicted/true syllable & English token counts plus 50 Hz audio frame counts."""
        raw_model = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
        was_training = raw_model.training
        raw_model.eval()
        predictor = raw_model.syllable_length_predictor
        pred_dtype = next(predictor.parameters()).dtype

        # Build a dedicated DataLoader so Trainer._eval_dataloaders persistent-worker
        # caching never replays a capped periodic eval dataset for full dev/val splits.
        num_workers = int(getattr(self.args, "dataloader_num_workers", 0))
        dl_kwargs: dict[str, Any] = {
            "batch_size": int(self.args.eval_batch_size),
            "collate_fn": self.data_collator,
            "num_workers": num_workers,
            "pin_memory": bool(getattr(self.args, "dataloader_pin_memory", False)),
            "persistent_workers": False,
        }
        if num_workers > 0:
            prefetch = getattr(self.args, "dataloader_prefetch_factor", None)
            if prefetch is not None:
                dl_kwargs["prefetch_factor"] = prefetch
        dataloader = DataLoader(dataset, **dl_kwargs)
        pred_syl_list: list[np.ndarray] = []
        true_syl_list: list[np.ndarray] = []
        pred_en_list: list[np.ndarray] = []
        true_en_list: list[np.ndarray] = []
        frame_count_list: list[np.ndarray] = []

        try:
            for inputs in dataloader:
                inputs = self._prepare_inputs(inputs)
                net_input = inputs["net_input"]
                audio_embeds, audio_mask = raw_model.encode_audio_for_length(
                    audio_features=net_input.get("audio_features"),
                    audio_attention_mask=net_input.get("audio_attention_mask"),
                    precomputed_audio_embeds=net_input.get("precomputed_audio_embeds"),
                    precomputed_audio_mask=net_input.get("precomputed_audio_mask"),
                )
                outputs = predictor(
                    audio_embeds.to(dtype=pred_dtype),
                    audio_mask,
                    true_syllable_count=None,
                )
                true_syl = net_input["vi_syllable_count"].to(
                    device=audio_embeds.device, dtype=torch.long
                )
                true_en = self._resolve_true_en_count(
                    inputs, raw_model, audio_embeds.device
                )
                pred_syl_list.append(
                    outputs["pred_syllable_count"].detach().cpu().numpy()
                )
                true_syl_list.append(true_syl.detach().cpu().numpy())
                pred_en_list.append(outputs["pred_en_len"].detach().cpu().numpy())
                true_en_list.append(true_en.detach().cpu().numpy())
                frame_count_list.append(audio_mask.sum(dim=-1).detach().cpu().numpy())
        finally:
            if was_training:
                raw_model.train()

        if not pred_en_list:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty, empty, empty
        return (
            np.concatenate(pred_syl_list, axis=0).astype(np.int64),
            np.concatenate(true_syl_list, axis=0).astype(np.int64),
            np.concatenate(pred_en_list, axis=0).astype(np.int64),
            np.concatenate(true_en_list, axis=0).astype(np.int64),
            np.concatenate(frame_count_list, axis=0).astype(np.int64),
        )

    @torch.no_grad()
    def evaluate_length_split(
        self,
        dataset: Dataset,
        infer_buffer_ratio: float | None = None,
        infer_buffer_min: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate syllable MAE, English token MAE, and raw vs buffered coverage.

        Args:
            dataset: Evaluation dataset yielding audio and target counts.
            infer_buffer_ratio: Optional override for multiplicative buffer ratio.
            infer_buffer_min: Optional override for additive minimum buffer slots.

        Returns:
            Dictionary containing syllable metrics, English token MAE, raw
            coverage (``ratio=0.0, min=1``, no safety buffer), default coverage
            (``ratio=0.1, min=2``), and calibrated coverage + mean wasted slots.
        """
        raw_model = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
        ratio, buf_min, max_tgt = resolve_infer_buffer_params(
            raw_model,
            infer_buffer_ratio=infer_buffer_ratio,
            infer_buffer_min=infer_buffer_min,
        )
        pred_syl, true_syl, pred_en, true_en, frame_counts = (
            self._collect_full_length_predictions_with_frames(dataset)
        )
        if pred_en.size == 0:
            return {"num_samples": 0}

        syl_err = np.abs(pred_syl - true_syl)
        en_err = np.abs(pred_en - true_en)
        required = true_en + 1

        def _cov_and_waste(
            r: float, m: int, subset_mask: np.ndarray | None = None
        ) -> tuple[float, float]:
            sub_pred = pred_en if subset_mask is None else pred_en[subset_mask]
            sub_req = required if subset_mask is None else required[subset_mask]
            canvas = np.array(
                [
                    compute_canvas_length(
                        int(p),
                        infer_buffer_ratio=r,
                        infer_buffer_min=m,
                        max_target_len=max_tgt,
                    )
                    for p in sub_pred
                ],
                dtype=np.int64,
            )
            return float(np.mean(canvas >= sub_req)), float(np.mean(canvas - sub_req))

        raw_cov, raw_waste = _cov_and_waste(0.0, 1)
        def_cov, def_waste = _cov_and_waste(0.1, 2)
        cal_cov, cal_waste = _cov_and_waste(ratio, buf_min)

        duration_buckets: list[dict[str, Any]] = []
        for label, lo_fr, hi_fr in (
            ("<8s", 0, 400),
            ("8-12s", 400, 600),
            ("12-16s", 600, 800),
            (">16s", 800, 10**9),
        ):
            b_mask = (frame_counts >= lo_fr) & (frame_counts < hi_fr)
            b_count = int(np.sum(b_mask))
            if b_count == 0:
                continue
            b_raw_cov, _ = _cov_and_waste(0.0, 1, b_mask)
            b_cal_cov, b_cal_waste = _cov_and_waste(ratio, buf_min, b_mask)
            duration_buckets.append(
                {
                    "bucket": label,
                    "count": b_count,
                    "mean_frames": float(np.mean(frame_counts[b_mask])),
                    "syl_mae": float(np.mean(syl_err[b_mask])),
                    "en_mae": float(np.mean(en_err[b_mask])),
                    "raw_coverage": b_raw_cov,
                    "calibrated_coverage": b_cal_cov,
                    "calibrated_mean_wasted_slots": b_cal_waste,
                }
            )

        return {
            "num_samples": int(pred_en.size),
            "syl_mae": float(np.mean(syl_err)),
            "syl_exact_acc": float(np.mean(syl_err == 0)),
            "syl_acc_pm1": float(np.mean(syl_err <= 1)),
            "syl_acc_pm2": float(np.mean(syl_err <= 2)),
            "en_mae": float(np.mean(en_err)),
            "raw_coverage": raw_cov,
            "raw_mean_wasted_slots": raw_waste,
            "default_ratio": 0.1,
            "default_min": 2,
            "default_coverage": def_cov,
            "default_mean_wasted_slots": def_waste,
            "infer_buffer_ratio": float(ratio),
            "infer_buffer_min": int(buf_min),
            "calibrated_coverage": cal_cov,
            "calibrated_mean_wasted_slots": cal_waste,
            "duration_buckets": duration_buckets,
        }

    def calibrate_buffer(
        self,
        dev_dataset: Dataset,
        coverage_target: float | None = None,
        save_checkpoint: bool = True,
    ) -> dict[str, Any]:
        """Calibrate inference buffer parameters on ``dev_dataset`` and persist to config.

        Args:
            dev_dataset: Held-out dev split (never ``data/validation``).
            coverage_target: Optional override for ``args.length_coverage_target``.
            save_checkpoint: Whether to save updated model & checkpoint config files.

        Returns:
            Calibration summary dictionary from :func:`calibrate_inference_buffer`.
        """
        raw_model = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
        predictor = getattr(raw_model, "syllable_length_predictor", None)
        if predictor is None:
            raise ValueError(
                "calibrate_buffer requires syllable_length_predictor to be initialized."
            )

        target = float(
            coverage_target
            if coverage_target is not None
            else getattr(self.args, "length_coverage_target", 0.97)
        )
        _, _, max_tgt = resolve_infer_buffer_params(raw_model)

        pred_en, true_en = self.collect_length_predictions(dev_dataset)
        result = calibrate_inference_buffer(
            pred_en,
            true_en,
            coverage_target=target,
            max_target_len=max_tgt,
        )

        chosen_ratio = result["chosen_ratio"]
        chosen_min = result["chosen_min"]

        if getattr(raw_model, "args", None) is not None:
            raw_model.args.infer_buffer_ratio = chosen_ratio
            raw_model.args.infer_buffer_min = chosen_min
        if getattr(raw_model, "config", None) is not None:
            raw_model.config.infer_buffer_ratio = chosen_ratio
            raw_model.config.infer_buffer_min = chosen_min
            raw_model.config.length_coverage_target = target
        if (
            self.generator is not None
            and getattr(self.generator, "args", None) is not None
        ):
            self.generator.args.infer_buffer_ratio = chosen_ratio
            self.generator.args.infer_buffer_min = chosen_min

        if is_master():
            print("\n" + "=" * 72)
            print(
                f"INFERENCE BUFFER CALIBRATION (dev N={result['num_samples']}, "
                f"target={target:.2%}, reached={result['target_reached']})"
            )
            print(
                f"  Chosen  (ratio={chosen_ratio:.2f}, min={chosen_min}): "
                f"coverage={result['chosen_coverage']:.4f} ({result['chosen_coverage']:.2%}), "
                f"mean_wasted_slots={result['chosen_mean_wasted_slots']:.4f}"
            )
            print(
                f"  Default (ratio={result['default_ratio']:.2f}, min={result['default_min']}): "
                f"coverage={result['default_coverage']:.4f} ({result['default_coverage']:.2%}), "
                f"mean_wasted_slots={result['default_mean_wasted_slots']:.4f}"
            )
            print("=" * 72 + "\n")

            if save_checkpoint:
                self._persist_calibrated_buffer_config(raw_model, result)

        return result

    def _persist_calibrated_buffer_config(
        self, raw_model: nn.Module, result: dict[str, Any]
    ) -> None:
        """Persist calibrated buffer settings to checkpoint and experiment configs."""
        output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.save_model(output_dir)

        candidate_dirs = [output_dir]
        best_ckpt = getattr(self.state, "best_model_checkpoint", None)
        if best_ckpt and os.path.isdir(best_ckpt) and best_ckpt not in candidate_dirs:
            candidate_dirs.append(best_ckpt)

        for target_dir in candidate_dirs:
            if isinstance(raw_model, PreTrainedModel):
                raw_model.config.save_pretrained(target_dir)
            else:
                _save_xlmr_checkpoint_config(raw_model, target_dir, self.args)
            calib_path = os.path.join(target_dir, "length_calibration.json")
            with open(calib_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)

        args_json_path = os.path.join(output_dir, "args.json")
        if os.path.isfile(args_json_path):
            with open(args_json_path, encoding="utf-8") as f:
                saved_args = json.load(f)
            saved_args.setdefault("generator", {})
            saved_args["generator"]["infer_buffer_ratio"] = result["chosen_ratio"]
            saved_args["generator"]["infer_buffer_min"] = result["chosen_min"]
            saved_args.setdefault("model", {})
            saved_args["model"]["infer_buffer_ratio"] = result["chosen_ratio"]
            saved_args["model"]["infer_buffer_min"] = result["chosen_min"]
            saved_args.setdefault("train", {})
            saved_args["train"]["length_coverage_target"] = result["coverage_target"]
            with open(args_json_path, "w", encoding="utf-8") as f:
                json.dump(saved_args, f, indent=4)


def _save_xlmr_checkpoint_config(
    raw_model: nn.Module, target_dir: str, train_args: Any = None
) -> None:
    """Write or update ``config.json`` and ``model_args.json`` in ``target_dir``."""
    from model.configuration_dlm import DiscreteDiffusionConfig
    from utils import argument_filter

    config_path = os.path.join(target_dir, "config.json")
    model_args_path = os.path.join(target_dir, "model_args.json")
    model_args = getattr(raw_model, "args", None)
    ratio, buf_min, max_tgt = resolve_infer_buffer_params(raw_model)
    cov_target = float(
        getattr(
            train_args,
            "length_coverage_target",
            getattr(getattr(raw_model, "config", None), "length_coverage_target", 0.97),
        )
    )
    local_attn = getattr(model_args, "modernbert_local_attention", None)
    downsample_factor = int(getattr(model_args, "audio_downsample_factor", 1) or 1)
    projector_type = str(getattr(model_args, "audio_projector_type", "linear"))

    model_args_payload = (
        argument_filter(dict(vars(model_args)))
        if model_args is not None and hasattr(model_args, "__dict__")
        else {}
    )
    if local_attn is not None:
        model_args_payload["modernbert_local_attention"] = int(local_attn)
    model_args_payload["audio_downsample_factor"] = downsample_factor
    model_args_payload["audio_projector_type"] = projector_type
    with open(model_args_path, "w", encoding="utf-8") as f:
        json.dump(model_args_payload, f, indent=2)

    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as f:
            cfg_dict = json.load(f)
        cfg_dict["infer_buffer_ratio"] = ratio
        cfg_dict["infer_buffer_min"] = buf_min
        cfg_dict["length_coverage_target"] = cov_target
        if local_attn is not None:
            cfg_dict["modernbert_local_attention"] = int(local_attn)
            if isinstance(cfg_dict.get("backbone_config"), dict):
                cfg_dict["backbone_config"]["local_attention"] = int(local_attn)
        cfg_dict["audio_downsample_factor"] = downsample_factor
        cfg_dict["audio_projector_type"] = projector_type
        cfg_dict["length_mode"] = getattr(model_args, "length_mode", "legacy")
        cfg_dict["max_syllables"] = int(getattr(model_args, "max_syllables", 128))
        cfg_dict["max_target_len"] = int(max_tgt)
        cfg_dict["syllable_length_nhead"] = int(
            getattr(model_args, "syllable_length_nhead", 4)
        )
        cfg_dict["syllable_length_dropout"] = float(
            getattr(model_args, "syllable_length_dropout", 0.1)
        )
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2)
        return

    backbone_cfg = (
        raw_model.config.to_dict()
        if hasattr(getattr(raw_model, "config", None), "to_dict")
        else getattr(raw_model, "config", None)
    )
    dlm_cfg = DiscreteDiffusionConfig(
        backbone_config=backbone_cfg,
        num_diffusion_timesteps=getattr(model_args, "num_diffusion_timesteps", 50),
        diffusion_type=getattr(model_args, "diffusion_type", "absorbing"),
        attention_strategy=getattr(model_args, "attention_strategy", "full"),
        vocab_pad_to_multiple=getattr(model_args, "vocab_pad_to_multiple", 1),
        mask_token_id=getattr(raw_model, "mask_id", None),
        bos_token_id=getattr(raw_model, "bos_id", None),
        eos_token_id=getattr(raw_model, "eos_id", None),
        pad_token_id=getattr(raw_model, "pad_id", None),
        argmax_decoding=True,
        pretrained_audio_encoder=getattr(model_args, "pretrained_audio_encoder", False),
        audio_fusion_strategy=getattr(model_args, "audio_fusion_strategy", "prefix"),
        tokenizer_type=getattr(model_args, "tokenizer_type", "pruned"),
        use_modality_embedding=getattr(model_args, "use_modality_embedding", True),
        use_train_buffer=getattr(model_args, "use_train_buffer", True),
        train_buffer_ratio=getattr(model_args, "train_buffer_ratio", 0.25),
        train_buffer_min=getattr(model_args, "train_buffer_min", 4),
        length_mode=getattr(model_args, "length_mode", "legacy"),
        max_syllables=getattr(model_args, "max_syllables", 128),
        max_target_len=max_tgt,
        syllable_length_nhead=getattr(model_args, "syllable_length_nhead", 4),
        syllable_length_dropout=getattr(model_args, "syllable_length_dropout", 0.1),
        infer_buffer_ratio=ratio,
        infer_buffer_min=buf_min,
        length_coverage_target=cov_target,
        skip_legacy_length_head=(
            bool(getattr(model_args, "skip_legacy_length_head", False))
            and not bool(getattr(model_args, "train_length", False))
        ),
        load_audio_encoder=getattr(model_args, "load_audio_encoder", True),
        audio_hidden_size=getattr(model_args, "audio_hidden_size", None),
        modernbert_local_attention=local_attn,
        audio_downsample_factor=downsample_factor,
        audio_projector_type=projector_type,
        dataset_type=getattr(model_args, "dataset_type", "vi2en_mmbert"),
        audio_encoder_name=getattr(
            model_args,
            "audio_encoder_name",
            "UsefulSensors/moonshine-streaming-medium",
        ),
    )
    dlm_cfg.auto_map = {
        "AutoConfig": "configuration_dlm.DiscreteDiffusionConfig",
        "AutoModel": "modeling_dlm.DiscreteDiffusionModel",
        "AutoModelForMaskedLM": "modeling_dlm.DiscreteDiffusionModel",
    }
    dlm_cfg.to_json_file(config_path)


# =============================================================================
# Streaming Diffusion Trainer
# =============================================================================


class StreamingDiffusionTrainer(DiscreteDiffusionTrainer):
    """Trainer for Streaming Discrete Diffusion.

    Key differences from DiscreteDiffusionTrainer:
    1. Per-chunk audio encoding through frozen Moonshine + adapter
    2. Streaming diffusion q_sample (mask text tokens)
    3. Position-weighted CE loss (supported=2.0, unsupported=0.3)
    4. Timestep weighting (linear schedule)
    5. Optional confidence calibration loss
    """

    def get_eval_dataloader(self, eval_dataset=None):
        """Use the standard collator for evaluation since eval data isn't streaming-augmented."""
        from data.collator import DiscreteDiffusionDataCollator

        tokenizer = (
            self.model.module.tokenizer
            if hasattr(self.model, "module")
            else self.model.tokenizer
        )
        original_collator = self.data_collator
        self.data_collator = DiscreteDiffusionDataCollator(
            bos_id=tokenizer.bos_token_id,
            eos_id=tokenizer.eos_token_id,
            pad_id=tokenizer.pad_token_id,
        )
        dataloader = super().get_eval_dataloader(eval_dataset)
        self.data_collator = original_collator
        return dataloader

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute streaming diffusion loss with position and confidence weighting.

        Args:
            model: Streaming diffusion model.
            inputs: Batch dictionary containing audio chunks and text tokens.
            return_outputs: Whether to return outputs.
            **kwargs: Additional keyword arguments.

        Returns:
            Computed loss tensor or tuple of (loss, outputs).
        """
        # During evaluation, inputs come in standard format (no audio_chunks).
        # Delegate to the parent's compute_loss which handles standard format.
        if "audio_chunks" not in inputs:
            return DiscreteDiffusionTrainer.compute_loss(
                self, model, inputs, return_outputs=return_outputs, **kwargs
            )

        raw_model = model.module if hasattr(model, "module") else model

        audio_chunks = inputs["audio_chunks"]  # [B, num_chunks, chunk_samples]
        audio_mask = inputs["audio_mask"]  # [B, num_chunks]
        text_ids = inputs["text_ids"]  # [B, text_len]
        text_mask = inputs["text_mask"]  # [B, text_len]
        _support_ratios = inputs["support_ratios"]  # [B]
        supported_lens = inputs["supported_lens"]  # [B]
        total_chunks = inputs.get("total_chunks")  # [B] or None
        task_token_ids = inputs.get("task_token_ids")  # [B] or None

        B, T_len = text_ids.shape
        device = text_ids.device

        # Get streaming config from model
        num_timesteps = getattr(raw_model, "num_diffusion_timesteps", 50)
        mask_id = raw_model.mask_id
        loss_weight_supported = getattr(raw_model, "loss_weight_supported", 2.0)
        loss_weight_unsupported = getattr(raw_model, "loss_weight_unsupported", 0.3)
        use_confidence_calibration = getattr(
            raw_model, "use_confidence_calibration", False
        )

        # === 1. ENCODE AUDIO (batched across chunks) ===
        audio_embeds_list = []
        last_chunk_embeds_list = []

        # Gather all visible chunks across the batch
        all_visible_chunks = []
        batch_chunk_counts = []

        for b in range(B):
            visible_mask = audio_mask[b]
            visible_chunks = audio_chunks[b][visible_mask]

            if visible_chunks.shape[0] == 0:
                batch_chunk_counts.append(0)
            else:
                all_visible_chunks.append(visible_chunks)
                batch_chunk_counts.append(visible_chunks.shape[0])

        if len(all_visible_chunks) > 0:
            batched_chunks = torch.cat(
                all_visible_chunks, dim=0
            )  # [total_visible_chunks, chunk_samples]

            if inputs.get("is_precomputed", False):
                batched_embeds = batched_chunks
            else:
                with torch.no_grad():
                    batched_embeds = raw_model.audio_encoder(batched_chunks)
                    if hasattr(batched_embeds, "last_hidden_state"):
                        batched_embeds = batched_embeds.last_hidden_state

            # Project through adapter
            batched_projected = raw_model.audio_adapter(
                batched_embeds
            )  # [total_visible_chunks, tokens, D]

            # Compress through Q-Former resampler
            if (
                hasattr(raw_model, "audio_resampler")
                and raw_model.audio_resampler is not None
            ):
                batched_projected = raw_model.audio_resampler(batched_projected)

            # Split back to individual samples
            projected_splits = torch.split(
                batched_projected, [c for c in batch_chunk_counts if c > 0]
            )

            split_idx = 0
            for b in range(B):
                if batch_chunk_counts[b] == 0:
                    audio_embeds_list.append(
                        torch.zeros(1, raw_model.config.hidden_size, device=device)
                    )
                else:
                    projected = projected_splits[split_idx]
                    last_chunk_embeds_list.append(projected[-1])
                    audio_embeds_list.append(projected.reshape(-1, projected.shape[-1]))
                    split_idx += 1
        else:
            # Fallback if ALL chunks in batch are empty
            for b in range(B):
                audio_embeds_list.append(
                    torch.zeros(1, raw_model.config.hidden_size, device=device)
                )

        # Pad audio embeddings to same length
        max_audio_len = max(a.shape[0] for a in audio_embeds_list)
        audio_embeds = torch.zeros(
            B, max_audio_len, raw_model.config.hidden_size, device=device
        )
        audio_attention_mask = torch.zeros(
            B, max_audio_len, dtype=torch.bool, device=device
        )
        for b, a in enumerate(audio_embeds_list):
            audio_embeds[b, : a.shape[0]] = a
            audio_attention_mask[b, : a.shape[0]] = True

        remask_output = None
        remask_stage = getattr(raw_model.args, "remask_training_stage", "disabled")
        if remask_stage != "disabled":
            reference = text_ids
            protected = ~text_mask.bool()
            supported = (
                torch.arange(T_len, device=device)[None, :] < supported_lens[:, None]
            )
            if task_token_ids is not None:
                reference = torch.cat([task_token_ids[:, None], reference], dim=1)
                protected = torch.cat(
                    [torch.ones(B, 1, dtype=torch.bool, device=device), protected],
                    dim=1,
                )
                supported = torch.cat(
                    [torch.zeros(B, 1, dtype=torch.bool, device=device), supported],
                    dim=1,
                )
            text_attention = reference.ne(raw_model.pad_id)
            # Draft under the previous prefix, then evaluate with newly arrived audio.
            # Keep one chunk for rows that have no earlier prefix.
            old_audio_mask = audio_attention_mask.clone()
            for b, count in enumerate(batch_chunk_counts):
                if count > 1:
                    chunk_len = audio_embeds_list[b].shape[0] // count
                    old_audio_mask[b, (count - 1) * chunk_len :] = False
            current_kwargs = {
                "attention_mask": text_attention,
                "projected_audio_hidden": audio_embeds,
                "projected_audio_mask": audio_attention_mask,
            }
            old_kwargs = dict(current_kwargs, projected_audio_mask=old_audio_mask)
            remask_output = model(
                reference,
                protected,
                remask_training_labels=reference,
                remask_supported=supported,
                remask_rollout_kwargs=old_kwargs,
                **current_kwargs,
            )
            if remask_stage == "detector":
                return (
                    (remask_output["loss"], remask_output)
                    if return_outputs
                    else remask_output["loss"]
                )

        # === 2. DIFFUSION FORWARD (q_sample) ===
        # Sample timestep t ∈ {1, ..., T}
        t = torch.randint(1, num_timesteps + 1, (B,), device=device)

        # Maskable mask: only mask text tokens (not special tokens)
        maskable_mask = text_mask.clone()
        maskable_mask[:, 0] = False  # Don't mask BOS

        # q_sample: add MASK according to timestep
        u = torch.rand_like(text_ids.float())
        mask_prob = t.float().unsqueeze(1) / num_timesteps  # [B, 1]
        mask_indices = (u < mask_prob) & maskable_mask
        x_t = text_ids.masked_fill(mask_indices, mask_id)

        # === 3. PREPEND TASK TOKEN (if available) ===
        if task_token_ids is not None:
            task_tensor = task_token_ids.unsqueeze(1)  # [B, 1]
            model_input = torch.cat([task_tensor, x_t], dim=1)  # [B, 1 + text_len]
            task_mask = torch.ones((B, 1), dtype=torch.bool, device=device)
            attention_mask = torch.cat([task_mask, text_mask.bool()], dim=1)
        else:
            model_input = x_t
            attention_mask = text_mask.bool()

        # === 4. FORWARD THROUGH BACKBONE ===
        logits, _ = raw_model.backbone(
            input_ids=model_input,
            attention_mask=attention_mask,
            audio_hidden=audio_embeds,
            audio_attention_mask=audio_attention_mask,
        )

        # Remove task token position from logits
        if task_token_ids is not None:
            logits = logits[:, 1:, :]  # [B, text_len, vocab]

        # === 5. STREAMING LOSS ===
        # 5a. Position weighting (supported vs unsupported regions)
        position_weights = torch.ones(B, T_len, device=device)
        for b in range(B):
            sup_len = supported_lens[b].item()
            position_weights[b, :sup_len] = loss_weight_supported
            position_weights[b, sup_len:] = loss_weight_unsupported

        # 5b. Timestep weighting (linear: higher weight for less noisy steps)
        timestep_weights = (num_timesteps - (t.float() - 1)).unsqueeze(1)  # [B, 1]

        # 5c. Cross-entropy (only on masked positions)
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            text_ids.reshape(-1),
            reduction="none",
        ).reshape(B, T_len)

        # 5d. Combined weighted loss
        loss_mask = mask_indices.float()  # Only compute loss on masked positions
        weighted_loss = ce * position_weights * loss_mask * timestep_weights

        # Normalize
        num_masked = loss_mask.sum(dim=1).clamp(min=1)  # [B]
        loss_per_sample = weighted_loss.sum(dim=1) / num_masked
        loss = loss_per_sample.mean()

        # === 6. (Optional) Confidence Calibration Loss ===
        if use_confidence_calibration:
            probs = F.softmax(logits.detach(), dim=-1)
            max_probs = probs.max(dim=-1).values  # [B, text_len]

            # Unsupported region mask
            unsupported_mask = torch.zeros(B, T_len, device=device)
            for b in range(B):
                sup_len = supported_lens[b].item()
                unsupported_mask[b, sup_len:] = 1.0

            # Penalize confidence > 0.5 in unsupported regions
            overconfident = (max_probs - 0.5).clamp(min=0) * unsupported_mask
            cal_loss = overconfident.sum() / unsupported_mask.sum().clamp(min=1)

            loss = loss + 0.1 * cal_loss

        # === 7. Length Predictor Loss ===
        if (
            hasattr(raw_model, "streaming_length_predictor")
            and total_chunks is not None
        ):
            # Predict for the last chunk
            last_chunk_embeds = torch.stack(last_chunk_embeds_list)  # [B, tokens, D]

            # Context: roughly last 32 tokens from supported length
            # Note: During training, we simplify context since it's hard to extract precisely
            context_ids = []
            for b in range(B):
                sl = supported_lens[b].item()
                start = max(0, sl - 32)
                ctx = text_ids[b, start:sl]
                # Pad to 32 if needed
                if ctx.shape[0] < 32:
                    ctx = F.pad(ctx, (32 - ctx.shape[0], 0), value=mask_id)
                context_ids.append(ctx)
            context_ids = torch.stack(context_ids)  # [B, 32]

            # Forward length predictor
            length_logits = raw_model.streaming_length_predictor(
                last_chunk_embeds, context_ids
            )

            # Ground truth: N / total_chunks
            N = text_mask.sum(dim=1).float()
            gt_lengths = (N / total_chunks.float()).round().long()
            max_tokens = raw_model.streaming_length_predictor.max_output_tokens
            gt_lengths = gt_lengths.clamp(min=0, max=max_tokens)

            # Length loss
            length_loss = F.cross_entropy(length_logits, gt_lengths)

            # Add to total loss
            loss = loss + 0.2 * length_loss

        if remask_output is not None:
            loss = loss + remask_output["loss"]
        if return_outputs:
            return loss, {"logits": logits}
        return loss
