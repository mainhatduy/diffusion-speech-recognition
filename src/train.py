"""Training script for discrete diffusion speech recognition and translation models."""

import warnings

warnings.filterwarnings(
    "ignore", category=UserWarning, message=".*pkg_resources is deprecated.*"
)


import json
import os
import sys

import transformers
from dotenv import load_dotenv
from transformers.trainer_utils import get_last_checkpoint

from data.dd_data import (
    DiscreteDiffusionDataArguments,
    load_data,
)
from dd_generator import (
    DiscreteDiffusionGenerator,
    DiscreteDiffusionGeneratorArguments,
    MergeBLEU,
    MergeRouge,
    MergeWER,
    MultiMetric,
)
from model.dd_model import DiscreteDiffusionModelArguments
from trainer.dd_trainer import (
    DiscreteDiffusionLengthTrainer,
    DiscreteDiffusionTrainer,
    DiscreteDiffusionTrainingArguments,
    StreamingDiffusionTrainer,
    SyllableLengthTrainer,
    compute_length_metrics,
)
from utils import argument_filter, is_master, load_ckpt, load_model_tokenizer


def parse_args():
    """Parse training, data, model, and generator configuration arguments."""
    parser = transformers.HfArgumentParser(
        (
            DiscreteDiffusionDataArguments,  # data
            DiscreteDiffusionModelArguments,  # model
            DiscreteDiffusionTrainingArguments,
            DiscreteDiffusionGeneratorArguments,  # generation
        )
    )

    # Check if a config file is provided as the first argument
    if len(sys.argv) >= 2 and sys.argv[1].endswith(".json"):
        config_file = sys.argv[1]
        with open(config_file, "r") as f:
            config = json.load(f)
        renamed_arguments = {
            old_name: new_name
            for old_name, new_name in {
                "streaming": "stream_dataset_from_hub",
                "streaming_augmentation": "enable_streaming_architecture",
            }.items()
            if old_name in config
        }
        if renamed_arguments:
            migrations = ", ".join(
                f"'{old_name}' -> '{new_name}'"
                for old_name, new_name in renamed_arguments.items()
            )
            raise ValueError(f"Renamed configuration argument(s): {migrations}")
        data_args, model_args, train_args, gen_args = parser.parse_json_file(
            json_file=config_file, allow_extra_keys=True
        )
        # Manually override resume_from_checkpoint if passed in command line
        if "--resume_from_checkpoint" in sys.argv:
            idx = sys.argv.index("--resume_from_checkpoint")
            if idx + 1 < len(sys.argv):
                train_args.resume_from_checkpoint = sys.argv[idx + 1]
    else:
        # Parse from command line arguments (original behavior)
        data_args, model_args, train_args, gen_args = (
            parser.parse_args_into_dataclasses()
        )

    if train_args.resume_from_checkpoint is None and os.path.exists(
        train_args.output_dir
    ):
        train_args.resume_from_checkpoint = get_last_checkpoint(train_args.output_dir)

    # dump the arguments
    if is_master():
        if not os.path.exists(train_args.output_dir):
            os.makedirs(train_args.output_dir)
        d = {
            "data": argument_filter(data_args.__dict__),
            "generator": argument_filter(gen_args.__dict__),
            "model": argument_filter(model_args.__dict__),
            "train": argument_filter(train_args.__dict__),
        }
        if train_args.deepspeed is not None:
            with open(train_args.deepspeed, "r") as f:
                ds = json.load(f)
            d["deepspeed"] = ds
        with open(f"{train_args.output_dir}/args.json", "w") as f:
            json.dump(d, f, indent=4)
    return data_args, model_args, train_args, gen_args


def main():
    """Main training routine initializing dataset, model, and trainer."""
    # Load environment variables from .env file
    load_dotenv()

    # Set WandB API key from environment
    if os.getenv("WANDB_TOKEN"):
        os.environ["WANDB_API_KEY"] = os.getenv("WANDB_TOKEN")

    data_args, model_args, train_args, gen_args = parse_args()

    # Initialize WandB if enabled
    if "wandb" in train_args.report_to:
        # Set WandB project and run name from config
        if not os.getenv("WANDB_PROJECT"):
            wandb_project = getattr(train_args, "wandb_project", "mlm-to-dlm")
            os.environ["WANDB_PROJECT"] = wandb_project
        if not os.getenv("WANDB_RUN_NAME"):
            wandb_run_name = getattr(train_args, "run_name", None)
            if wandb_run_name:
                os.environ["WANDB_RUN_NAME"] = wandb_run_name

    # init model
    # Pass dataset_type info to model_args so model knows whether to initialize audio encoder
    model_args.dataset_type = data_args.dataset_type
    if hasattr(data_args, "audio_encoder_name"):
        model_args.audio_encoder_name = data_args.audio_encoder_name
    if hasattr(data_args, "enable_streaming_architecture"):
        model_args.enable_streaming_architecture = (
            data_args.enable_streaming_architecture
        )
    model_args.train_length = bool(getattr(train_args, "train_length", False))
    if getattr(gen_args, "infer_buffer_ratio", None) is not None:
        model_args.infer_buffer_ratio = gen_args.infer_buffer_ratio
    if getattr(gen_args, "infer_buffer_min", None) is not None:
        model_args.infer_buffer_min = gen_args.infer_buffer_min
    model, tokenizer = load_model_tokenizer(model_args, do_train=True)

    # load datasets
    data_args.length_group_batch_size = train_args.per_device_train_batch_size
    (train_set, valid_set, _test_set), collator = load_data(
        data_args, model_args, tokenizer
    )
    generator = DiscreteDiffusionGenerator(gen_args, tokenizer=tokenizer)

    # resume checkpoint
    if train_args.finetune_from_model is not None:
        model = load_ckpt(model, train_args.finetune_from_model)

    if getattr(train_args, "length_training_stage", False):
        model.configure_length_training(True)

    # build trainer
    metric = None
    if getattr(train_args, "length_training_stage", False):
        metric = compute_length_metrics
        Trainer = SyllableLengthTrainer
    else:
        if (
            train_args.eval_metrics
        ):  # multi-metric path (eval_metrics list takes priority)
            metric = MultiMetric(train_args.eval_metrics)
        elif train_args.eval_metric == "bleu":
            metric = MergeBLEU()
        elif train_args.eval_metric == "rouge":
            metric = MergeRouge()
        elif train_args.eval_metric == "wer":
            metric = MergeWER()
        if getattr(data_args, "enable_streaming_architecture", False):
            Trainer = StreamingDiffusionTrainer
        else:
            Trainer = (
                DiscreteDiffusionTrainer
                if not train_args.train_length
                else DiscreteDiffusionLengthTrainer
            )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_set,
        eval_dataset=valid_set,
        generator=generator,
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=metric,
    )
    # Save tokenizer alongside the model so that the task special tokens
    # (<vi_en>, <vi_zh>, <vi_ko>) are preserved in every checkpoint directory.
    if is_master():
        tokenizer.save_pretrained(train_args.output_dir)
        print(
            f"[train] Tokenizer saved to '{train_args.output_dir}' (vocab size: {len(tokenizer)})"
        )

    # train!
    trainer.train(resume_from_checkpoint=train_args.resume_from_checkpoint)

    if (
        getattr(train_args, "length_training_stage", False)
        and data_args.dataset_type == "vi2en_mmbert"
    ):
        from data.vi2en_mmbert import StreamingVi2EnMmBertDataset

        dev_set = StreamingVi2EnMmBertDataset.load_dev_data(
            data_args, tokenizer, model_args=model_args
        )
        if dev_set is not None:
            trainer.calibrate_buffer(
                dev_set,
                coverage_target=getattr(train_args, "length_coverage_target", 0.97),
                save_checkpoint=True,
            )
        elif is_master():
            print(
                "[train] Skipping inference buffer calibration: no data/dev/*.parquet "
                "found (never falling back to data/validation)."
            )


if __name__ == "__main__":
    main()
