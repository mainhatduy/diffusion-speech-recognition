"""Evaluation script for discrete diffusion speech models."""

import dataclasses
import json
import os
from copy import deepcopy
from dataclasses import dataclass, field

import transformers
from dotenv import load_dotenv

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
    DiscreteDiffusionTrainer,
    DiscreteDiffusionTrainingArguments,
)
from utils import load_ckpt, load_model_tokenizer


@dataclass
class DiscreteDiffusionEvalArguments:
    """Arguments controlling evaluation checkpoint loading and output paths."""

    ckpt_args_file: str = field(
        default="", metadata={"help": "args file to load config"}
    )
    no_compute_loss: bool = field(
        default=False, metadata={"help": "whether to ignore computing loss"}
    )
    prediction_write_to: str = field(default=None)


@dataclass
class DiscreteDiffusionEvalDataArguments(DiscreteDiffusionDataArguments):
    """Data arguments extended with multiple evaluation dataset paths."""

    data_path: list[str] = field(default_factory=list)


def main():
    """Run discrete diffusion evaluation loop across evaluation datasets."""
    load_dotenv()
    parser = transformers.HfArgumentParser(
        (
            DiscreteDiffusionEvalArguments,
            DiscreteDiffusionTrainingArguments,
            DiscreteDiffusionEvalDataArguments,
            DiscreteDiffusionGeneratorArguments,
        )
    )
    eval_args, train_args, data_args, gen_args = parser.parse_args_into_dataclasses()

    with open(eval_args.ckpt_args_file, "r") as f:
        config = json.load(f)
    model_args = config["model"]
    acceptable_model_args_keys = {
        item.name
        for item in dataclasses.fields(DiscreteDiffusionModelArguments)
        if item.init
    }
    for key in list(model_args.keys()):
        if key not in acceptable_model_args_keys:
            del model_args[key]
    model_args = DiscreteDiffusionModelArguments(**model_args)

    model, tokenizer = load_model_tokenizer(model_args, do_train=False)

    metric = None
    if train_args.eval_metrics:  # multi-metric path (eval_metrics list takes priority)
        metric = MultiMetric(train_args.eval_metrics)
    elif train_args.eval_metric == "bleu":
        metric = MergeBLEU()
    elif train_args.eval_metric == "rouge":
        metric = MergeRouge()
    elif train_args.eval_metric == "wer":
        metric = MergeWER()

    model = load_ckpt(model, train_args.resume_from_checkpoint)

    if eval_args.prediction_write_to is not None:
        os.makedirs(eval_args.prediction_write_to, exist_ok=True)

    for data_path in data_args.data_path:
        if data_args.dataset_type == "speech_translation_multitask":
            # For multitask, evaluate each language task separately to get individual metrics
            task_tokens = data_args.task_tokens or ["<vi_en>", "<vi_zh>", "<vi_ko>"]
            for task_token in task_tokens:
                print("\n============================================================")
                print(f"Evaluating task: {task_token} for dataset: {data_path}")
                print("============================================================")

                data_item_args_dict = deepcopy(data_args.__dict__)
                data_item_args_dict["data_path"] = data_path
                data_item_args_dict["task_tokens"] = [task_token]
                data_item_args = DiscreteDiffusionDataArguments(**data_item_args_dict)

                (_train_set, _valid_set, testset), collator = load_data(
                    data_item_args,
                    model_args,
                    tokenizer,
                    train=False,
                    valid=False,
                    test=True,
                )
                generator = DiscreteDiffusionGenerator(gen_args, tokenizer=tokenizer)

                trainer = DiscreteDiffusionTrainer(
                    model=model,
                    args=train_args,
                    generator=generator,
                    data_collator=collator,
                    compute_metrics=metric,
                )
                trainer.set_eval_compute_loss(~eval_args.no_compute_loss)

                lang_suffix = task_token.strip("<>").replace("_", "-")
                write_to_file_name = f"{data_path.replace('/', '_')}_{lang_suffix}.txt"
                write_to = (
                    f"{eval_args.prediction_write_to}/{write_to_file_name}"
                    if eval_args.prediction_write_to is not None
                    else None
                )
                trainer.begin_write_prediction(write_to)
                result = trainer.evaluate(testset)
                trainer.end_write_prediction()

                print(f"Result for {task_token}:", result)
        else:
            # Original evaluation path for single-task datasets
            data_item_args_dict = deepcopy(data_args.__dict__)
            data_item_args_dict["data_path"] = data_path
            data_item_args = DiscreteDiffusionDataArguments(**data_item_args_dict)
            (_train_set, _valid_set, testset), collator = load_data(
                data_item_args,
                model_args,
                tokenizer,
                train=False,
                valid=False,
                test=True,
            )
            generator = DiscreteDiffusionGenerator(gen_args, tokenizer=tokenizer)

            trainer = DiscreteDiffusionTrainer(
                model=model,
                args=train_args,
                generator=generator,
                data_collator=collator,
                compute_metrics=metric,
            )
            trainer.set_eval_compute_loss(~eval_args.no_compute_loss)
            write_to_file_name = data_path.replace("/", "_") + ".txt"
            write_to = (
                f"{eval_args.prediction_write_to}/{write_to_file_name}"
                if eval_args.prediction_write_to is not None
                else None
            )
            trainer.begin_write_prediction(write_to)
            result = trainer.evaluate(testset)
            trainer.end_write_prediction()

            print(result)


if __name__ == "__main__":
    main()
