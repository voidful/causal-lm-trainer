"""Train a causal LM adapter on JSONL prompt/answer pairs."""

import argparse
from array import array
import json
import math
import os
from pathlib import Path

from module.data_processing import (
    EncodedPairs, PaddedDataCollator, check_overlap, load_squad, read_jsonl,
)


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-file", type=Path, help="UTF-8 JSONL, one prompt and answer per line")
    source.add_argument("--squad", action="store_true", help="download the SQuAD train and validation splits")
    parser.add_argument("--validation-file", type=Path, help="optional disjoint JSONL validation set")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-data", action="store_true", help="check rows and split overlap, then exit")
    action.add_argument("--preview", action="store_true", help="check tokenization without loading model weights")
    parser.add_argument("--model", help="local causal model directory or Hugging Face model name")
    parser.add_argument("--tokenizer", help="tokenizer path or name, defaults to --model")
    parser.add_argument("--local-files-only", action="store_true", help="use only local model and tokenizer files")
    parser.add_argument("--output-dir", type=Path, default=Path("training_output"))
    parser.add_argument("--max-length", type=positive_int, default=512, help="prompt + answer + EOS")
    parser.add_argument("--truncate-prompt", action="store_true", help="allow dropping the start of long prompts")
    parser.add_argument("--batch-size", type=positive_int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=positive_int, default=1)
    parser.add_argument("--epochs", type=positive_int, default=1)
    parser.add_argument("--max-steps", type=positive_int, help="override epochs with an optimizer step count")
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true", help="force CPU training")
    device.add_argument("--int4", action="store_true", help="use QLoRA (requires CUDA and bitsandbytes)")
    return parser


def get_data_collator(tokenizer):
    return PaddedDataCollator(tokenizer.pad_token_id)


def load_tokenizer(args):
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(args.model, local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model,
                                               local_files_only=args.local_files_only)
    if tokenizer.eos_token_id is None:
        eos = getattr(config, "eos_token_id", None)
        if isinstance(eos, list) and eos:
            eos = eos[0]
        if not isinstance(eos, int) or not 0 <= eos < len(tokenizer):
            raise ValueError("the tokenizer or model must define a valid EOS token")
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(eos)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    limit = getattr(config, "max_position_embeddings", None)
    if limit and args.max_length > limit:
        raise ValueError(f"--max-length exceeds the model context of {limit} tokens")
    return tokenizer


def prepare(rows, tokenizer, args, split, train_prompts=None):
    dataset = EncodedPairs(rows, tokenizer, args.max_length, args.truncate_prompt)
    summary = {"rows": len(rows), "max_tokens": 0, "masked_prompt_tokens": 0,
               "answer_tokens_including_eos": 0}
    for i in range(len(dataset)):
        try:
            row = dataset[i]
        except ValueError as exc:
            raise ValueError(f"{split} {exc}") from exc
        length = len(row["labels"])
        ignored = row["labels"].count(-100)
        if train_prompts is not None:
            key = array("I", row["input_ids"][:ignored]).tobytes()
            if split == "train":
                train_prompts.add(key)
            elif key in train_prompts:
                raise ValueError(f"validation row {i + 1}: prompt overlap after tokenization or truncation")
        summary["max_tokens"] = max(summary["max_tokens"], length)
        summary["masked_prompt_tokens"] += ignored
        summary["answer_tokens_including_eos"] += length - ignored
    return dataset, summary


def load_model(args):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {"local_files_only": args.local_files_only}
    if args.int4:
        if not torch.cuda.is_available():
            raise ValueError("--int4 requires CUDA and bitsandbytes. Omit --int4 for ordinary LoRA.")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        kwargs["device_map"] = {"": int(os.environ.get("LOCAL_RANK", "0"))}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.int4:
        model = prepare_model_for_kbit_training(model)
    config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                        target_modules="all-linear", task_type="CAUSAL_LM")
    return get_peft_model(model, config)


def train(args, train_data, valid_data, tokenizer):
    from transformers import Trainer, TrainingArguments, set_seed

    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        raise ValueError("--output-dir must be new or empty to avoid overwriting a previous run")
    set_seed(42)
    model = load_model(args)
    model.config.pad_token_id = tokenizer.pad_token_id
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        raise ValueError("tokenizer is larger than the model vocabulary. Check --tokenizer.")
    training_args = TrainingArguments(
        output_dir=str(args.output_dir), num_train_epochs=args.epochs,
        max_steps=args.max_steps or -1, learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, weight_decay=0.01,
        save_strategy="epoch", save_total_limit=2, logging_steps=1,
        report_to="none", prediction_loss_only=True, use_cpu=args.cpu,
        optim="paged_adamw_8bit" if args.int4 else "adamw_torch",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_data,
                      eval_dataset=valid_data, processing_class=tokenizer,
                      data_collator=get_data_collator(tokenizer))
    result = trainer.train()
    trainer.save_model()
    trainer.save_metrics("train", result.metrics)
    if valid_data is not None:
        metrics = trainer.evaluate()
        loss = metrics["eval_loss"]
        if math.isfinite(loss) and loss < 709:
            metrics["perplexity"] = math.exp(loss)
        trainer.save_metrics("eval", metrics)
        print(json.dumps(metrics))


def run(args):
    if args.squad and args.validation_file:
        raise ValueError("--squad already provides a validation split")
    if args.squad and args.local_files_only:
        raise ValueError("--local-files-only requires --train-file instead of --squad")
    if not args.check_data and not args.model:
        raise ValueError("provide --model or use --check-data for a dependency-free JSONL check")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive and finite")
    if args.squad:
        rows, valid = load_squad()
    else:
        rows = read_jsonl(args.train_file)
        valid = read_jsonl(args.validation_file) if args.validation_file else []
    check_overlap(rows, valid)
    if args.check_data:
        print(json.dumps({"train_rows": len(rows), "validation_rows": len(valid)}))
        return
    tokenizer = load_tokenizer(args)
    train_prompts = set() if valid else None
    train_data, train_summary = prepare(rows, tokenizer, args, "train", train_prompts)
    valid_data, valid_summary = prepare(valid, tokenizer, args, "validation", train_prompts)
    del train_prompts
    if args.preview:
        print(json.dumps({"train": train_summary, "validation": valid_summary,
                          "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id}))
        return
    train(args, train_data, valid_data if valid else None, tokenizer)


if __name__ == "__main__":
    parser = options()
    try:
        run(parser.parse_args())
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))
