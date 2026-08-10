#!/usr/bin/env python3
"""Intent-supervised fine-tuning with target-only loss."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from userida.data import CausalCollator, IGNORE_INDEX, IntentSFTDataset, read_jsonl
from userida.prompts import configure_tokenizer


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    return json.loads(config_path.read_text(encoding="utf-8")), config_path.parent


def local_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def merge_adapter(config: dict[str, Any], root: Path) -> None:
    model_cfg = config["model"]
    sft_cfg = config["sft"]
    adapter_path = local_path(root, sft_cfg["output_dir"])
    merged_path = local_path(root, model_cfg["sft_merged"])

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["base_model"], use_fast=True)
    configure_tokenizer(tokenizer)
    base = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model"],
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    merged = PeftModel.from_pretrained(base, str(adapter_path)).merge_and_unload()
    merged.save_pretrained(merged_path, safe_serialization=True)
    tokenizer.save_pretrained(merged_path)
    print(json.dumps({"merged_model": str(merged_path)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--merge-only", action="store_true", help="Merge the saved SFT adapter into the base model.")
    args = parser.parse_args()

    config, root = load_config(args.config)
    if args.merge_only:
        merge_adapter(config, root)
        return

    model_cfg = config["model"]
    data_cfg = config["data"]
    sft_cfg = config["sft"]
    set_seed(int(config["seed"]))

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["base_model"],
        use_fast=True,
        model_max_length=int(data_cfg["max_length"]),
    )
    eot_id = configure_tokenizer(tokenizer, padding_side="right")
    rows = read_jsonl(local_path(root, data_cfg["train_file"]))
    dataset = IntentSFTDataset(
        rows,
        tokenizer,
        max_length=int(data_cfg["max_length"]),
        append_legend=bool(data_cfg["append_global_legend"]),
        guidance_format=str(data_cfg["guidance_format"]),
    )

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16 if sft_cfg["bf16"] else torch.float32,
        "low_cpu_mem_usage": True,
        "use_cache": False,
    }
    attention = model_cfg.get("attention_implementation")
    if attention:
        model_kwargs["attn_implementation"] = attention
    model = AutoModelForCausalLM.from_pretrained(model_cfg["base_model"], **model_kwargs)
    if sft_cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lora = sft_cfg["lora"]
    peft_config = LoraConfig(
        r=int(lora["rank"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=list(lora["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)

    output_dir = local_path(root, sft_cfg["output_dir"])
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(sft_cfg["epochs"]),
        per_device_train_batch_size=int(sft_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(sft_cfg["gradient_accumulation_steps"]),
        learning_rate=float(sft_cfg["learning_rate"]),
        weight_decay=float(sft_cfg["weight_decay"]),
        warmup_ratio=float(sft_cfg["warmup_ratio"]),
        lr_scheduler_type=str(sft_cfg["lr_scheduler"]),
        bf16=bool(sft_cfg["bf16"]),
        gradient_checkpointing=bool(sft_cfg["gradient_checkpointing"]),
        logging_steps=int(sft_cfg["logging_steps"]),
        save_strategy="epoch",
        save_total_limit=int(sft_cfg["save_total_limit"]),
        report_to=[],
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        seed=int(config["seed"]),
    )

    class EOTTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            weight = float(sft_cfg["eot_loss_weight"])
            if weight == 1.0:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            labels = inputs["labels"]
            model_inputs = dict(inputs)
            model_inputs.pop("labels")
            outputs = model(**model_inputs)
            logits = outputs.logits[..., :-1, :].contiguous()
            shifted = labels[..., 1:].contiguous()
            losses = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                shifted.view(-1),
                ignore_index=IGNORE_INDEX,
                reduction="none",
            )
            flat_labels = shifted.view(-1)
            valid = flat_labels.ne(IGNORE_INDEX)
            weights = valid.float()
            weights = weights + flat_labels.eq(eot_id).float() * (weight - 1.0)
            loss = (losses * weights).sum() / weights.sum().clamp_min(1.0)
            return (loss, outputs) if return_outputs else loss

    trainer = EOTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=CausalCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
