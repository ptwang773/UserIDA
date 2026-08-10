#!/usr/bin/env python3
"""GRPO with Intent-Calibrated Reward (ICR)."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer

from userida.data import read_jsonl
from userida.prompts import (
    EOT_TOKEN,
    USER_GENERATION_SUFFIX,
    build_messages,
    configure_tokenizer,
)
from userida.reward import HTTPScorer, ICRReward


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    return json.loads(config_path.read_text(encoding="utf-8")), config_path.parent


def local_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def build_training_rows(config: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    data_cfg = config["data"]
    rows = read_jsonl(local_path(root, data_cfg["train_file"]))
    training_rows = []
    for row in rows:
        training_rows.append(
            {
                "prompt": build_messages(
                    row,
                    include_target=False,
                    append_legend=bool(data_cfg["append_global_legend"]),
                    guidance_format=str(data_cfg["guidance_format"]),
                ),
                "case_id": str(row["id"]),
                "target_intent": str(row["intent"]),
                "gold_user_turn": str(row["target_user_turn"]),
                "verifier_context": {
                    "profile": str(row.get("profile") or ""),
                    "history": list(row.get("history") or []),
                },
            }
        )
    return training_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()

    config, root = load_config(args.config)
    model_cfg = config["model"]
    rl_cfg = config["rl"]
    set_seed(int(config["seed"]))

    merged_path = local_path(root, model_cfg["sft_merged"])
    use_vllm = bool(rl_cfg["use_vllm"])

    tokenizer = AutoTokenizer.from_pretrained(merged_path, use_fast=True)
    eot_id = configure_tokenizer(tokenizer, padding_side="left")
    tokenizer.eos_token = EOT_TOKEN
    training_rows = build_training_rows(config, root)
    rendered = tokenizer.apply_chat_template(
        training_rows[0]["prompt"],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not str(rendered).endswith(USER_GENERATION_SUFFIX):
        raise ValueError("The RL prompt does not end with the next-user generation header")

    dtype = torch.bfloat16 if rl_cfg["bf16"] else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        merged_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_cache=False,
    )
    if rl_cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lora = rl_cfg["lora"]
    peft_config = LoraConfig(
        r=int(lora["rank"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=list(lora["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    reward_cfg = rl_cfg["reward"]
    scorer = HTTPScorer(
        str(reward_cfg["url"]),
        timeout=int(reward_cfg["timeout_seconds"]),
    )
    output_dir = local_path(root, rl_cfg["output_dir"])
    reward = ICRReward(
        scorer,
        group_size=int(rl_cfg["num_generations"]),
        margin=float(reward_cfg["margin"]),
        semantic_weight=float(reward_cfg["semantic_weight"]),
        style_weight=float(reward_cfg["style_weight"]),
        ai_weight=float(reward_cfg["ai_weight"]),
        log_path=output_dir / "reward_groups.jsonl",
    )

    dataset = Dataset.from_list(training_rows)
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward,
        args=GRPOConfig(
            output_dir=str(output_dir),
            run_name="userida_icr",
            max_steps=int(rl_cfg["max_steps"]),
            num_generations=int(rl_cfg["num_generations"]),
            max_completion_length=int(rl_cfg["max_completion_length"]),
            temperature=float(rl_cfg["temperature"]),
            top_p=float(rl_cfg["top_p"]),
            top_k=int(rl_cfg["top_k"]),
            repetition_penalty=float(rl_cfg["repetition_penalty"]),
            per_device_train_batch_size=int(rl_cfg["per_device_train_batch_size"]),
            gradient_accumulation_steps=int(rl_cfg["gradient_accumulation_steps"]),
            learning_rate=float(rl_cfg["learning_rate"]),
            beta=float(rl_cfg["beta"]),
            loss_type=str(rl_cfg["loss_type"]),
            scale_rewards="group",
            num_iterations=1,
            epsilon=float(rl_cfg["epsilon"]),
            mask_truncated_completions=False,
            bf16=bool(rl_cfg["bf16"]),
            gradient_checkpointing=bool(rl_cfg["gradient_checkpointing"]),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            save_steps=int(rl_cfg["save_steps"]),
            logging_steps=1,
            report_to=[],
            remove_unused_columns=False,
            ddp_find_unused_parameters=False,
            use_vllm=use_vllm,
            vllm_mode="server",
            vllm_server_host=str(rl_cfg["vllm_host"]),
            vllm_server_port=int(rl_cfg["vllm_port"]),
            generation_kwargs={"stop_token_ids": [eot_id]},
            seed=int(config["seed"]),
        ),
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    final_dir = output_dir / "final_adapter"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)


if __name__ == "__main__":
    main()
