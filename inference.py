#!/usr/bin/env python3
"""Generate directive-conditioned next-user turns."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from userida.data import read_jsonl
from userida.prompts import (
    EOT_TOKEN,
    USER_GENERATION_SUFFIX,
    build_messages,
    configure_tokenizer,
)


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    return json.loads(config_path.read_text(encoding="utf-8")), config_path.parent


def local_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def clean_generation(text: str) -> str:
    text = text.split(EOT_TOKEN, 1)[0]
    text = text.split("<|end_of_text|>", 1)[0]
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--sft-only", action="store_true", help="Ignore the RL adapter.")
    args = parser.parse_args()

    config, root = load_config(args.config)
    model_cfg = config["model"]
    data_cfg = config["data"]
    infer_cfg = config["inference"]
    set_seed(int(config["seed"]))

    merged_path = local_path(root, model_cfg["sft_merged"])
    model = AutoModelForCausalLM.from_pretrained(
        merged_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    rl_adapter = local_path(root, config["rl"]["output_dir"]) / "final_adapter"
    if not args.sft_only:
        model = PeftModel.from_pretrained(model, rl_adapter)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(merged_path, use_fast=True)
    eot_id = configure_tokenizer(tokenizer, padding_side="left")
    tokenizer.eos_token = EOT_TOKEN
    rows = read_jsonl(local_path(root, data_cfg["train_file"]))
    if args.limit > 0:
        rows = rows[: args.limit]

    output_path = local_path(root, infer_cfg["output_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            messages = build_messages(
                row,
                include_target=False,
                append_legend=bool(data_cfg["append_global_legend"]),
                guidance_format=str(data_cfg["guidance_format"]),
            )
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if not str(prompt).endswith(USER_GENERATION_SUFFIX):
                raise ValueError(f"Prompt for {row['id']} does not end with a user header")
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            device = next(model.parameters()).device
            encoded = {key: value.to(device) for key, value in encoded.items()}
            generation_kwargs: dict[str, Any] = {
                "do_sample": bool(infer_cfg["do_sample"]),
                "max_new_tokens": int(infer_cfg["max_new_tokens"]),
                "repetition_penalty": float(infer_cfg["repetition_penalty"]),
                "eos_token_id": eot_id,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if infer_cfg["do_sample"]:
                generation_kwargs.update(
                    temperature=float(infer_cfg["temperature"]),
                    top_p=float(infer_cfg["top_p"]),
                )
            with torch.inference_mode():
                generated = model.generate(**encoded, **generation_kwargs)
            new_tokens = generated[0, encoded["input_ids"].shape[1] :]
            prediction = clean_generation(tokenizer.decode(new_tokens, skip_special_tokens=False))
            handle.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "intent": row["intent"],
                        "prediction": prediction,
                        "gold_user_turn": row["target_user_turn"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(json.dumps({"output": str(output_path), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
