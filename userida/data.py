"""Target-only SFT dataset for intent-controlled next-user-turn generation."""
import json
from pathlib import Path
from typing import Any, Iterable

from .prompts import EOT_TOKEN, build_messages


import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


class IntentSFTDataset(Dataset):
    """Insert a masked mid-system directive and supervise target user + EOT."""

    def __init__(
        self,
        rows: Iterable[dict[str, Any]],
        tokenizer: Any,
        *,
        max_length: int = 4096,
        append_legend: bool = True,
        guidance_format: str = "natural",
    ) -> None:
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.append_legend = bool(append_legend)
        self.guidance_format = guidance_format
        if not self.rows:
            raise ValueError("The SFT dataset is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def _tokenize_messages(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
    ) -> list[int]:
        return list(
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
        )

    def encode(self, row: dict[str, Any]) -> dict[str, Any]:
        prefix_messages = build_messages(
            row,
            include_target=False,
            append_legend=self.append_legend,
            guidance_format=self.guidance_format,
        )
        full_messages = build_messages(
            row,
            include_target=True,
            append_legend=self.append_legend,
            guidance_format=self.guidance_format,
        )
        prefix_ids = self._tokenize_messages(prefix_messages, add_generation_prompt=True)
        full_ids = self._tokenize_messages(full_messages, add_generation_prompt=False)

        if len(prefix_ids) >= len(full_ids) or full_ids[: len(prefix_ids)] != prefix_ids:
            raise ValueError(
                f"Prompt is not a strict token prefix for sample {row.get('id')!r}; "
                "the target mask would be unsafe"
            )

        supervised_ids = full_ids[len(prefix_ids) :]
        if len(supervised_ids) > self.max_length:
            raise ValueError(
                f"Target user turn has {len(supervised_ids)} tokens, exceeding "
                f"max_length={self.max_length} for sample {row.get('id')!r}"
            )

        prefix_budget = self.max_length - len(supervised_ids)
        kept_prefix = prefix_ids[-prefix_budget:] if prefix_budget else []
        input_ids = kept_prefix + supervised_ids
        labels = [IGNORE_INDEX] * len(kept_prefix) + supervised_ids

        eot_id = self.tokenizer.convert_tokens_to_ids(EOT_TOKEN)
        if not supervised_ids or supervised_ids[-1] != eot_id:
            raise ValueError(f"Target EOT is not supervised for sample {row.get('id')!r}")

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
            "meta": {
                "id": row.get("id", ""),
                "intent": row.get("intent", ""),
                "prefix_tokens": len(prefix_ids),
                "kept_prefix_tokens": len(kept_prefix),
                "supervised_tokens": len(supervised_ids),
                "prefix_left_truncated": len(kept_prefix) < len(prefix_ids),
            },
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        encoded = self.encode(self.rows[index])
        encoded.pop("meta")
        return encoded


class CausalCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, instances: list[dict[str, Any]]) -> dict[str, Any]:
        input_ids = [torch.tensor(item["input_ids"], dtype=torch.long) for item in instances]
        labels = [torch.tensor(item["labels"], dtype=torch.long) for item in instances]
        padded_inputs = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        padded_labels = torch.nn.utils.rnn.pad_sequence(
            labels,
            batch_first=True,
            padding_value=IGNORE_INDEX,
        )
        return {
            "input_ids": padded_inputs,
            "labels": padded_labels,
            "attention_mask": padded_inputs.ne(self.pad_token_id),
        }
