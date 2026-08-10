"""Intent-Calibrated Reward (ICR) and a small scorer-client contract."""

import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol


def quality_score(
    semantic: float,
    style: float,
    ai_probability: float,
    *,
    semantic_weight: float = 0.50,
    style_weight: float = 0.02,
    ai_weight: float = 0.05,
) -> float:
    return (
        semantic_weight * float(semantic)
        + style_weight * float(style)
        - ai_weight * float(ai_probability)
    )


def calibrate_group_rewards(
    qualities: list[float],
    compliant: list[bool],
    *,
    margin: float,
) -> tuple[list[float], float, str]:
    """Apply the ICR ordering correction to one same-prompt rollout group."""

    if len(qualities) != len(compliant) or not qualities:
        raise ValueError("qualities and compliant must be non-empty and equally sized")
    correct = [q for q, is_correct in zip(qualities, compliant) if is_correct]
    wrong = [q for q, is_correct in zip(qualities, compliant) if not is_correct]
    if not wrong:
        return list(qualities), 0.0, "all_compliant"
    if not correct:
        return list(qualities), 0.0, "all_violating"

    delta = max(0.0, max(wrong) - min(correct) + float(margin))
    calibrated = [
        q if is_correct else q - delta
        for q, is_correct in zip(qualities, compliant)
    ]
    if max(r for r, ok in zip(calibrated, compliant) if not ok) + margin > min(
        r for r, ok in zip(calibrated, compliant) if ok
    ) + 1e-8:
        raise AssertionError("ICR ordering guarantee failed")
    return calibrated, delta, "mixed"


class Scorer(Protocol):
    def score(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ...


class HTTPScorer:
    """Client for a frozen quality-and-intent scorer.

    POST payload: {"items": [{id, context, candidate, reference}, ...]}
    Response: {"items": [{id, semantic, style, ai_probability, predicted_intent}, ...]}
    """

    def __init__(self, url: str, timeout: int = 240) -> None:
        self.url = url
        self.timeout = int(timeout)

    def score(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        body = json.dumps({"items": items}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        rows = payload.get("items")
        if not isinstance(rows, list) or len(rows) != len(items):
            raise ValueError("Scorer response must contain one ordered item per request item")
        return rows


def _completion_text(completion: Any) -> str:
    if isinstance(completion, list):
        return "".join(
            str(item.get("content") or "") if isinstance(item, dict) else str(item)
            for item in completion
        )
    return str(completion or "")


def _expand(value: Any, total: int, group_size: int) -> list[Any]:
    if isinstance(value, (list, tuple)):
        value = list(value)
        if len(value) == total:
            return value
        if len(value) * group_size == total:
            return [item for item in value for _ in range(group_size)]
    return [value for _ in range(total)]


class ICRReward:
    """TRL-compatible reward callable with verified K-candidate grouping."""

    def __init__(
        self,
        scorer: Scorer,
        *,
        group_size: int,
        margin: float,
        semantic_weight: float,
        style_weight: float,
        ai_weight: float,
        log_path: str | Path | None = None,
    ) -> None:
        self.scorer = scorer
        self.group_size = int(group_size)
        self.margin = float(margin)
        self.weights = (float(semantic_weight), float(style_weight), float(ai_weight))
        self.log_path = Path(log_path) if log_path else None
        self.__name__ = "intent_calibrated_reward"
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        texts = [_completion_text(item) for item in completions]
        total = len(texts)
        if total == 0 or total % self.group_size:
            raise ValueError(f"Completion count {total} is not divisible by K={self.group_size}")

        case_ids = [str(item or "") for item in _expand(kwargs.get("case_id"), total, self.group_size)]
        intents = [str(item or "") for item in _expand(kwargs.get("target_intent"), total, self.group_size)]
        references = [str(item or "") for item in _expand(kwargs.get("gold_user_turn"), total, self.group_size)]
        contexts = _expand(kwargs.get("verifier_context"), total, self.group_size)
        if not all(case_ids) or not all(intents):
            raise ValueError("case_id and target_intent are required for verified rollout grouping")

        items = [
            {
                "id": index,
                "context": contexts[index],
                "candidate": texts[index],
                "reference": references[index],
            }
            for index in range(total)
        ]
        scored = self.scorer.score(items)
        qualities = [
            quality_score(
                row.get("semantic"),
                row.get("style"),
                row.get("ai_probability"),
                semantic_weight=self.weights[0],
                style_weight=self.weights[1],
                ai_weight=self.weights[2],
            )
            for row in scored
        ]
        predicted = [str(row.get("predicted_intent") or "").upper() for row in scored]

        chunks = [
            list(range(start, start + self.group_size))
            for start in range(0, total, self.group_size)
        ]
        if all(
            case_ids[chunk[0]]
            and len({(case_ids[index], intents[index]) for index in chunk}) == 1
            for chunk in chunks
        ):
            groups = chunks
        else:
            keyed: dict[tuple[str, str], list[int]] = defaultdict(list)
            key_order: list[tuple[str, str]] = []
            for index, key in enumerate(zip(case_ids, intents)):
                if key not in keyed:
                    key_order.append(key)
                keyed[key].append(index)
            if any(len(keyed[key]) != self.group_size for key in key_order):
                sizes = {key: len(keyed[key]) for key in key_order}
                raise ValueError(f"Could not reconstruct same-prompt K groups: {sizes}")
            groups = [keyed[key] for key in key_order]

        rewards = [0.0] * total
        logs: list[dict[str, Any]] = []
        for indices in groups:
            key = (case_ids[indices[0]], intents[indices[0]])
            group_q = [qualities[index] for index in indices]
            compliance = [predicted[index] == key[1] for index in indices]
            calibrated, delta, group_type = calibrate_group_rewards(
                group_q,
                compliance,
                margin=self.margin,
            )
            for local_index, global_index in enumerate(indices):
                rewards[global_index] = calibrated[local_index]
            logs.append(
                {
                    "case_id": key[0],
                    "target_intent": key[1],
                    "group_type": group_type,
                    "quality": group_q,
                    "predicted_intent": [predicted[index] for index in indices],
                    "delta": delta,
                    "reward": calibrated,
                }
            )

        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as handle:
                for row in logs:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return rewards
