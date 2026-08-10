"""Shared intent definitions and prompt construction."""
from pathlib import Path
from typing import Any

INTENT_GUIDANCE = {
    "INITIATE": (
        "The next user turn should open a new top-level goal, question, "
        "request, task, capability probe, or open discussion."
    ),
    "AMEND": (
        "The next user turn should continue, update, or advance an existing "
        "task or dialogue thread without explicitly saying the assistant was wrong."
    ),
    "REPAIR": (
        "The next user turn should explicitly indicate that the previous "
        "assistant answer, code, or plan was wrong, failed, or misunderstood."
    ),
    "SUPPLY": (
        "The next user turn should mainly provide information, evidence, "
        "values, preferences, or other material without requesting a new task."
    ),
    "GROUND_ACCEPT": (
        "The next user turn should be a short greeting, thanks, acceptance, "
        "confirmation, closing, or unconstrained continuation signal."
    ),
    "SET_REGISTER": (
        "The next user turn should set or invoke a role, persona, protocol, "
        "register, or behavior mode for the assistant."
    ),
}

INTENT_LABELS = tuple(INTENT_GUIDANCE)

CHAT_TEMPLATE_PATH = Path(__file__).with_name("chat_template.jinja")
CHAT_TEMPLATE = CHAT_TEMPLATE_PATH.read_text(encoding="utf-8").rstrip("\n")

EOT_TOKEN = "<|eot_id|>"
USER_GENERATION_SUFFIX = "<|start_header_id|>user<|end_header_id|>\n\n"

SYSTEM_APPENDIX = (
    "The next user turn may be controlled by a user-intent signal. "
    "This signal is simulation metadata and must not be copied into the user message."
)


def normalize_intent(label: Any) -> str:
    normalized = str(label or "").strip().upper()
    if normalized not in INTENT_GUIDANCE:
        raise ValueError(f"Unsupported intent label: {label!r}")
    return normalized


def render_intent(label: str, guidance_format: str = "natural") -> str:
    label = normalize_intent(label)
    if guidance_format not in {"label_only", "natural"}:
        raise ValueError("guidance_format must be 'label_only' or 'natural'")
    lines = [
        "### User Intent Control for the NEXT user turn",
        f"Intent: {label}",
    ]
    if guidance_format == "natural":
        lines.append(f"Guidance: {INTENT_GUIDANCE[label]}")
    lines.append("Do not copy this control text into the user message.")
    return "\n".join(lines)


def render_intent_legend() -> str:
    lines = [SYSTEM_APPENDIX, "", "Intent labels:"]
    lines.extend(f"- {label}: {INTENT_GUIDANCE[label]}" for label in INTENT_LABELS)
    return "\n".join(lines)


def build_messages(
    row: dict[str, Any],
    *,
    include_target: bool,
    append_legend: bool = True,
    guidance_format: str = "natural",
) -> list[dict[str, str]]:
    """Build the exact prompt used by SFT, RL, and controlled inference."""

    intent = normalize_intent(row.get("intent"))
    profile = str(row.get("profile") or "No explicit user profile is available.").strip()
    system = (
        "You are simulating the next user turn in a conversation with an AI assistant. "
        "Write only the user turn, without role labels or commentary.\n\n"
        f"User profile:\n{profile}"
    )
    if append_legend:
        system = f"{system}\n\n{render_intent_legend()}"

    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    for message in row.get("history") or []:
        if not isinstance(message, dict):
            raise ValueError(f"History entries must be objects: {message!r}")
        role = str(message.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            raise ValueError(f"History role must be user or assistant: {role!r}")
        messages.append({"role": role, "content": str(message.get("content") or "")})

    messages.append({"role": "system", "content": render_intent(intent, guidance_format)})
    if include_target:
        target = str(row.get("target_user_turn") or "")
        if not target.strip():
            raise ValueError(f"Empty target_user_turn for sample {row.get('id')!r}")
        messages.append({"role": "user", "content": target})
    return messages


def configure_tokenizer(tokenizer: Any, *, padding_side: str = "right") -> int:
    """Install the local template; no tokenizer resizing or new tokens are used."""

    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.padding_side = padding_side
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    eot_id = tokenizer.convert_tokens_to_ids(EOT_TOKEN)
    if eot_id is None or eot_id < 0:
        raise ValueError(f"Tokenizer does not contain {EOT_TOKEN}")
    if tokenizer.convert_ids_to_tokens(eot_id) != EOT_TOKEN:
        raise ValueError(f"Tokenizer resolved an invalid EOT id: {eot_id}")

    rendered = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "preflight"},
            {"role": "assistant", "content": "ready"},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not str(rendered).endswith(USER_GENERATION_SUFFIX):
        raise ValueError("The configured template does not end with a user generation header")
    return int(eot_id)
