"""Text-only chat templates with thinking disabled."""

from kazebox.snapshot import QWEN4


def chat_prompt(messages, *, model_id="Qwen3-4B"):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    parts = []
    if model_id == QWEN4:
        parts.append("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError("Each message must have a role and text content")
        role, content = message["role"], message["content"]
        if role not in ("user", "assistant") and not (role == "system" and i == 0):
            raise ValueError("Supported roles: system (first), user, assistant")
        if not isinstance(content, str):
            raise ValueError("Only text messages are supported")
        if role == "assistant" and model_id == QWEN4:
            content = "<think></think>" + content.strip()
        elif role == "assistant" and "</think>" in content:
            content = content.rsplit("</think>", 1)[-1].lstrip("\n")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if messages[-1]["role"] != "user" or not messages[-1]["content"].strip():
        raise ValueError("End the conversation with a non-empty user message")
    suffix = "<think></think>" if model_id == QWEN4 else "<think>\n\n</think>\n\n"
    return "".join(parts) + "<|im_start|>assistant\n" + suffix
