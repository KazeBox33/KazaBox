"""The text-only subset shared by completions and chat completions."""

from dataclasses import dataclass
from time import time
from uuid import uuid4

from kazebox.llm_engine import SamplingParams
from kazebox.prompts import chat_prompt


@dataclass(frozen=True)
class Completion:
    name: str
    model: str
    created: int
    chat: bool
    prompt: list[int]
    params: SamplingParams
    stream: bool
    include_usage: bool

    @classmethod
    def parse(cls, data, tokenizer, model, chat):
        field = "messages" if chat else "prompt"
        supported = {
            "model",
            field,
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "n",
            "stream",
            "stream_options",
            "ignore_eos",
        }
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        if unknown := data.keys() - supported:
            raise ValueError(f"Unsupported fields: {', '.join(sorted(unknown))}")
        if data.get("model") != model:
            raise ValueError(f"Expected model {model}")
        if data.get("n", 1) != 1 or type(data.get("n", 1)) is not int:
            raise ValueError("Only n=1 is supported")
        stream = data.get("stream", False)
        options = data.get("stream_options", {})
        if type(stream) is not bool or not isinstance(options, dict) or (options and not stream):
            raise ValueError("stream must be boolean; stream_options require streaming")
        include = options.get("include_usage", False)
        if options.keys() - {"include_usage"} or type(include) is not bool:
            raise ValueError("Only a boolean stream_options.include_usage is supported")
        if "max_tokens" in data and "max_completion_tokens" in data:
            raise ValueError("Use only one output token limit")
        params = SamplingParams(
            max_tokens=data.get("max_completion_tokens", data.get("max_tokens", 128)),
            temperature=data.get("temperature", 0.0),
            ignore_eos=data.get("ignore_eos", False),
        )
        raw = chat_prompt(data.get(field), model_id=model) if chat else data.get(field)
        if isinstance(raw, str):
            raw = tokenizer.encode(raw, add_special_tokens=False).ids
        if not isinstance(raw, list) or not raw or any(type(t) is not int for t in raw):
            raise ValueError("Expected non-empty prompt text or token IDs")
        prefix = "chatcmpl" if chat else "cmpl"
        return cls(
            f"{prefix}-{uuid4().hex}", model, int(time()), chat, raw, params, stream, include
        )

    def response(self, text="", *, finish=None, count=None, role=False):
        kind = "text_completion"
        choice = {"index": 0, "finish_reason": finish}
        if self.chat:
            if self.stream:
                kind = "chat.completion.chunk"
                delta = {"role": "assistant"} if role else {}
                if text:
                    delta["content"] = text
                choice["delta"] = delta
            else:
                kind = "chat.completion"
                choice["message"] = {"role": "assistant", "content": text}
        else:
            choice.update(text=text, logprobs=None)
        result = dict(
            id=self.name, object=kind, created=self.created, model=self.model, choices=[choice]
        )
        if self.stream and self.include_usage:
            result["usage"] = None
        if count is not None:
            if self.stream:
                result["choices"] = []
            result["usage"] = dict(
                prompt_tokens=len(self.prompt),
                completion_tokens=count,
                total_tokens=len(self.prompt) + count,
            )
        return result
