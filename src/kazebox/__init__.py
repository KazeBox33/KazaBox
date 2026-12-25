"""KazeBox: local inference for consumer hardware."""

__all__ = ["LLM", "LLMEngine", "SamplingParams"]


def __getattr__(name):
    # Keep snapshots and the MLX control independent of the Metal extensions.
    if name == "LLM":
        from .llm import LLM

        return LLM
    if name in ("LLMEngine", "SamplingParams"):
        from .llm_engine import LLMEngine, SamplingParams

        return {"LLMEngine": LLMEngine, "SamplingParams": SamplingParams}[name]
    raise AttributeError(name)
