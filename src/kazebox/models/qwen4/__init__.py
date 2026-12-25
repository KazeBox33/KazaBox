"""Qwen4-35B-A3B text inference. No vision, MTP or reference model imports."""

__all__ = ["Qwen4"]


def __getattr__(name):
    if name == "Qwen4":
        from .model import Qwen4

        return Qwen4
    raise AttributeError(name)
