"""Input generators and machine counters shared by the two benchmark drivers."""

import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median


def fixed_input(tokenizer, length: int) -> list[int]:
    """Synthetic code context with a fixed suffix, not a quality benchmark."""

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    suffix = encode(
        "\n# Write a Python function to run all the checks above.\ndef run_checks(x):\n"
    )
    if length <= len(suffix):
        raise ValueError(f"Use at least {len(suffix) + 1} input tokens")
    ids = []
    i = 0
    while len(ids) < length - len(suffix):
        ids.extend(encode(f"def check_{i}(x):\n    return (x + {i}) % {i + 2} != 0\n\n"))
        i += 1
    return ids[: length - len(suffix)] + suffix


def cuda_prompts(tokenizer, batch, length, mixed_code=False, *, shared_prefix=False):
    """Use exactly the same input rows in the native and PyTorch benchmark drivers."""
    if shared_prefix and mixed_code:
        raise ValueError("Use fixed inputs to measure shared prefixes")
    if not mixed_code:
        base = fixed_input(tokenizer, length)
        rows = [base.copy() for _ in range(batch)]
        for i, row in enumerate(rows):
            row[-1 if shared_prefix else 0] += i
        return rows

    # Each row is a different source file, cut to 1/8, 1/4, 1/2 or all of length.
    root = Path(__file__).resolve().parents[1] / "src" / "kazebox"
    files = [
        "scheduler.py",
        "llm_engine.py",
        "llm.py",
        "cuda/blocks.py",
        "cuda/cache.py",
        "cuda/decoder.py",
        "cuda/runtime.py",
        "cuda/weights.py",
        "cuda/csrc/grouped.cu",
        "cuda/csrc/course_cache.cu",
        "cuda/csrc/course_pointwise.cu",
        "cuda/csrc/course_w4.cu",
        "cuda/csrc/hybrid.cu",
        "cuda/csrc/index.cu",
        "cuda/csrc/mixer.cu",
        "cuda/csrc/course_attention.cu",
    ]
    if batch > len(files) or not 8 <= length <= 1024:
        raise ValueError("Mixed code needs at most 16 rows and a maximum length of 8..1024")
    rows = []
    for i, name in enumerate(files[:batch]):
        want = length >> (3 - i % 4)
        code = (root / name).read_text(encoding="utf-8")
        ids = tokenizer.encode(code, add_special_tokens=False).ids
        if len(ids) < want:
            raise ValueError(f"Not enough tokens in {name}")
        rows.append(ids[:want])
    return rows


def token_digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()[:16]


def timing(start, end, timestamps, output):
    """Median request latency, decode excluding its first token, and whole-burst goodput."""
    if output is None:
        if not timestamps or not all(timestamps):
            raise ValueError("Every chat request must return at least one token")
        tokens = sum(map(len, timestamps))
        decode = [(len(t) - 1) / (t[-1] - t[0]) for t in timestamps if len(t) > 1]
        return {
            "ttft_ms": median(t[0] - start for t in timestamps) * 1000,
            "last_ttft_ms": max(t[0] - start for t in timestamps) * 1000,
            "median_finish_ms": median(t[-1] - start for t in timestamps) * 1000,
            "decode_per_request": median(decode) if decode else None,
            "total_tps": tokens / (end - start),
        }
    if output < 2 or not timestamps or any(len(t) != output for t in timestamps):
        raise ValueError("Expected the requested number of tokens from every request")
    return {
        "ttft_ms": median(t[0] - start for t in timestamps) * 1000,
        "last_ttft_ms": max(t[0] - start for t in timestamps) * 1000,
        "decode_per_request": median((output - 1) / (t[-1] - t[0]) for t in timestamps),
        "total_tps": len(timestamps) * output / (end - start),
    }


def swap_pages():
    """System-wide page counters, not I/O attributed to this model."""
    stats = subprocess.check_output(["vm_stat"], text=True)
    return {
        field: int(value.strip().rstrip("."))
        for line in stats.splitlines()
        for field, _, value in [line.partition(":")]
        if field in ("Swapins", "Swapouts")
    }
