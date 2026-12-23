"""Resolve the fixed P1 model locally. Importing the runtime never downloads weights."""

import hashlib
import os
from pathlib import Path

from tokenizers import Tokenizer

REPO = "Qwen/Qwen3-4B-MLX-4bit"
REVISION = "52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495"
SHA256 = {
    "config.json": "76eae114d67a444c7296be7a6bc0409ecc15c340e113f1bac7572cb7d0928b6f",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "model.safetensors": "e56a94b846a2dce7d1cc154ce58b9cfc4b8d99e8ffb74bfe256a265f4cbc7fb9",
}


def resolve(path: str | Path | None = None) -> Path:
    if path is None:
        path = os.environ.get("KAZEBOX_MODEL")
    if path is None:
        root = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache"))
        home = Path(os.environ.get("HF_HOME", root / "huggingface"))
        hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
        path = hub / ("models--" + REPO.replace("/", "--")) / "snapshots" / REVISION
    directory = Path(path).expanduser().resolve()
    missing = [name for name in SHA256 if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {directory}. "
            f"Set KAZEBOX_MODEL or run: hf download {REPO} --revision {REVISION}"
        )
    return directory


def verify(directory: Path) -> None:
    """Full check for experiments; kept out of timed model loading and token generation."""
    for name, expected in SHA256.items():
        with (directory / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{name} does not match {REPO}@{REVISION}: {actual}")
    # The reference loader reads every model shard in the directory.
    if sorted(p.name for p in directory.glob("model*.safetensors")) != ["model.safetensors"]:
        raise ValueError("Unexpected model shards in the reference snapshot")


def tokenizer(directory: Path) -> Tokenizer:
    return Tokenizer.from_file(str(directory / "tokenizer.json"))
