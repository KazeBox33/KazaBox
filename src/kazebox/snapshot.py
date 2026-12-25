"""Resolve pinned checkpoints locally. Importing the runtime never downloads weights."""

import fcntl
import hashlib
import json
import os
from contextlib import suppress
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


QWEN4 = "Qwen4-35B-A3B"
Q4_REPO = "VisualInference/Qwen4-35B-A3B-MLX-2bit-24GB"
Q4_REVISION = "d546f85af8d5aa478636989320d251868f34abf8"
Q4_SHA256 = {
    "config.json": "519f91d1cca24e13c4c30f1a8eb16147e771ef9893161691e3a0339d96b97e8b",
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "tokenizer_config.json": "d096ca379ccaecfdaa4461bf05a7257fc287288647ad699cb63226d2fcc10bd8",
    "chat_template.jinja": "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    "model.safetensors.index.json": "86114b68b8c4522c061f96e5c15c0ea9647972c6f01c1c3eea41a23d49f56923",
    "ple-store.json": "1e555035eeaea368ab41d6e56d63ea10ea6af392d380fca9d466b75f9e085127",
    "ple-q3.rows": "ebaec0c8948a414792a75796805a386555b1abf201e77eeb6bf444064140a9cd",
    "model-00001-of-00004.safetensors": "f7ee1450f7ab500ad28e2ba45f236bd1f364349deac7bae7beb90f944b210b3f",
    "model-00002-of-00004.safetensors": "6b7ca77cdf2231a44f6d59d0dc4b811be7e280555278b14dc71016e601514c2f",
    "model-00003-of-00004.safetensors": "572c93939ca07b3943eddeca9b9000fab07f0741b575c194a3eab283de3ffe77",
    "model-00004-of-00004.safetensors": "6ff97bb0fbe0f8765fb069e367bc4e2c984e512f7d90d8cb98b7e34b569730e6",
}


QWEN4_W4 = "Qwen4-35B-A3B-4bit"
W4_REPO = "mlx-community/Qwen4-35B-A3B-4bit"
W4_REVISION = "8f55c0174eea7d6ee46ccaefdc1b59b219800209"
W4_SHA256 = {
    "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    "config.json": "437067504388d4462cf21df0ca2f9efea7109512146956791e0e3feeab4f50db",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    "model-00001-of-00007.safetensors": "5e92b2bce2d6d16b1109e88368a5a9719742e28a30ff00ebe3d8fa8715ffaa46",
    "model-00002-of-00007.safetensors": "6394247eb54b945dd0d29cd29fc77a26573575d419c73c8b8075d63b89e89cbd",
    "model-00003-of-00007.safetensors": "677267e5808516df50aacf7ea9b388156901aac6b70c77a781708c6fe4c421bd",
    "model-00004-of-00007.safetensors": "cab1e494c925968c31be7502034576f4046c26e71fc23ee6f59a40063317c229",
    "model-00005-of-00007.safetensors": "cce33105d02b5ce64e8d4d45ddda0e90c760be25c1c683255510d903691ba8c2",
    "model-00006-of-00007.safetensors": "27fecdee1a97dc43e943c2541e0989b3e23c1c977df691f3a7332986e0ce62bc",
    "model-00007-of-00007.safetensors": "dc74cdf43a2e5f072801154001fe05b290117a73d8d6def012bfe8b3ade488a3",
    "model.safetensors.index.json": "4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d",
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "tokenizer_config.json": "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
}


def is_qwen4(directory: Path) -> bool:
    config = directory / "config.json"
    if not config.is_file() or not config.stat().st_size:
        return False
    return json.loads(config.read_text()).get("model_type") == "qwen4_moe"


def is_w4(directory: Path) -> bool:
    if not is_qwen4(directory):
        return False
    config = json.loads((directory / "config.json").read_text())
    return config.get("quantization") == {"group_size": 64, "bits": 4, "mode": "affine"}


def checkpoint(directory: Path):
    if is_w4(directory):
        return W4_REPO, W4_REVISION, W4_SHA256
    if is_qwen4(directory):
        return Q4_REPO, Q4_REVISION, Q4_SHA256
    return REPO, REVISION, SHA256


def resolve(path: str | Path | None = None) -> Path:
    w4 = str(path) in (QWEN4_W4, W4_REPO)
    is_four = w4 or str(path) in (QWEN4, Q4_REPO)
    if is_four:
        path = os.environ.get("KAZEBOX_QWEN4_W4_MODEL" if w4 else "KAZEBOX_QWEN4_MODEL")
        local = Path("weights") / (QWEN4_W4 if w4 else QWEN4)
        if not path and local.is_dir():
            path = local
    elif str(path) in ("Qwen3-4B", REPO):
        path = None
    if path is None and not is_four:
        path = os.environ.get("KAZEBOX_MODEL")
    repo, revision = (Q4_REPO, Q4_REVISION) if is_four else (REPO, REVISION)
    if w4:
        repo, revision = W4_REPO, W4_REVISION
    if path is None:
        root = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache"))
        home = Path(os.environ.get("HF_HOME", root / "huggingface"))
        hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
        path = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    directory = Path(path).expanduser().resolve()
    if w4 or is_w4(directory):
        repo, revision = W4_REPO, W4_REVISION
        hashes, env = W4_SHA256, "KAZEBOX_QWEN4_W4_MODEL"
    elif is_four or is_qwen4(directory):
        repo, revision = Q4_REPO, Q4_REVISION
        hashes, env = Q4_SHA256, "KAZEBOX_QWEN4_MODEL"
    else:
        hashes, env = SHA256, "KAZEBOX_MODEL"
    missing = [name for name in hashes if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {directory}. "
            f"Set {env} or run: hf download {repo} --revision {revision}"
        )
    if is_four and not is_qwen4(directory):
        raise ValueError(f"Expected a Qwen4 checkpoint in {directory}")
    if is_four and w4 != is_w4(directory):
        raise ValueError("Qwen4 alias does not match the model quantization")
    return directory


def verify(directory: Path) -> None:
    """Full check for experiments; kept out of timed model loading and token generation."""
    repo, revision, hashes = checkpoint(directory)
    for name, expected in hashes.items():
        with (directory / name).open("rb", buffering=0) as f:
            # A verification pass over 32 GB should not warm the benchmark
            # or crowd out the expert budget. This hint is per descriptor.
            if hasattr(fcntl, "F_NOCACHE") and name.endswith((".safetensors", ".rows")):
                with suppress(OSError):
                    fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{name} does not match {repo}@{revision}: {actual}")
    # The reference loader reads every model shard in the directory.
    if {p.name for p in directory.glob("model*.safetensors")} != {
        name for name in hashes if name.endswith(".safetensors")
    }:
        raise ValueError("Unexpected model shards in the reference snapshot")


def tokenizer(directory: Path) -> Tokenizer:
    return Tokenizer.from_file(str(directory / "tokenizer.json"))
