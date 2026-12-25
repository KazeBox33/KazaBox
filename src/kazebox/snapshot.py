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


QWEN4_BF16 = "Qwen4-35B-A3B-BF16"
BF16_REPO = "Qwen/Qwen4-35B-A3B"
BF16_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BF16_SHA256 = {
    "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    "model-00001-of-00033.safetensors": "8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980",
    "model-00002-of-00033.safetensors": "d2a8ff40a2b7c3b35748dea244a2ccd6e39a8cb7a9fffa27d5bf7e1afd40fefb",
    "model-00003-of-00033.safetensors": "cfd22a6460b68b546f030d45ec2b3aadb8533ec7bf892ec7465f5fb17eaebe71",
    "model-00004-of-00033.safetensors": "04315039a4bf4e8db8015ea58252997982064e70ff1c05de0f8b012d99e3b1be",
    "model-00005-of-00033.safetensors": "41d12065433d708ff932f6afab0023fdf7a11cb739ed48cafd683614f583a044",
    "model-00006-of-00033.safetensors": "d1ed925b6c04a25805199b398ddc6b36c13a65fe533a1d5760b98c3e6918fdce",
    "model-00007-of-00033.safetensors": "0bd48269eebf069e28e7ae44f1b63313e10a69c2bcfa1319d2240d3a2d892751",
    "model-00008-of-00033.safetensors": "c1db7c60efe11de5d13915f2fb76cbaff5377fc10ec1888aaf800c36cb893779",
    "model-00009-of-00033.safetensors": "e46d2f21ee3bacce976e531a09bc08b37609e9ed4c4929cf9b973592b9efe640",
    "model-00010-of-00033.safetensors": "5351b09ce9de1f430a3c50b90a1b6b6c17eef3b3299d8468ffc378b0908a5017",
    "model-00011-of-00033.safetensors": "fffcdb3f48d07ba205a2c268e33de09fdbe8e6f84134a84f61c2f24bba984e81",
    "model-00012-of-00033.safetensors": "40d540e2978e05d088f83514012da5d0af293fc93bfb6805922915eddc41bbfd",
    "model-00013-of-00033.safetensors": "9f0e53b093e383e5094d78776288912ddd6f22cb455ae11911167e207d6f6561",
    "model-00014-of-00033.safetensors": "b90ae5dfa42b65d406537bf7325bf66e2458e535271c8988b259ee7705d56cb0",
    "model-00015-of-00033.safetensors": "c7981bd332476b6f129b9b06a082b5200792eaa23c78a8f66c45c78b601c93e0",
    "model-00016-of-00033.safetensors": "d16bc0f0645b20b3e69b62c9b0ad70464cf4507158da52af3d4a41dbcea16eb6",
    "model-00017-of-00033.safetensors": "29ff0d4b9865f8f3eb8f9b880838d694784f2d30e073ce9778db59d221be74bb",
    "model-00018-of-00033.safetensors": "a09b09057cdb1621da2715158b94b9f90ba69aec5ca7e2e854fdd0ef7e3bab2a",
    "model-00019-of-00033.safetensors": "3aef173e0c7d7d9d57cad34ca7fd8ddf25cd388d954b66584351a1cbe1477ee8",
    "model-00020-of-00033.safetensors": "5fe2bf09c2b79565ba1e7ca0b9073696b2c7f640c4fbae14ea764b7e1cfaee29",
    "model-00021-of-00033.safetensors": "3ce355340220964cec43e80402abdead97509ced363795275813aa17111f0607",
    "model-00022-of-00033.safetensors": "f3c4b078e4cbe7922797294fbabe4a2c9d53c86dce2f1248a7efbbe6e1120e84",
    "model-00023-of-00033.safetensors": "87a0ffac7540780cd412f98ffffd4036b1f944699bd59c8fea445e3f24eac4a4",
    "model-00024-of-00033.safetensors": "47f2123ba0debbacf836e9eba9c14b41455f1ffb9a290e55938900f8436a4285",
    "model-00025-of-00033.safetensors": "6431fbd1cc52602fb46e742c2a216522212ed3ba4cebc157a107b0251bcb86be",
    "model-00026-of-00033.safetensors": "8c23f517390f25e7c0055f106d3e62617f36a8e8155c4b11564d1ff1713baba8",
    "model-00027-of-00033.safetensors": "eaa49b3fea36f5f95493041e681e93bb87b593a5e96d64a852cc7200bb0c2f3a",
    "model-00028-of-00033.safetensors": "bc0b4441e9367b0bac72c40d5dc34ae289237c9bb9890f1c7d5e74f87f655990",
    "model-00029-of-00033.safetensors": "52b574aedde474bc0628d10f5ba200cc7940ae6827ca9925ec438ef0fc058e4c",
    "model-00030-of-00033.safetensors": "e740b7b0c20952d7b1469da82fe041473f8e5527b93f71781b4c894050ffc865",
    "model-00031-of-00033.safetensors": "666d902ca53b8fe0be9053cb79a30337ded64a500432c16094e75c77c9e0f0b3",
    "model-00032-of-00033.safetensors": "38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24",
    "model-00033-of-00033.safetensors": "2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e",
    "model.safetensors.index.json": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    "tokenizer-compat/tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
}


def _config(directory: Path):
    path = directory / "config.json"
    return json.loads(path.read_text()) if path.is_file() and path.stat().st_size else {}


def is_qwen4(directory: Path) -> bool:
    return _config(directory).get("model_type") == "qwen4_moe"


def is_w4(directory: Path) -> bool:
    config = _config(directory)
    return config.get("model_type") == "qwen4_moe" and config.get("quantization") == {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
    }


def is_official(directory: Path) -> bool:
    config = _config(directory)
    return (
        config.get("model_type") == "qwen4_moe"
        and config.get("quantization") is None
        and config.get("quantization_config") is None
        and config.get("text_config", {}).get("split_ngram_parts") == 128
    )


def checkpoint(directory: Path):
    if is_official(directory):
        return BF16_REPO, BF16_REVISION, BF16_SHA256
    if is_w4(directory):
        return W4_REPO, W4_REVISION, W4_SHA256
    if is_qwen4(directory):
        return Q4_REPO, Q4_REVISION, Q4_SHA256
    return REPO, REVISION, SHA256


def resolve(path: str | Path | None = None) -> Path:
    aliases = (
        (QWEN4_BF16, BF16_REPO, BF16_REVISION, "KAZEBOX_QWEN4_BF16_MODEL", BF16_SHA256),
        (QWEN4_W4, W4_REPO, W4_REVISION, "KAZEBOX_QWEN4_W4_MODEL", W4_SHA256),
        (QWEN4, Q4_REPO, Q4_REVISION, "KAZEBOX_QWEN4_MODEL", Q4_SHA256),
    )
    selected = next((entry for entry in aliases if str(path) in entry[:2]), None)
    if selected:
        name, repo, revision, env, hashes = selected
        path = os.environ.get(env)
        local = Path("weights") / name
        if not path and local.is_dir():
            path = local
    else:
        repo, revision, env, hashes = REPO, REVISION, "KAZEBOX_MODEL", SHA256
        if path is None or str(path) in ("Qwen3-4B", REPO):
            path = os.environ.get(env)
    if path is None:
        root = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache"))
        home = Path(os.environ.get("HF_HOME", root / "huggingface"))
        hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
        path = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
    directory = Path(path).expanduser().resolve()
    if selected is None and is_qwen4(directory):
        repo, revision, hashes = checkpoint(directory)
        env = next(entry[3] for entry in aliases if entry[1] == repo)
    missing = [name for name in hashes if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {directory}. "
            f"Set {env} or run: hf download {repo} --revision {revision}"
        )
    if selected and not is_qwen4(directory):
        raise ValueError(f"Expected a Qwen4 checkpoint in {directory}")
    if selected and checkpoint(directory)[0] != repo:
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
    name = "tokenizer-compat/tokenizer.json" if is_official(directory) else "tokenizer.json"
    return Tokenizer.from_file(str(directory / name))
