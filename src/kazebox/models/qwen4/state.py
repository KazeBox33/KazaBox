"""Copy-on-write hybrid sessions. Every layer advances together or none do."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import mlx.core as mx
import numpy as np

from .delta import DeltaState
from .qsa import AttentionState, DecodeState


def prefix_key(tokens, chunk):
    """Key the exact tokenization and numerical path, not the source filename."""
    device = mx.device_info()["architecture"]
    tag = f"kazebox-prefix-v1:{mx.__version__}:{device}:{chunk}:"
    digest = hashlib.sha256(tag.encode())
    digest.update(np.asarray(tokens, dtype="<u4"))
    return digest.hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    owner: object
    length: int
    history: tuple[int, int]
    window: mx.array | None
    layers: tuple[DeltaState | AttentionState | DecodeState | None, ...]

    def tensors(self, *, joined=True):
        if not self.length:
            return {}
        data = {"ple": self.window}
        for i, layer in enumerate(self.layers):
            if joined and isinstance(layer, DecodeState):
                layer = layer.joined()
            for field, value in layer._asdict().items():
                data[f"{i}.{field}"] = value
        return data

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.tensors(joined=False).values())


def restore_layers(tensors, shape, length):
    def take(name, dims, dtype=mx.bfloat16):
        x = tensors.pop(name, None)
        if x is None or x.shape != dims or x.dtype != dtype:
            raise ValueError(f"Invalid Qwen4 session tensor: {name}")
        return x

    window = take("ple", (1, 9, 8192))
    layers = []
    for i, kind in enumerate(shape.layer_types):
        if kind == "linear_attention":
            layer = DeltaState(
                take(f"{i}.window", (1, 3, 8192)),
                take(f"{i}.matrix", (1, 32, 128, 128), mx.float32),
            )
        else:
            kv = (1, 2, length, 256)
            layer = AttentionState(
                take(f"{i}.keys", kv),
                take(f"{i}.values", kv),
                take(f"{i}.summaries", (1, 1, length // 4, 128)),
                take(f"{i}.tail", (1, length % 4, 128)),
            )
        layers.append(layer)
    if tensors:
        raise ValueError("Unexpected Qwen4 session tensors")
    return window, tuple(layers)


class SessionState:
    def __init__(self, owner, capacity, revision, shape):
        if type(capacity) is not int or not 1 <= capacity <= shape.limit:
            raise ValueError("Invalid session capacity")
        self.owner = owner
        self.shape = shape
        self.capacity = capacity
        self.revision = revision
        self.current = Checkpoint(owner, 0, (shape.boundary,) * 2, None, (None,) * shape.layers)

    @property
    def length(self):
        return self.current.length if self.current is not None else 0

    def check(self, owner, count):
        if self.current is None or self.owner is not owner:
            raise ValueError("Closed session or different Qwen4 model")
        if self.length + count > self.capacity:
            raise ValueError("Session capacity exceeded")

    def evaluate(self, *outputs):
        self.check(self.owner, 0)
        mx.eval(*outputs, self.current.tensors(joined=False))

    def snapshot(self):
        self.evaluate()
        return self.current

    def restore(self, checkpoint):
        self.check(checkpoint.owner, 0)
        if checkpoint.length > self.capacity:
            raise ValueError("Checkpoint exceeds session capacity")
        self.current = checkpoint

    def save(self, path: Path, *, prefix=None):
        data = self.snapshot()
        if not data.length:
            raise ValueError("Cannot serialize an empty session")
        meta = {
            "version": "1",
            "revision": self.revision,
            "length": str(data.length),
            "history": json.dumps(data.history),
        }
        if prefix is not None:
            meta["prefix_key"] = prefix
        mx.save_safetensors(str(path), data.tensors(), metadata=meta)

    def load(self, path: Path, *, prompt=None, chunk=None):
        self.check(self.owner, 0)
        tensors, meta = mx.load(str(path), format="safetensors", return_metadata=True)
        length = int(meta.get("length", 0))
        if prompt is not None:
            # A changed file, model, backend or split is a miss. Never evaluate
            # the checkpoint tensors or change the session in that case.
            if (
                meta.get("version") != "1"
                or meta.get("revision") != self.revision
                or not 0 < length < len(prompt)
                or length > 16384
                or length % chunk
                or meta.get("prefix_key") != prefix_key(prompt[:length], chunk)
            ):
                return
        if meta.get("version") != "1" or meta.get("revision") != self.revision:
            raise ValueError("Checkpoint is for another model revision")
        history = json.loads(meta.get("history", "[]"))
        if (
            not 1 <= length <= self.capacity
            or not isinstance(history, list)
            or len(history) != 2
            or any(type(i) is not int or not 0 <= i < self.shape.vocab for i in history)
        ):
            raise ValueError("Invalid Qwen4 session metadata")
        window, layers = restore_layers(tensors, self.shape, length)
        loaded = Checkpoint(self.owner, length, tuple(history), window, layers)
        mx.eval(loaded.tensors())
        self.restore(loaded)

    def prepare_prefix(self, model, prompt, chunk, path):
        """One explicit file per shared prompt. Cache no logits and no generated answer."""
        self.check(model._owner, len(prompt))
        if self.length or path.suffix != ".safetensors" or not 1 <= chunk <= 256:
            raise ValueError("Use an empty session, a .safetensors path and a chunk of 1..256")
        # Leave a nonempty tail to produce logits under the original chunk geometry.
        length = min(len(prompt) - 1, 16384) // chunk * chunk
        if length <= 0:
            return "short"
        if path.exists():
            try:
                self.load(path, prompt=prompt, chunk=chunk)
            except (RuntimeError, OSError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid local prefix file: {path}") from exc
            return "hit" if self.length else "miss"
        path.parent.mkdir(parents=True, exist_ok=True)
        prefix = prompt[:length]
        model.prefill(prefix, self, chunk, cache_only=True)
        # Publish only a complete private file. A simultaneous writer or a
        # pre-existing file always wins; never replace someone else's data.
        with NamedTemporaryFile(dir=path.parent, suffix=".safetensors") as temp:
            self.save(Path(temp.name), prefix=prefix_key(prefix, chunk))
            try:
                os.link(temp.name, path)
            except FileExistsError:
                return "race"
        return "saved"

    def close(self):
        self.current = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
