"""Single-GPU Qwen4. Resident W4 experts, host n-grams and paged attention."""

from pathlib import Path

import torch

from kazebox.models.qwen4.config import Shape
from kazebox.snapshot import QWEN4, W4_REVISION

from .blocks import PLE, Layer, Mixer
from .cache import Batch
from .decoder import Decoder
from .weights import Reader


class Qwen4Cuda(Decoder):
    model_id = QWEN4
    revision = W4_REVISION
    eos_token_ids = frozenset((Shape.eos, Shape.boundary))

    def __init__(self, path, *, max_context=None, graphs=True, warm_ple=True):
        shape = Shape(limit=Shape.limit if max_context is None else max_context)
        if type(shape.limit) is not int:
            raise ValueError("Invalid CUDA context")
        reader = Reader.open(Path(path), shape)
        super().__init__(shape, reader, graphs)
        model = reader.child("model")
        self.embed = model.matrix("embed_tokens", self.shape.vocab, 2048)
        self.ple = PLE(model.child("layers.1.ple"), self.shape.boundary, warm_ple)
        inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64))
        self.layers = [Layer(model.child(f"layers.{i}"), i, inv) for i in range(40)]
        self.final = Mixer(model.child("hyper_connection_mixer"), final=True)
        self.head = reader.matrix("lm_head", self.shape.vocab, 2048)
        if reader.arrays:
            raise ValueError(f"Unmapped Qwen4 tensors: {list(reader.arrays)[:4]}")
        torch.cuda.empty_cache()

    def cache_projections(self, available):
        # Benefit per byte: long-K mixers, attention outputs, mixer up, shared MLP.
        mixers = [block for layer in self.layers for block in (layer.in_mix, layer.out_mix)]
        groups = (
            [m.down for m in mixers],
            [layer.attn.output for layer in self.layers],
            [layer.attn.inputs for layer in self.layers],
            [m.up for m in mixers],
            [layer.moe.shared for layer in self.layers],
        )
        self.cached_bytes = 0
        for group in groups:
            for m in group:
                size = m.w.numel() * 8 * 2
                if self.cached_bytes + size <= available:
                    m.cache()
                    self.cached_bytes += size
        torch.cuda.empty_cache()

    def _run(self, ids, meta, rows, *, sparse, cache_only=False, fresh=False):
        batch = Batch(meta, ids.shape[1], sparse, fresh)
        x = self.embed.embed(ids.flatten()).repeat(1, 4)
        for i, layer in enumerate(self.layers):
            if i == 1:
                x = self.ple(x, rows, self.pool, batch)
            x = layer(x, self.pool, batch)
        if not cache_only:
            last = x.view(len(ids), batch.steps, -1)[:, -1].contiguous()
            mixed, _ = self.final(last)
            return self.head(mixed)
