"""Single-GPU Qwen4. Resident W4 or streamed BF16 experts, host n-grams and paged attention."""

from pathlib import Path

import numpy as np
import torch

from kazebox.models.qwen4.config import Shape
from kazebox.snapshot import BF16_REVISION, QWEN4, W4_REVISION, is_official

from .blocks import PLE, Layer, Mixer
from .cache import Batch, PackedBatch
from .decoder import Decoder
from .official import OfficialReader
from .tier import ExpertTier
from .weights import Reader


class Qwen4Cuda(Decoder):
    model_id = QWEN4
    revision = W4_REVISION
    eos_token_ids = frozenset((Shape.eos, Shape.boundary))

    def __init__(
        self,
        path,
        *,
        max_context=None,
        graphs=True,
        warm_ple=True,
        expert_cache_mib=None,
        expert_host_mib=0,
        warm_experts=False,
        expert_overlap=False,
    ):
        shape = Shape(limit=Shape.limit if max_context is None else max_context)
        if type(shape.limit) is not int:
            raise ValueError("Invalid CUDA context")
        path = Path(path)
        self.streamed = is_official(path)
        self.expert_cache_mib = expert_cache_mib
        self.expert_host_mib = expert_host_mib
        self.warm_experts = warm_experts
        self.expert_overlap = expert_overlap
        if self.streamed:
            self.revision = BF16_REVISION
            reader = OfficialReader.open(path, shape)
        else:
            if expert_cache_mib is not None or expert_host_mib or warm_experts or expert_overlap:
                raise ValueError("CUDA W4 keeps all experts resident")
            reader = Reader.open(path, shape)
        # A conditional host upload cannot be recorded in a static decode graph.
        super().__init__(shape, reader, graphs and not self.streamed)
        model = reader.child("model.language_model" if self.streamed else "model")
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
        if self.streamed:
            banks = [layer.moe.bank for layer in self.layers]
            self.tier = ExpertTier(
                banks,
                available,
                self.expert_cache_mib,
                host_mib=self.expert_host_mib,
                warm=self.warm_experts,
                overlap=self.expert_overlap,
            )
            return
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
        return self._layers(ids, batch, rows, cache_only)

    def _packed(self, history, meta, lengths, cache_only):
        batch = PackedBatch(meta, lengths, self.pool.indexed)
        ids = torch.tensor([t for h in history for t in h[2:]], device="cuda")
        # Phrase hashes use two previous tokens from this request, never its neighbour.
        rows = [self.ple.table.lookup(np.asarray([h], dtype=np.int64)) for h in history]
        return self._layers(ids, batch, torch.cat(rows).cuda(), cache_only)

    def _layers(self, ids, batch, rows, cache_only):
        x = self.embed.embed(ids.flatten()).repeat(1, 4)
        for i, layer in enumerate(self.layers):
            if i == 1:
                x = batch.apply(self.ple, self.pool, x, rows)
            x = layer(x, self.pool, batch)
        if not cache_only:
            mixed, _ = self.final(batch.last(x))
            return self.head(mixed)
