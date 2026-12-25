"""TinyLLM's Qwen3 path using only the handwritten course kernels for projections and attention."""

from dataclasses import replace
from pathlib import Path

import torch

from kazebox.models.qwen3_config import Shape
from kazebox.snapshot import REVISION

from .cache import Batch
from .decoder import Decoder
from .ops import ops
from .weights import Matrix, Reader


class Block:
    def __init__(self, reader, shape):
        s = self.shape = shape
        q, kv = s.heads * s.dim, s.kv_heads * s.dim
        self.split = (q, kv, kv)
        self.pre = reader.tensor("input_layernorm.weight", s.width)
        self.post = reader.tensor("post_attention_layernorm.weight", s.width)
        a = reader.child("self_attn")
        self.q_norm = a.tensor("q_norm.weight", s.dim)
        self.k_norm = a.tensor("k_norm.weight", s.dim)
        self.qkv = Matrix.join(
            a.matrix("q_proj", q, s.width),
            a.matrix("k_proj", kv, s.width),
            a.matrix("v_proj", kv, s.width),
        )
        self.out = a.matrix("o_proj", s.width, q)
        mlp = reader.child("mlp")
        self.gate_up = Matrix.join(
            mlp.matrix("gate_proj", s.inner, s.width),
            mlp.matrix("up_proj", s.inner, s.width),
        )
        self.down = mlp.matrix("down_proj", s.width, s.inner)

    def __call__(self, x, batch, inv, pages):
        s, op = self.shape, ops()
        q, k, v = self.qkv(op.rms(x, self.pre, s.eps)).split(self.split, -1)
        q = op.qk_norm_rope(q.view(-1, s.heads, s.dim), self.q_norm, batch.pos, inv, s.eps)
        k = op.qk_norm_rope(k.view(-1, s.kv_heads, s.dim), self.k_norm, batch.pos, inv, s.eps)
        kp, vp = pages
        op.write_kv(kp, vp, batch.addresses, k, v.contiguous().view_as(k))
        y = op.paged(q, kp, vp, batch.table, batch.req, batch.pos, batch.steps >= 16)
        x = x + self.out(y.flatten(1))
        gate, up = self.gate_up(op.rms(x, self.post, s.eps)).chunk(2, -1)
        return x + self.down(op.swiglu(gate, up))


class Qwen3Cuda(Decoder):
    model_id = "Qwen3-4B"
    revision = REVISION

    def __init__(self, path, *, max_context=None, graphs=True):
        path = Path(path)
        config = Shape.read(path / "config.json")
        limit = min(4096, config.limit) if max_context is None else max_context
        if type(limit) is not int or limit > config.limit:
            raise ValueError("Invalid Qwen3 context")
        s = replace(config, limit=limit)
        reader = Reader.qwen3(path)
        super().__init__(s, reader, graphs)
        model = reader.child("model")
        self.embed = model.matrix("embed_tokens", s.vocab, s.width)
        self.inv = s.theta ** (-torch.arange(0, s.dim, 2, device="cuda").float() / s.dim)
        self.layers = [Block(model.child(f"layers.{i}"), s) for i in range(s.layers)]
        self.final = model.tensor("norm.weight", s.width)
        if reader.arrays:
            raise ValueError(f"Unmapped Qwen3 tensors: {list(reader.arrays)[:4]}")
        torch.cuda.empty_cache()

    def _run(self, ids, meta, *, sparse, cache_only=False, fresh=False):
        batch = Batch(meta, ids.shape[1], sparse, fresh)
        x = self.embed.embed(ids.flatten())
        for i, layer in enumerate(self.layers):
            x = layer(x, batch, self.inv, self.pool.kv[i])
        if not cache_only:
            last = x.view(len(ids), batch.steps, -1)[:, -1].contiguous()
            return self.embed(ops().rms(last, self.final, self.shape.eps))
