"""Qwen4 text blocks. Linear inputs are flat [batch * steps, channels]."""

import torch
import torch.nn.functional as F

from .ops import ops
from .tier import ExpertBank


def stream_norm(x, w):
    # Community W4 already folds the +1 of centered RMSNorm into the scales.
    return ops().rms(x.contiguous().view(-1, 4, 2048), w.view(4, 2048), 1e-6)


class Mixer:
    def __init__(self, reader, final=False):
        self.norm = reader.tensor("hc_norm.weight", 8192)
        self.down = reader.matrix("input_mix_weight_down", 256 if final else 260, 8192)
        self.up = reader.matrix("input_mix_weight_up", 8192, 256)

    def __call__(self, x):
        normed = stream_norm(x, self.norm)
        hidden = self.down(normed.flatten(1))
        weights = self.up(F.silu(hidden[:, :256] * 0.25))
        mixed = ops().mix(normed, weights)
        return mixed, hidden[:, 256:]

    @staticmethod
    def inject(x, update, gates):
        return ops().inject(x, update, gates)


class PLE:
    def __init__(self, reader, boundary, warm):
        self.table = reader.phrases(boundary, warm)
        self.kv = reader.join(
            reader.matrix("key_proj", 8192, 2048), reader.matrix("value_proj", 2048, 2048)
        )
        self.key = reader.tensor("norm_key.weight", 8192)
        self.query = reader.tensor("norm_query.weight", 8192)
        self.norm = reader.tensor("norm_conv.weight", 8192)
        self.conv = reader.tensor("conv1d.weight", 8192, 4, 1)

    def __call__(self, x, rows, pool, batch):
        embeddings = rows if rows.dtype == torch.bfloat16 else ops().phrases(rows)
        k, v = self.kv(embeddings).split((8192, 2048), -1)
        scores = (stream_norm(k, self.key) * stream_norm(x, self.query)).sum(-1) / 2048**0.5
        gates = torch.sigmoid(scores.sign() * scores.abs().clamp_min(1e-6).sqrt())
        values = (gates.unsqueeze(-1) * v[:, None]).flatten(1)
        inputs = stream_norm(values, self.norm).flatten(1)
        correction = ops().causal_conv(inputs, self.conv, pool.ple[0], batch.slots)
        return x + (values + correction)


class DeltaNet:
    def __init__(self, reader, index):
        self.index = index
        self.inputs = reader.join(
            reader.matrix("in_proj_qkv", 8192, 2048),
            reader.matrix("in_proj_z", 4096, 2048),
            reader.matrix("in_proj_a", 32, 2048),
            reader.matrix("in_proj_b", 32, 2048),
        )
        self.a_log = reader.tensor("A_log", 32)
        self.bias = reader.tensor("dt_bias", 32)
        self.conv = reader.tensor("conv1d.weight", 8192, 4, 1)
        self.norm = reader.tensor("norm.weight", 128)
        self.output = reader.matrix("out_proj", 2048, 4096)

    def __call__(self, x, pool, batch):
        qkv, z, ab = self.inputs(x).split((8192, 4096, 64), -1)
        heads = ops().causal_conv(qkv, self.conv, pool.conv[self.index], batch.slots)
        y = ops().delta(heads, ab, self.a_log, self.bias, pool.delta[self.index], batch.slots)
        normed = ops().rms(y, self.norm, 1e-6).flatten(1)
        return self.output((normed.float() * z.float().sigmoid()).bfloat16())


def select_blocks(query, summaries, positions):
    """Only complete groups of four can enter the 512-block budget."""
    dots = query.float() @ summaries.float().transpose(1, 2)
    scores = dots.relu_().view(-1, 4, dots.shape[-1]).sum(1)
    if scores.shape[-1] <= 1024:
        return ops().shortlist(scores, positions)
    complete = (positions + 1) // 4
    valid = torch.arange(scores.shape[-1], device=scores.device) < complete[:, None]
    picks = scores.masked_fill_(~valid, -torch.inf).topk(512, sorted=False).indices
    return picks.sort(-1).values


def first_chunk(q, k, v, steps):
    """No older pages: the entire causal window is already in the new K/V tensors."""

    def heads(x):
        return x.view(-1, steps, x.shape[1], 256).transpose(1, 2)

    # PyTorch 2.1 SDPA needs equal head counts. Never expand the stored KV cache.
    query = heads(q)
    keys, values = (heads(x).repeat_interleave(8, dim=1) for x in (k, v))
    y = F.scaled_dot_product_attention(query, keys, values, is_causal=True)
    return y.transpose(1, 2).reshape_as(q)


class QSA:
    def __init__(self, reader, index, inv):
        self.index, self.inv = index, inv
        self.inputs = reader.join(
            reader.matrix("q_proj", 8192, 2048),
            reader.matrix("k_proj", 512, 2048),
            reader.matrix("v_proj", 512, 2048),
            reader.matrix("indexer.index_qk_proj", 640, 2048),
        )
        self.q_norm = reader.tensor("q_norm.weight", 256)
        self.k_norm = reader.tensor("k_norm.weight", 256)
        self.iq_norm = reader.tensor("indexer.q_layernorm.weight", 128)
        self.ik_norm = reader.tensor("indexer.k_layernorm.weight", 128)
        self.output = reader.matrix("o_proj", 2048, 4096)

    def select(self, proj, pool, batch):
        if not pool.indexed:
            return None
        pages = pool.index[self.index]
        ops().index_update(
            proj[:, 4],
            batch.slots,
            batch.pos,
            batch.addresses,
            self.ik_norm,
            self.inv,
            pages,
            pool.tail[self.index],
        )
        if not batch.sparse:
            return None
        # Gather summaries by physical page, not the much larger KV cache.
        summaries = pages.index_select(0, batch.table.flatten())
        query = ops().qk_norm_rope(proj[:, :4], self.iq_norm, batch.pos, self.inv, 1e-6)
        # Flatten all query heads in a chunk, sharing summaries across token rows.
        q = query.view(len(batch.slots), -1, 128)
        k = summaries.view(len(batch.slots), -1, 128)
        return select_blocks(q, k, batch.pos)

    def __call__(self, x, pool, batch):
        q, k, v, index = self.inputs(x).split((8192, 512, 512, 640), -1)
        q, gate = q.view(-1, 16, 512).chunk(2, -1)
        q = ops().qk_norm_rope(q, self.q_norm, batch.pos, self.inv, 1e-6)
        k = ops().qk_norm_rope(k.view(-1, 2, 256), self.k_norm, batch.pos, self.inv, 1e-6)
        kp, vp = pool.kv[self.index]
        v = v.view(-1, 2, 256).contiguous()
        ops().write_kv(kp, vp, batch.addresses, k, v)
        selected = self.select(index.view(-1, 5, 128), pool, batch)
        if batch.fresh and batch.steps >= 16 and selected is None:
            y = first_chunk(q, k, v, batch.steps)
        else:
            tiled = batch.steps >= 16 and selected is None
            y = ops().paged(q, kp, vp, batch.table, batch.req, batch.pos, tiled, False, selected)
        return self.output((y * gate.sigmoid()).flatten(1))


class MoE:
    def __init__(self, reader):
        self.router = reader.tensor("gate.weight", 256, 2048)
        self.bank = None
        if reader.streamed:
            self.bank = ExpertBank(
                reader.take("experts.gate_up_proj", 256, 1024, 2048),
                reader.take("experts.down_proj", 256, 2048, 512),
            )
        else:
            expert = reader.child("switch_mlp")
            self.gate_up = reader.join(
                expert.matrix("gate_proj", 512, 2048, experts=True),
                expert.matrix("up_proj", 512, 2048, experts=True),
            ).tile_experts()
            self.down = expert.matrix("down_proj", 2048, 512, experts=True).tile_experts()
        self.shared = reader.join(
            reader.matrix("shared_expert.gate_proj", 512, 2048),
            reader.matrix("shared_expert.up_proj", 512, 2048),
            reader.matrix("shared_expert_gate", 1, 2048),
        )
        self.shared_down = reader.matrix("shared_expert.down_proj", 2048, 512)

    def __call__(self, x, steps):
        logits = ops().router(x, self.router) if len(x) <= 16 else F.linear(x, self.router)
        scores, ids = ops().route_top8(logits)
        if self.bank is not None:
            routed = self.bank(x, ids, steps)
        else:
            # Expert IDs stay on the device. No CPU round trip for any of the 40 routers.
            tiles = ops().routes(ids) if len(x) >= 32 else None
            gate, up = self.gate_up.experts(x, ids, tiles).chunk(2, -1)
            routed = self.down.experts(ops().swiglu(gate, up), ids, tiles).view(len(x), 8, 2048)
        gate, up, scale = self.shared(x).split((512, 512, 1), -1)
        shared = self.shared_down(ops().swiglu(gate, up))
        return ops().combine(routed, scores, shared, scale)


class Layer:
    def __init__(self, reader, i, inv):
        self.in_mix = Mixer(reader.child("attn_hyper_connection"))
        self.attn = (
            QSA(reader.child("self_attn"), i // 4, inv)
            if i % 4 == 3
            else DeltaNet(reader.child("linear_attn"), i - i // 4)
        )
        self.out_mix = Mixer(reader.child("mlp_hyper_connection"))
        self.moe = MoE(reader.child("mlp"))

    def __call__(self, x, pool, batch):
        mixed, gates = self.in_mix(x)
        x = Mixer.inject(x, batch.apply(self.attn, pool, mixed), gates)
        mixed, gates = self.out_mix(x)
        return Mixer.inject(x, self.moe(mixed, batch.steps), gates)
