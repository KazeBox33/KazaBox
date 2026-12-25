"""One native Qwen4 MTP layer. Only the target model can commit a token."""

from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx

from kazebox.engine import greedy_token

from .blocks import Mixer, centered_norm, route, swiglu
from .mtp_weights import load_weights
from .qsa import QSA, _rotate
from .verify import DraftStats, accept
from .weights import Matrix


def sketch(head):
    """A 2-bit draft-only vocabulary index. Never substitute it for target logits."""

    def group(i):
        parts = [a[i : i + 16384] for a in (head.packed, head.scales, head.biases)]
        block = mx.dequantize(*parts, group_size=64, bits=head.bits)
        result = mx.quantize(block, group_size=64, bits=2)
        mx.eval(result)
        return result

    parts = [group(i) for i in range(0, head.packed.shape[0], 16384)]
    packed = [mx.concatenate(arrays) for arrays in zip(*parts, strict=True)]
    mx.eval(packed)
    return Matrix(*packed, bits=2, stable=False)


class MTP:
    """Immutable prediction weights, with a private KV history per generation."""

    def __init__(self, directory):
        try:
            reader, self.experts = load_weights(directory)
        except ImportError as exc:
            raise ValueError("Install the MTP extra with uv sync --extra mtp") from exc
        self.embedding_norm = reader.take("pre_fc_norm_embedding.weight", (2048,))
        self.hidden_norm = reader.take("pre_fc_norm_hidden.weight", (8192,))
        self.fc_embedding = reader.matrix("fc_embedding", 2048, 2048)
        self.fc_hidden = reader.matrix("fc_hidden", 2048, 2048)
        layer = reader.child("layers.0")
        self.in_mix = Mixer(layer.child("attn_hyper_connection"))
        self.out_mix = Mixer(layer.child("mlp_hyper_connection"))
        self.attn = QSA(layer.child("self_attn"), None)
        mlp = layer.child("mlp")
        self.router = mlp.matrix("gate", 256, 2048)
        shared = mlp.child("shared_expert")
        self.gate = shared.matrix("gate_proj", 512, 2048)
        self.up = shared.matrix("up_proj", 512, 2048)
        self.down = shared.matrix("down_proj", 2048, 512)
        self.scale = mlp.matrix("shared_expert_gate", 1, 2048)
        self.final = Mixer(reader.child("hyper_connection_mixer"), final=True)
        if reader.tensors:
            raise ValueError("Unexpected MTP weights")
        self.index = None

    def prepare(self, model):
        self.index = sketch(model.head)

    def _attend(self, x, angles, cache):
        # All the confirmed pairs contribute K/V. Only the last needs Q, MoE and logits.
        a = self.attn
        last = x[:, -1:]
        q, gate = mx.split(a.q(last).reshape(1, 1, 16, 512), 2, axis=-1)
        k = a.k(x).reshape(1, -1, 2, 256)
        v = a.v(x).reshape(1, -1, 2, 256).swapaxes(1, 2)
        q = _rotate(centered_norm(q, a.q_norm).swapaxes(1, 2), angles[-1:])
        k = _rotate(centered_norm(k, a.k_norm).swapaxes(1, 2), angles)
        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)[:, :, -2048:]
            v = mx.concatenate([cache[1], v], axis=2)[:, :, -2048:]
        z = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / 16)
        y = a.output((z.swapaxes(1, 2) * mx.sigmoid(gate)).reshape(1, 1, 4096))
        return y, (k, v)

    def predict(self, model, hidden, ids, start, cache):
        # Pair the pre-final four-stream hidden state at t with the embedding at t+1.
        angles = model.layers[3].attention.angles[start : start + ids.shape[1]]
        embedding = self.fc_embedding(centered_norm(model.embed.embed(ids), self.embedding_norm))
        h = self.fc_hidden(centered_norm(hidden, self.hidden_norm).reshape(1, -1, 4, 2048))
        x = (h + embedding[:, :, None, :]).reshape(1, -1, 8192)
        mixed, gate = self.in_mix(x)
        y, cache = self._attend(mixed, angles, cache)
        x = Mixer.combine(x[:, -1:], y, gate[:, -1:])
        mixed, gate = self.out_mix(x)
        routed, scores = route(self.router(mixed), 8)
        active = (self.experts(mixed, routed) * scores[..., None]).sum(axis=-2)
        shared = self.down(swiglu(self.gate(mixed), self.up(mixed)))
        update = active + mx.sigmoid(self.scale(mixed)) * shared
        residual = Mixer.combine(x, update.astype(x.dtype), gate)
        token, confidence = self.pick(model.head, self.final(residual))
        return residual, token, cache, confidence

    def pick(self, head, x):
        if self.index is None:
            logits = head(x)
            token = greedy_token(logits)
        else:
            # One finalist per 128 vocabulary entries. Rerank the 1,940
            # finalists with the original rows. The verifier uses all 248,320.
            coarse = self.index(x).reshape(-1, 128)
            ids = mx.argmax(coarse, axis=1) + 128 * mx.arange(coarse.shape[0], dtype=mx.uint32)
            exact = Matrix(head.packed[ids], head.scales[ids], head.biases[ids], head.bits, False)
            logits = exact(x)
            token = ids[greedy_token(logits)]
        confidence = mx.softmax(logits.astype(mx.float32), axis=-1).max()
        return token.reshape(1, 1), confidence


@dataclass
class PredictionStats(DraftStats):
    skipped: int = 0
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0
    direct_seconds: float = 0.0


class Prediction:
    def __init__(self, head, depth, hidden, prompt, first):
        self.head, self.depth = head, depth
        self.cache = None
        self.stats = PredictionStats()
        self.hidden = hidden
        self.shifted = [*prompt[len(prompt) - hidden.shape[1] + 1 :], first]

    def step(self, model, state, remaining):
        n = min(remaining - 1, self.depth or 1)
        last = self.shifted[-1]
        if n == 0:
            return [greedy_token(model.forward([last], state=state)).item()]
        begin = perf_counter()
        proposals = []
        hidden, ids = self.hidden, mx.array([self.shifted], mx.int32)
        start = state.length - hidden.shape[1]
        cache = self.cache
        for i in range(n):
            hidden, ids, cache, confidence = self.head.predict(model, hidden, ids, start, cache)
            if not i:
                # The first pass contains only real pairs. Never keep speculative K/V.
                committed = cache
            proposals.append(ids)
            start = state.length + i
        candidates = mx.concatenate(proposals, axis=1).flatten()
        if not self.depth:
            mx.eval(candidates, confidence)
        guesses = candidates.tolist()
        stats = self.stats
        decision = perf_counter()
        stats.draft_seconds += decision - begin
        if not self.depth and confidence.item() < self.threshold(model):
            # The next pair still needs this real residual, even if no draft was verified.
            result = []
            tokens = [greedy_token(model.forward([last], state=state, hidden=result)).item()]
            self.hidden = result[0]
            stats.skipped += 1
            stats.direct_seconds += perf_counter() - decision
        else:
            tokens, real = accept(model, state, last, guesses, stats)
            self.hidden = real.hidden[:, : len(tokens)]
            stats.verify_seconds += perf_counter() - decision
        self.cache = committed
        self.shifted = tokens
        return tokens

    def threshold(self, model):
        # The draft is already paid for. Verify if the extra target time
        # is worth the probability of saving one full decode, including I/O.
        s = self.stats
        if min(s.windows, s.skipped) < 4:
            return 0.70 if model.tier is not None else 0.55
        direct = s.direct_seconds / s.skipped
        extra = s.verify_seconds / s.windows - direct
        cost = direct + s.draft_seconds / (s.windows + s.skipped)
        return min(0.85, max(0.4, extra / cost))
