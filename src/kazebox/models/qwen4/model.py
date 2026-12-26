"""Independent Qwen4 text forward; the scheduler never needs to know the layer layout."""

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import psutil

from kazebox.memory.policy import plan_cache, staging_bytes
from kazebox.memory.tier import ExpertTier
from kazebox.snapshot import Q4_REVISION, QWEN4, W4_REVISION, is_w4

from . import runtime
from .blocks import Mixer, MoE
from .delta import DeltaNet
from .ple import PLE, open_table
from .qsa import QSA, DecodeState
from .state import Checkpoint, SessionState
from .verify import verifying
from .weights import Reader, Shape


@dataclass
class _Prompt:
    """Private working state for one prompt, published only after the last layer."""

    rows: list
    layers: list
    history: tuple[int, int]
    window: mx.array | None
    last: bool


class Layer:
    def __init__(self, reader, shape, kind, angles):
        self.in_mix = Mixer(reader.child("attn_hyper_connection"))
        self.attention = (
            DeltaNet(reader.child("linear_attn"))
            if kind == "linear_attention"
            else QSA(reader.child("self_attn"), angles)
        )
        self.out_mix = Mixer(reader.child("mlp_hyper_connection"))
        self.moe = MoE(reader.child("mlp"), shape)

    def attend(self, x, previous):
        mixed, gates = self.in_mix(x)
        result, state = self.attention(mixed, previous)
        x = self.in_mix.combine(x, result, gates)
        return x, state

    def __call__(self, x, previous):
        x, state = self.attend(x, previous)
        mixed, gates = self.out_mix(x)
        result, routes = self.moe(mixed)
        return self.out_mix.combine(x, result, gates), state, routes

    def attend_chunks(self, inputs, state):
        if isinstance(self.attention, QSA) and len(inputs) > 1:
            mixed, gates = zip(*(self.in_mix(x) for x in inputs), strict=True)
            updates, state = self.attention.chunks(mixed, state)
            residuals = [
                self.in_mix.combine(x, update, gate)
                for x, update, gate in zip(inputs, updates, gates, strict=True)
            ]
        else:
            residuals = []
            for x in inputs:
                x, state = self.attend(x, state)
                residuals.append(x)
        return residuals, state

    def experts(self, residuals):
        queries, injections = zip(*(self.out_mix(x) for x in residuals), strict=True)
        outputs = self.moe.chunks(queries)
        return [
            self.out_mix.combine(x, update, gates)
            for x, update, gates in zip(residuals, outputs, injections, strict=True)
        ]


def _stack(layers):
    if len(layers) == 1 or layers[0] is None:
        return layers[0]
    return type(layers[0])(*(mx.concatenate(list(parts)) for parts in zip(*layers, strict=True)))


def _row(layer, i):
    if isinstance(layer, list):
        return layer[i]
    return type(layer)(*(a[i : i + 1] for a in layer))


class Qwen4:
    model_id = QWEN4
    chunk_size = 128
    prefill_span = 4096
    read_span = 16384
    max_context = 131072
    max_num_seqs = 2
    replay = False
    eos_token_ids = frozenset((Shape.eos, Shape.boundary))

    def make_runtime(self, sequences, tokens, max_blocks, enable_prefix_caching):
        return runtime.make_runtime(self, sequences, tokens, max_blocks, enable_prefix_caching)

    @classmethod
    def load(
        cls,
        directory: Path,
        *,
        stable=True,
        expert_cache_mib=None,
        expert_prefetch=False,
        expert_overlap=False,
        replay=False,
        max_context=None,
    ):
        directory = Path(directory)
        context = Shape.limit if max_context is None else max_context
        if type(context) is not int or not 1 <= context <= cls.max_context:
            raise ValueError(f"Qwen4 max_context must be in 1..{cls.max_context}")
        community = is_w4(directory)
        if (community or context > Shape.limit) and expert_cache_mib is None:
            expert_cache_mib = 1024 if context > 65536 else 2048 if context > 32768 else 4096
        if expert_cache_mib is not None and (
            type(expert_cache_mib) is not int or expert_cache_mib < 0
        ):
            raise ValueError("expert_cache_mib must be a nonnegative integer")
        if expert_prefetch and expert_cache_mib is None:
            raise ValueError("Expert prefetch requires an expert cache budget")
        if expert_overlap and (not expert_cache_mib or expert_prefetch):
            raise ValueError("Expert overlap needs a positive expert cache without prefetch")
        if replay and stable:
            raise ValueError("Fixed replay requires native projections")
        if not mx.metal.is_available() or mx.device_info()["memory_size"] < 24 << 30:
            raise ValueError("Qwen4 requires Metal and at least 24 GiB of unified memory")
        shape = Shape(limit=context)
        table = None if community else open_table(directory)
        reader = Reader.open(
            directory, shape, stable=stable, stream_experts=expert_cache_mib is not None
        )
        model = cls(shape, reader, table)
        if replay:
            model.replay = True
            model.backend = "mlx-replay"
        if expert_cache_mib is not None:
            model._place_experts(expert_cache_mib << 20, expert_prefetch)
            model.tier.overlap = expert_overlap
            if expert_overlap:
                for store in model.tier.stores:
                    store.read_lanes = 4
        return model

    def __init__(self, shape, reader, table):
        self.shape, self._owner = shape, object()
        # Long sessions trade concurrency for a bounded persistent state.
        self.session_limit = min(4, max(1, 32768 // shape.limit))
        self.max_num_seqs = min(2, self.session_limit)
        self.tier = None
        self.stable = reader.stable
        self.revision = W4_REVISION if reader.community else Q4_REVISION
        self.backend = "mlx-hybrid" if self.stable else "mlx-native"
        # Allow a full prompt chunk plus concurrent decode rows.
        self.step_tokens = self.chunk_size if self.stable else self.chunk_size + 16
        model = reader.child("model")
        self.embed = model.matrix("embed_tokens", shape.vocab, shape.width)
        frequencies = 1.0 / (1e7 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64))
        angles = mx.arange(shape.limit, dtype=mx.float32)[:, None] * frequencies
        mx.eval(angles)
        self.ple = PLE(model.child("layers.1.ple"), table, shape.boundary)
        self.layers = [
            Layer(model.child(f"layers.{i}"), shape, kind, angles)
            for i, kind in enumerate(shape.layer_types)
        ]
        self.final = Mixer(model.child("hyper_connection_mixer"), final=True)
        self.head = reader.matrix("lm_head", shape.vocab, shape.width)
        reader.finish()

    def _place_experts(self, limit, prefetch):
        layouts = [layer.moe.parts for layer in self.layers]
        widths = [sum(t.stride for t in parts) for parts in layouts]
        # Leave room for all live sessions and two stable prefix snapshots.
        sessions = runtime.HybridBudget(
            self.session_limit * ((self.shape.limit + 127) // 128),
            self.session_limit,
            2 if self.stable or self.replay else 0,
            self.shape.limit,
        )
        memory = psutil.virtual_memory()
        workspace = (2 if self.shape.limit > 8192 else 1) << 30
        budget = plan_cache(
            widths,
            self.shape.experts,
            limit,
            total=memory.total,
            available=min(
                memory.available,
                mx.device_info()["max_recommended_working_set_size"] - mx.get_active_memory(),
            ),
            sessions=sessions.kv_bytes,
            workspace=workspace + staging_bytes(layouts, prefetch),
        )
        self.tier = ExpertTier(layouts, budget, prefetch=prefetch)
        # Amortize disk reads across prompt chunks. Leave slots for live decode rows.
        self.step_tokens = 1024 + 3
        for i, layer in enumerate(self.layers):
            layer.moe.tier = self.tier
            layer.moe.layer_id = i
            if prefetch and i + 1 < len(self.layers):
                layer.moe.next_router = self.layers[i + 1].moe.router

    def close(self):
        if self.tier is not None:
            self.tier.close()
        # HTTP callbacks can outlive shutdown. Release mapped tables and the
        # backbone now, without waiting for every reference to the server to die.
        self._owner = None
        self.layers.clear()
        self.embed = self.ple = self.final = self.head = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def create_kv_cache(self, capacity=None):
        if self._owner is None:
            raise ValueError("Closed Qwen4 model")
        return SessionState(
            self._owner,
            self.shape.limit if capacity is None else capacity,
            f"{self.revision}:{self.backend}",
            self.shape,
        )

    def prefill(self, tokens, state, chunk, *, cache_only=False, hidden=None):
        """Advance a single prompt layer by layer, preserving each chunk's math."""
        if not tokens or type(chunk) is not int or not 1 <= chunk <= 256:
            raise ValueError("Expected nonempty input and a chunk size in 1..256")
        state.check(self._owner, len(tokens))
        if any(type(t) is not int or not 0 <= t < self.shape.vocab for t in tokens):
            raise ValueError("Token outside vocabulary")
        # Limit live four-stream activations and queued per-chunk workspace.
        span = self.span_size(chunk)
        past = state.current
        layers = list(past.layers)
        history, window = past.history, past.window
        for start in range(0, len(tokens), span):
            rows = [
                tokens[i : i + chunk] for i in range(start, min(len(tokens), start + span), chunk)
            ]
            last = not cache_only and start + span >= len(tokens)
            scores, history, window = self._prefill_span(
                rows, layers, history, window, last, hidden
            )
            mx.eval(layers, window, [] if scores is None else [scores])
        # Publish only after all spans succeed, including the last disk read.
        state.current = Checkpoint(
            self._owner, past.length + len(tokens), history, window, tuple(layers)
        )
        return scores

    def span_size(self, chunk):
        # One disk read per layer for up to 128 chunks; the service has a separate
        # admission budget to keep live decoders responsive.
        return chunk * min(128, self.read_span // chunk)

    def _prefill_span(self, rows, layers, history, window, last, hidden=None):
        prompt = _Prompt(rows, layers, history, window, last)
        scores = self._run_prompts([prompt], hidden)
        return scores[0], prompt.history, prompt.window

    def prefill_batch(self, tokens, states, last):
        """Run independent prompt slices together. Only expert reads are shared."""
        if not tokens or len(set(states)) != len(states):
            raise ValueError("Expected a distinct session per prompt")
        prompts = []
        chunk = self.chunk_size
        for ids, state, ready in zip(tokens, states, last, strict=True):
            state.check(self._owner, len(ids))
            if not ids or any(type(t) is not int or not 0 <= t < self.shape.vocab for t in ids):
                raise ValueError("Expected non-empty, valid token rows")
            rows = [ids[j : j + chunk] for j in range(0, len(ids), chunk)]
            past = state.current
            prompts.append(_Prompt(rows, list(past.layers), past.history, past.window, ready))
        scores = self._run_prompts(prompts)
        # A failed read or evaluation leaves all sessions at their original offsets.
        mx.eval(
            [p.layers for p in prompts],
            [p.window for p in prompts],
            [s for s in scores if s is not None],
        )
        for state, ids, p in zip(states, tokens, prompts, strict=True):
            state.current = Checkpoint(
                self._owner, state.length + len(ids), p.history, p.window, tuple(p.layers)
            )
        return scores

    def _run_prompts(self, prompts, hidden=None):
        rows = [row for p in prompts for row in p.rows]
        embeddings = [self.embed.embed(mx.array([row], mx.int32)) for row in rows]
        blocks = [mx.tile(x, (1, 1, self.shape.streams)) for x in embeddings]
        count = sum(map(len, rows))
        spans = []
        start = 0
        for p in prompts:
            spans.append(slice(start, start + len(p.rows)))
            start += len(p.rows)
        for i, layer in enumerate(self.layers):
            if self.tier is not None and count >= 256:
                self.tier.begin_prompt(i)
            # Attention, the PLE history and recurrence must never cross a session boundary.
            for p, span in zip(prompts, spans, strict=True):
                if i == 1:
                    for j, row in enumerate(p.rows, span.start):
                        seq = (*p.history, *row)
                        blocks[j], p.window = self.ple(
                            blocks[j], np.array([seq], np.int64), p.window
                        )
                        p.history = seq[-2:]
                blocks[span], p.layers[i] = layer.attend_chunks(blocks[span], p.layers[i])
            # All routes for this layer are now known. Read each missing expert once.
            blocks = layer.experts(blocks)
        # A subsequent span can immediately reuse the same cache slots.
        mx.eval(blocks)
        if hidden is not None:
            hidden.extend(blocks)
        scores = []
        for p, span in zip(prompts, spans, strict=True):
            if not p.last:
                scores.append(None)
                continue
            x = blocks[span.stop - 1]
            mixed = self.final(x[:, -1:] if self.stable else x)
            scores.append(self.head(mixed[:, -1:])[0, 0])
        return scores

    def forward(
        self, tokens, *, state=None, trace=None, routes=None, cache_only=False, hidden=None
    ):
        if state is None:
            if cache_only:
                raise ValueError("Cache-only prefill requires a session")
            with self.create_kv_cache() as temporary:
                scores = self.forward(
                    tokens, state=temporary, trace=trace, routes=routes, hidden=hidden
                )
                temporary.evaluate(scores)
                return scores
        result = self.forward_batch(
            [tokens], [state], trace=trace, routes=routes, cache_only=cache_only, hidden=hidden
        )
        return None if cache_only else result[0]

    def forward_batch(
        self, tokens, states, *, trace=None, routes=None, cache_only=False, hidden=None
    ):
        if not tokens or len(tokens) != len(states) or not tokens[0]:
            raise ValueError("Expected one non-empty token row per session")
        if len(set(states)) != len(states):
            raise ValueError("Cannot advance the same session twice in a batch")
        length = len(tokens[0])
        for row, state in zip(tokens, states, strict=True):
            state.check(self._owner, length)
            if len(row) != length or bool(state.length) != bool(states[0].length):
                raise ValueError("Group Qwen4 rows by input length and initial or active state")
            if any(type(t) is not int or not 0 <= t < self.shape.vocab for t in row):
                raise ValueError("Token outside vocabulary")

        past = [state.current for state in states]
        ragged = len({s.length for s in past}) > 1
        history = np.asarray(
            [(*s.history, *row) for s, row in zip(past, tokens, strict=True)], dtype=np.int64
        )
        window = past[0].window
        if window is not None and len(past) > 1:
            window = mx.concatenate([s.window for s in past])
        x = mx.tile(self.embed.embed(mx.array(tokens, mx.int32)), (1, 1, self.shape.streams))
        layers = []
        for i, layer in enumerate(self.layers):
            if i == 1:
                x, window = self.ple(x, history, window)
            previous = [s.layers[i] for s in past]
            separate = ragged or (
                len(previous) > 1 and any(isinstance(s, DecodeState) for s in previous)
            )
            if not (separate and isinstance(layer.attention, QSA)):
                previous = _stack(previous)
            x, updated, ids = layer(x, previous)
            layers.append(updated)
            if trace is not None:
                trace.append(x)
            if routes is not None:
                routes.append(ids)

        if self.tier is not None:
            # The caller may retain lazy logits while starting a second request.
            mx.eval(x)
        scores = None
        if hidden is not None:
            hidden.append(x)
        if verifying.get() is not None:
            verifying.get().hidden = x
            scores = self.head(self.final(x))
        elif not cache_only:
            mixed = self.final(x[:, -1:] if self.stable else x)
            scores = self.head(mixed[:, -1:])[:, 0]
        # Don't expose a partially advanced state if a layer or the output head fails.
        updates = [
            Checkpoint(
                self._owner,
                last.length + length,
                tuple(history[j, -2:].tolist()),
                window if len(states) == 1 else window[j : j + 1],
                tuple(layers) if len(states) == 1 else tuple(_row(layer, j) for layer in layers),
            )
            for j, last in enumerate(past)
        ]
        for state, updated in zip(states, updates, strict=True):
            state.current = updated
        return scores
