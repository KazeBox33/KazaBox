"""Per-step positions and logical-to-physical mappings. No allocation policy here."""

from itertools import accumulate

import mlx.core as mx


class AttentionMetadata:
    def __init__(self, slots, counts, *, packed=False):
        # Snapshot cursors before any layer writes. An idle slot has no valid KV.
        self.starts = tuple(s.length if s else 0 for s in slots)
        self.query_lens = tuple(n if s else 0 for s, n in zip(slots, counts, strict=True))
        self.ends = tuple(a + n for a, n in zip(self.starts, self.query_lens, strict=True))
        self.context_lens = mx.array(self.ends, mx.int32)
        self.tables = {}
        if packed:
            bounds = tuple(accumulate(self.query_lens, initial=0))
            self.spans = [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
            self.last = mx.array([b - 1 for b in bounds[1:]], mx.int32)
            self.offsets = mx.array(
                [p for a, b in zip(self.starts, self.ends, strict=True) for p in range(a, b)],
                mx.int32,
            )
            # Packed projections still dispatch one attention per sequence.
            self.row_lens = [mx.array([end], mx.int32) for end in self.ends]
        else:
            self.offsets = mx.array(self.starts, mx.int32)
            self.row_lens = [self.context_lens]

    def block_table(self, rows):
        # Bind physical IDs *after* reserve_tail. Layer pools may have different IDs.
        rows = tuple(map(tuple, rows))
        if rows not in self.tables:
            width = max(map(len, rows))
            table = [row + (-1,) * (width - len(row)) for row in rows]
            self.tables[rows] = mx.array(table, mx.int32)
        return self.tables[rows]

    def single(self, layer, slot, mask):
        if layer.offset != self.ends[slot]:
            raise ValueError("KV write did not match the planned context length")
        table = self.block_table([layer.page_ids])
        return layer.pool.metadata(table, self.row_lens[slot], mask)
