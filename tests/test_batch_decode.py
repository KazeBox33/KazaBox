import random

import mlx.core as mx
import pytest

from kazebox.extensions import prefill

pytestmark = pytest.mark.skipif(not prefill.SUPPORTED, reason="Requires M5 Metal extension")


@pytest.mark.parametrize(
    "lengths",
    [
        [1, 31, 32, 33, 0, 127, 128, 129],
        [63, 64, 65, 0, 511, 512, 513, 640],
        [1, 31, 32, 33, 0, 127, 128, 129, 511, 512, 2049],
    ],
)
def test_scatter_and_grouped_decode_on_scrambled_pages(lengths):
    b = len(lengths)
    heads, dim = 2, 128
    width = (max(lengths) + 127) // 128
    pages = list(range(sum((n + 127) // 128 for n in lengths)))
    random.Random(5).shuffle(pages)
    table = [[-1] * width for _ in lengths]
    mx.random.seed(4)
    q = mx.random.normal((b, 1, heads * 4, dim)).astype(mx.bfloat16)
    k, v = [mx.random.normal((b, 1, heads, dim)).astype(mx.bfloat16) for _ in range(2)]
    keys, values = [
        mx.full((len(pages), heads, 128, dim), float("nan"), mx.bfloat16) for _ in range(2)
    ]
    expected = []
    for i, length in enumerate(lengths):
        if not length:
            expected.append(mx.zeros_like(q[i]))
            continue
        history = []
        for pool, new in ((keys, k), (values, v)):
            data = mx.random.normal((heads, length, dim)).astype(mx.bfloat16)
            data[:, -1] = new[i, 0]
            for j, start in enumerate(range(0, length, 128)):
                if table[i][j] == -1:
                    table[i][j] = pages.pop()
                count = min(128, length - 1 - start)
                if count:
                    pool[table[i][j], :, :count] = data[:, start : start + count]
            history.append(mx.repeat(data.astype(mx.float32), 4, axis=0))
        kh, vh = history
        scores = q[i].swapaxes(0, 1).astype(mx.float32) @ kh.swapaxes(1, 2)
        expected.append((mx.softmax(scores / dim**0.5, axis=-1) @ vh).swapaxes(0, 1))

    out, keys, values = prefill.decode(q, k, v, keys, values, mx.array(table), mx.array(lengths))
    mx.eval(out, keys, values)
    assert mx.allclose(out, mx.stack(expected), atol=0.001, rtol=0.005).item()
    for i, length in enumerate(lengths):
        if length:
            page, pos = divmod(length - 1, 128)
            for pool, new in ((keys, k), (values, v)):
                assert mx.array_equal(pool[table[i][page], :, pos], new[i, 0]).item()
                assert mx.isnan(pool[table[i][page], :, pos + 1 :]).all().item()
