"""CPU hash and row layout for the Qwen4 phrase tables."""

import numpy as np


def row_ids(history, boundary, multipliers, sizes, offsets):
    """[batch, past two + new tokens] -> [batch, new tokens, 2 n-grams, 8 heads]."""
    older, prev, now = history[:, :-2], history[:, 1:-1], history[:, 2:]
    older = np.where(prev == boundary, boundary, older)
    a, b, c = multipliers
    pair = (now * a) ^ (prev * b)
    triple = pair ^ (older * c)
    hashes = np.stack((pair, triple), axis=-1)
    return hashes[..., None] % sizes + offsets


class HeadLayout:
    # The fixed Qwen4 hash parameters and first sixteen primes above 10,000,000.
    multipliers = (23703573157769, 20109073645365, 8052911324071)
    sizes = np.array(
        [
            10000019,
            10000079,
            10000103,
            10000121,
            10000139,
            10000141,
            10000169,
            10000189,
            10000223,
            10000229,
            10000247,
            10000253,
            10000261,
            10000271,
            10000303,
            10000339,
        ],
        dtype=np.int64,
    ).reshape(2, 8)
