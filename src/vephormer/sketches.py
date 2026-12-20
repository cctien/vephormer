r"""BUDDY's subgraph sketches (Chamberlain et al. 2023): every vertex's MinHash and HyperLogLog
registers over its closed $k$-hop neighbourhood, and from them the estimated number of vertices
at each pair of distances from a query's two endpoints.

The registers are a deterministic function of the vertex count and the graph, as the reference's
are (``hashing.ElphHashes``): each vertex $i$ is hashed by pandas' ``hash_array`` of $i + 1$, the
MinHash permutations $(a_j, b_j)$ are drawn from ``numpy``'s ``RandomState(1)`` once, and no draw
depends on a run's seed.
Every float is float32, as the reference's are.
"""

from dataclasses import dataclass
from typing import Literal, final

import numpy as np
import torch
from jaxtyping import Float, Int, Int8, Int64
from torch import Tensor

MERSENNE_PRIME = (1 << 61) - 1
MAX_MINHASH = (1 << 32) - 1
MINHASH_SEED = 1
"""The ``RandomState`` seed the reference draws its permutations under."""

HLL_P = 8
"""The HyperLogLog precision every reference command runs at, $m = 2^p = 256$ registers."""

HashHops = Literal[1, 2, 3]

_ROW_CHUNK = 1 << 16
_ENTRY_CHUNK = 1 << 20
"""Rows of the permutation product and entries of a propagation computed at once, which bound
the host and device memory a pass takes on the OGB graphs."""


def vertex_hashes(count: int) -> np.ndarray:
    """pandas' ``hash_array`` of the integers $1, \\dots, n$, a splitmix64 finalizer over their
    unsigned 64-bit view; the reference hashes $i + 1$, since the hash maps 0 to 0."""
    with np.errstate(over="ignore"):
        values = np.arange(1, count + 1, dtype=np.int64).view(np.uint64).copy()
        values ^= values >> np.uint64(30)
        values *= np.uint64(0xBF58476D1CE4E5B9)
        values ^= values >> np.uint64(27)
        values *= np.uint64(0x94D049BB133111EB)
        values ^= values >> np.uint64(31)
    return values


def minhash_permutations(num_perm: int) -> tuple[np.ndarray, np.ndarray]:
    """The reference's ``_init_permutations``: ``num_perm`` pairs $(a, b)$, $a \\in [1, p)$ and
    $b \\in [0, p)$ for the Mersenne prime $p = 2^{61} - 1$, drawn in turn from
    ``RandomState(1)``."""
    generator = np.random.RandomState(MINHASH_SEED)
    prime = np.uint64(MERSENNE_PRIME)
    pairs = np.array(
        [
            (
                generator.randint(1, prime, dtype=np.uint64),
                generator.randint(0, prime, dtype=np.uint64),
            )
            for _ in range(num_perm)
        ],
        dtype=np.uint64,
    ).T
    return pairs[0], pairs[1]


def initial_minhash(count: int, num_perm: int) -> Int64[Tensor, "N P"]:
    r"""Each vertex's own MinHash, $((a_j h_i + b_j) \bmod p) \wedge (2^{32} - 1)$ with the
    product taken modulo $2^{64}$, as the reference's unsigned arithmetic wraps."""
    a, b = minhash_permutations(num_perm)
    hashes = vertex_hashes(count)
    out = np.empty((count, num_perm), dtype=np.int64)
    with np.errstate(over="ignore"):
        for start in range(0, count, _ROW_CHUNK):
            rows = hashes[start : start + _ROW_CHUNK, None]
            permuted = (a * rows + b) % np.uint64(MERSENNE_PRIME)
            out[start : start + _ROW_CHUNK] = np.bitwise_and(permuted, np.uint64(MAX_MINHASH))
    return torch.from_numpy(out)


def initial_hll(count: int) -> Int8[Tensor, "N M"]:
    """Each vertex's own HyperLogLog registers: the hash's low $p$ bits pick the register, which
    holds the rank of the rest, $64 - p - \\lceil \\log_2(\\text{rest} + 1) \\rceil + 1$,
    the logarithm in float64 as the reference takes it.

    Raises:
        ValueError: a rank of zero or less, which the reference refuses as an overflow.
    """
    m = 1 << HLL_P
    hashes = vertex_hashes(count)
    index = (hashes & np.uint64(m - 1)).astype(np.int64)
    rest = hashes >> np.uint64(HLL_P)
    rank = (64 - HLL_P) - np.ceil(np.log2(rest + np.uint64(1))).astype(np.int64) + 1
    if count and rank.min() <= 0:
        raise ValueError(f"Hash value overflow, maximum size is {64 - HLL_P} bits")
    registers = np.zeros((count, m), dtype=np.int8)
    registers[np.arange(count), index] = rank.astype(np.int8)
    return torch.from_numpy(registers)


def closed_neighbourhood_reduce(
    table: Int[Tensor, "N D"],
    crow: Int[Tensor, " N1"],
    col: Int[Tensor, " nnz"],
    reduce: Literal["amin", "amax"],
) -> Int[Tensor, "N D"]:
    """Each vertex's elementwise minimum or maximum over itself and its neighbours: the
    reference's max propagation over the graph with a self-loop at every vertex (``MinhashPropagation``
    of the negated table, ``HllPropagation``), in chunks of entries."""
    n = crow.numel() - 1
    rows = torch.repeat_interleave(
        torch.arange(n, device=col.device), crow.diff(), output_size=col.numel()
    )
    out = table.clone()
    for start in range(0, col.numel(), _ENTRY_CHUNK):
        target = rows[start : start + _ENTRY_CHUNK]
        source = table[col[start : start + _ENTRY_CHUNK].long()]
        out.scatter_reduce_(
            0, target.unsqueeze(-1).expand_as(source), source, reduce, include_self=True
        )
    return out


def _hll_alpha() -> float:
    return 0.7213 / (1.0 + 1.079 / (1 << HLL_P))


def hll_count(registers: Int8[Tensor, "B M"]) -> Float[Tensor, " B"]:
    """The HyperLogLog++ cardinality of each row of registers, as the reference's ``hll_count``:
    linear counting where a register is empty and its estimate under the threshold, else the raw
    estimate less the bias interpolated from its six nearest tabulated raw estimates where it is
    at most $5m$; float32 throughout."""
    m = 1 << HLL_P
    device = registers.device
    retval = torch.ones(registers.shape[0], device=device) * _THRESHOLD_P8 + 1
    num_zero = m - torch.count_nonzero(registers, dim=1)
    empty = num_zero > 0
    retval[empty] = m * torch.log(m / num_zero[empty])
    estimate_rows = retval > _THRESHOLD_P8
    estimate = (_hll_alpha() * m**2) / torch.sum(2.0 ** (-registers[estimate_rows]), dim=1)
    raw = torch.tensor(_RAW_ESTIMATE_P8, dtype=torch.float32, device=device)
    bias = torch.tensor(_BIAS_P8, dtype=torch.float32, device=device)
    small = estimate <= 5 * m
    nearest = torch.argsort((estimate.unsqueeze(-1) - raw) ** 2)[:, :6]
    estimate[small] = estimate[small] - torch.mean(bias[nearest], dim=1)[small]
    retval[estimate_rows] = estimate
    return retval


@final
@dataclass(frozen=True)
class SketchTables:
    """Every vertex's registers at each distance $0, \\dots, K$ and its cardinality estimate at
    each distance $1, \\dots, K$, the reference's ``build_hash_tables``."""

    minhash: tuple[Int64[Tensor, "N P"], ...]
    hll: tuple[Int8[Tensor, "N M"], ...]
    cards: Float[Tensor, "N K"]


def build_sketch_tables(
    crow: Int[Tensor, " N1"], col: Int[Tensor, " nnz"], hops: int, num_perm: int
) -> SketchTables:
    """The tables of a symmetric graph with no self-loop, on its device."""
    n = crow.numel() - 1
    minhash = [initial_minhash(n, num_perm).to(col.device)]
    hll = [initial_hll(n).to(col.device)]
    cards = torch.zeros((n, hops), device=col.device)
    for k in range(1, hops + 1):
        hll.append(closed_neighbourhood_reduce(hll[-1], crow, col, "amax"))
        minhash.append(closed_neighbourhood_reduce(minhash[-1], crow, col, "amin"))
        cards[:, k - 1] = hll_count(hll[-1])
    return SketchTables(tuple(minhash), tuple(hll), cards)


def _intersections(
    edges: Int[Tensor, "B 2"], tables: SketchTables, hops: int
) -> dict[tuple[int, int], Float[Tensor, " B"]]:
    """$|N_{k_1}(u) \\cap N_{k_2}(v)|$ estimated as the MinHash Jaccard times the union's
    HyperLogLog count, for every $1 \\le k_1, k_2 \\le K$."""
    u, v = edges[:, 0], edges[:, 1]
    num_perm = tables.minhash[0].size(1)
    out = {}
    for k1 in range(1, hops + 1):
        for k2 in range(1, hops + 1):
            jaccard = (
                torch.count_nonzero(tables.minhash[k1][u] == tables.minhash[k2][v], dim=-1)
                / num_perm
            )
            union = hll_count(torch.maximum(tables.hll[k1][u], tables.hll[k2][v]))
            out[(k1, k2)] = jaccard * union
    return out


def subgraph_features(
    edges: Int[Tensor, "B 2"],
    tables: SketchTables,
    hops: HashHops,
    use_zero_one: bool,
    floor: bool,
) -> Float[Tensor, "B F"]:
    r"""The reference's ``get_subgraph_features``: $K(K + 2)$ estimated counts of the vertices at
    distance $(d_u, d_v)$ from the endpoints, every $(i, j)$ with $1 \le i, j \le K$ first, then
    $(0, j)$ and $(j, 0)$ for $j \le K$, in the reference's order and by its own differences of
    intersections and cardinalities (two hops subtract the $(1, 1)$ count twice from $(2, 0)$, as
    the reference does).
    Without ``use_zero_one`` the $(0, 1)$ and $(1, 0)$ counts are zero, and at three hops the
    $(0, 2)$ and $(2, 0)$ counts too; under ``floor`` a negative count is zero."""
    i = _intersections(edges, tables, hops)
    cards1, cards2 = tables.cards[edges[:, 0]], tables.cards[edges[:, 1]]
    f = torch.zeros((edges.size(0), hops * (hops + 2)), dtype=torch.float32, device=edges.device)
    f[:, 0] = i[(1, 1)]
    if hops == 1:
        f[:, 1] = cards2[:, 0] - f[:, 0]
        f[:, 2] = cards1[:, 0] - f[:, 0]
    if hops == 2:
        f[:, 1] = i[(2, 1)] - f[:, 0]
        f[:, 2] = i[(1, 2)] - f[:, 0]
        f[:, 3] = i[(2, 2)] - f[:, 0] - f[:, 1] - f[:, 2]
        f[:, 4] = cards2[:, 0] - torch.sum(f[:, 0:2], dim=1)
        f[:, 5] = cards1[:, 0] - f[:, 0] - f[:, 2]
        f[:, 6] = cards2[:, 1] - torch.sum(f[:, 0:5], dim=1)
        f[:, 7] = cards1[:, 1] - f[:, 0] - torch.sum(f[:, 0:4], dim=1) - f[:, 5]
    if hops == 3:
        f[:, 1] = i[(2, 1)] - f[:, 0]
        f[:, 2] = i[(1, 2)] - f[:, 0]
        f[:, 3] = i[(2, 2)] - f[:, 0] - f[:, 1] - f[:, 2]
        f[:, 4] = i[(3, 1)] - f[:, 0] - f[:, 1]
        f[:, 5] = i[(1, 3)] - f[:, 0] - f[:, 2]
        f[:, 6] = i[(3, 2)] - torch.sum(f[:, 0:4], dim=1) - f[:, 4]
        f[:, 7] = i[(2, 3)] - torch.sum(f[:, 0:4], dim=1) - f[:, 5]
        f[:, 8] = i[(3, 3)] - torch.sum(f[:, 0:8], dim=1)
        f[:, 9] = cards2[:, 0] - f[:, 0] - f[:, 1] - f[:, 4]
        f[:, 10] = cards1[:, 0] - f[:, 0] - f[:, 2] - f[:, 5]
        f[:, 11] = cards2[:, 1] - torch.sum(f[:, 0:5], dim=1) - f[:, 6] - f[:, 9]
        f[:, 12] = cards1[:, 1] - torch.sum(f[:, 0:5], dim=1) - f[:, 7] - f[:, 10]
        f[:, 13] = cards2[:, 2] - torch.sum(f[:, 0:9], dim=1) - f[:, 9] - f[:, 11]
        f[:, 14] = cards1[:, 2] - torch.sum(f[:, 0:9], dim=1) - f[:, 10] - f[:, 12]
    if not use_zero_one and hops > 1:
        f[:, 4] = 0
        f[:, 5] = 0
    if not use_zero_one and hops == 3:
        f[:, 11] = 0
        f[:, 12] = 0
    if floor:
        f[f < 0] = 0
    return f


def feature_count(hops: int) -> int:
    """The counts `subgraph_features` returns at ``hops``."""
    return hops * (hops + 2)


_THRESHOLD_P8 = 220
"""datasketch's ``hyperloglog_const._thresholds`` at $p = 8$: linear counting is kept up to it."""

_RAW_ESTIMATE_P8 = (
    184.2152,
    187.2454,
    190.2096,
    193.6652,
    196.6312,
    199.6822,
    203.249,
    206.3296,
    210.0038,
    213.2074,
    216.4612,
    220.27,
    223.5178,
    227.4412,
    230.8032,
    234.1634,
    238.1688,
    241.6074,
    245.6946,
    249.2664,
    252.8228,
    257.0432,
    260.6824,
    264.9464,
    268.6268,
    272.2626,
    276.8376,
    280.4034,
    284.8956,
    288.8522,
    292.7638,
    297.3552,
    301.3556,
    305.7526,
    309.9292,
    313.8954,
    318.8198,
    322.7668,
    327.298,
    331.6688,
    335.9466,
    340.9746,
    345.1672,
    349.3474,
    354.3028,
    358.8912,
    364.114,
    368.4646,
    372.9744,
    378.4092,
    382.6022,
    387.843,
    392.5684,
    397.1652,
    402.5426,
    407.4152,
    412.5388,
    417.3592,
    422.1366,
    427.486,
    432.3918,
    437.5076,
    442.509,
    447.3834,
    453.3498,
    458.0668,
    463.7346,
    469.1228,
    473.4528,
    479.7,
    484.644,
    491.0518,
    495.5774,
    500.9068,
    506.432,
    512.1666,
    517.434,
    522.6644,
    527.4894,
    533.6312,
    538.3804,
    544.292,
    550.5496,
    556.0234,
    562.8206,
    566.6146,
    572.4188,
    579.117,
    583.6762,
    590.6576,
    595.7864,
    601.509,
    607.5334,
    612.9204,
    619.772,
    624.2924,
    630.8654,
    636.1836,
    642.745,
    649.1316,
    655.0386,
    660.0136,
    666.6342,
    671.6196,
    678.1866,
    684.4282,
    689.3324,
    695.4794,
    702.5038,
    708.129,
    713.528,
    720.3204,
    726.463,
    732.7928,
    739.123,
    744.7418,
    751.2192,
    756.5102,
    762.6066,
    769.0184,
    775.2224,
    781.4014,
    787.7618,
    794.1436,
    798.6506,
    805.6378,
    811.766,
    819.7514,
    824.5776,
    828.7322,
    837.8048,
    843.6302,
    849.9336,
    854.4798,
    861.3388,
    867.9894,
    873.8196,
    880.3136,
    886.2308,
    892.4588,
    899.0816,
    905.4076,
    912.0064,
    917.3878,
    923.619,
    929.998,
    937.3482,
    943.9506,
    947.991,
    955.1144,
    962.203,
    968.8222,
    975.7324,
    981.7826,
    988.7666,
    994.2648,
    1000.3128,
    1007.4082,
    1013.7536,
    1020.3376,
    1026.7156,
    1031.7478,
    1037.4292,
    1045.393,
    1051.2278,
    1058.3434,
    1062.8726,
    1071.884,
    1076.806,
    1082.9176,
    1089.1678,
    1095.5032,
    1102.525,
    1107.2264,
    1115.315,
    1120.93,
    1127.252,
    1134.1496,
    1139.0408,
    1147.5448,
    1153.3296,
    1158.1974,
    1166.5262,
    1174.3328,
    1175.657,
    1184.4222,
    1190.9172,
    1197.1292,
    1204.4606,
    1210.4578,
    1218.8728,
    1225.3336,
    1226.6592,
    1236.5768,
    1241.363,
    1249.4074,
    1254.6566,
    1260.8014,
    1266.5454,
    1274.5192,
)
"""datasketch's ``hyperloglog_const._raw_estimate`` at $p = 8$, the raw estimates the bias is tabulated at."""

_BIAS_P8 = (
    183.2152,
    180.2454,
    177.2096,
    173.6652,
    170.6312,
    167.6822,
    164.249,
    161.3296,
    158.0038,
    155.2074,
    152.4612,
    149.27,
    146.5178,
    143.4412,
    140.8032,
    138.1634,
    135.1688,
    132.6074,
    129.6946,
    127.2664,
    124.8228,
    122.0432,
    119.6824,
    116.9464,
    114.6268,
    112.2626,
    109.8376,
    107.4034,
    104.8956,
    102.8522,
    100.7638,
    98.3552,
    96.3556,
    93.7526,
    91.9292,
    89.8954,
    87.8198,
    85.7668,
    83.298,
    81.6688,
    79.9466,
    77.9746,
    76.1672,
    74.3474,
    72.3028,
    70.8912,
    69.114,
    67.4646,
    65.9744,
    64.4092,
    62.6022,
    60.843,
    59.5684,
    58.1652,
    56.5426,
    55.4152,
    53.5388,
    52.3592,
    51.1366,
    49.486,
    48.3918,
    46.5076,
    45.509,
    44.3834,
    43.3498,
    42.0668,
    40.7346,
    40.1228,
    38.4528,
    37.7,
    36.644,
    36.0518,
    34.5774,
    33.9068,
    32.432,
    32.1666,
    30.434,
    29.6644,
    28.4894,
    27.6312,
    26.3804,
    26.292,
    25.5496000000001,
    25.0234,
    24.8206,
    22.6146,
    22.4188,
    22.117,
    20.6762,
    20.6576,
    19.7864,
    19.509,
    18.5334,
    17.9204,
    17.772,
    16.2924,
    16.8654,
    15.1836,
    15.745,
    15.1316,
    15.0386,
    14.0136,
    13.6342,
    12.6196,
    12.1866,
    12.4281999999999,
    11.3324,
    10.4794000000001,
    11.5038,
    10.129,
    9.52800000000002,
    10.3203999999999,
    9.46299999999997,
    9.79280000000006,
    9.12300000000005,
    8.74180000000001,
    9.2192,
    7.51020000000005,
    7.60659999999996,
    7.01840000000004,
    7.22239999999999,
    7.40139999999997,
    6.76179999999999,
    7.14359999999999,
    5.65060000000005,
    5.63779999999997,
    5.76599999999996,
    6.75139999999999,
    5.57759999999996,
    3.73220000000003,
    5.8048,
    5.63019999999995,
    4.93359999999996,
    3.47979999999995,
    4.33879999999999,
    3.98940000000005,
    3.81960000000004,
    3.31359999999995,
    3.23080000000004,
    3.4588,
    3.08159999999998,
    3.4076,
    3.00639999999999,
    2.38779999999997,
    2.61900000000003,
    1.99800000000005,
    3.34820000000002,
    2.95060000000001,
    0.990999999999985,
    2.11440000000005,
    2.20299999999997,
    2.82219999999995,
    2.73239999999998,
    2.7826,
    3.76660000000004,
    2.26480000000004,
    2.31280000000004,
    2.40819999999997,
    2.75360000000001,
    3.33759999999995,
    2.71559999999999,
    1.7478000000001,
    1.42920000000004,
    2.39300000000003,
    2.22779999999989,
    2.34339999999997,
    0.87259999999992,
    3.88400000000001,
    1.80600000000004,
    1.91759999999999,
    1.16779999999994,
    1.50320000000011,
    2.52500000000009,
    0.226400000000012,
    2.31500000000005,
    0.930000000000064,
    1.25199999999995,
    2.14959999999996,
    0.0407999999999902,
    2.5447999999999,
    1.32960000000003,
    0.197400000000016,
    2.52620000000002,
    3.33279999999991,
    -1.34300000000007,
    0.422199999999975,
    0.917200000000093,
    1.12920000000008,
    1.46060000000011,
    1.45779999999991,
    2.8728000000001,
    3.33359999999993,
    -1.34079999999994,
    1.57680000000005,
    0.363000000000056,
    1.40740000000005,
    0.656600000000026,
    0.801400000000058,
    -0.454600000000028,
    1.51919999999996,
)
"""datasketch's ``hyperloglog_const._bias`` at $p = 8$, the bias at each tabulated raw estimate."""
