"""Exact finite checks of the paper's heuristic readouts, not training experiments.

Run with `python scripts/published/check_heuristic_identities.py`.
Degree histograms check every degree-weighted common-neighbor score at once,
including AA without approximating its logarithm. Matrix entries use fractions.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations

type Matrix = tuple[tuple[Fraction, ...], ...]
type Edge = tuple[int, int]


def walk_powers(n: int, edges: set[Edge]) -> tuple[Matrix, ...]:
    adjacency = tuple(
        tuple(int(tuple(sorted((u, v))) in edges) for v in range(n)) for u in range(n)
    )
    degrees = tuple(map(sum, adjacency))
    walk = tuple(
        tuple(Fraction(a, d) if d else Fraction(0) for a in row)
        for row, d in zip(adjacency, degrees, strict=True)
    )
    identity = tuple(tuple(Fraction(u == v) for v in range(n)) for u in range(n))
    powers = [identity, walk]
    for _ in range(2):
        powers.append(
            tuple(
                tuple(sum(powers[-1][u][w] * walk[w][v] for w in range(n)) for v in range(n))
                for u in range(n)
            )
        )
    return tuple(powers)


def neighbors(n: int, edges: set[Edge]) -> tuple[set[int], ...]:
    return tuple({v for v in range(n) if tuple(sorted((u, v))) in edges} for u in range(n))


def relative(
    powers: tuple[Matrix, ...], token: tuple[int, ...], query: Edge
) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        sorted(
            (
                tuple(
                    sum((power[w][t] for w in token), Fraction(0)) / len(token) for power in powers
                )
                for t in query
            ),
            reverse=True,
        )
    )


def degree_profile(
    powers: tuple[Matrix, ...], degrees: tuple[int, ...], token: tuple[int, ...], query: Edge
) -> Counter[int]:
    first, second = relative(powers, token, query)
    if len(token) == 1:
        if first[0] or second[0] or not first[1] or not second[1]:
            return Counter()
        return Counter({int(1 / first[1]): Fraction(1)})
    if (first[0], second[0]) != (Fraction(1, 2), Fraction(0)):
        return Counter()
    a, b = 2 * first[1], 2 * second[1]
    r = powers[1][token[0]][token[1]] / degrees[token[1]]
    common = (b - r / a) / a
    assert common in (0, 1)
    if common == 0:
        return Counter()
    assert (1 / a).denominator == 1
    return Counter({int(1 / a): common / 2})


def check_query(n: int, edges: set[Edge], powers: tuple[Matrix, ...], query: Edge) -> None:
    u, v = query
    adjacent = neighbors(n, edges)
    degrees = tuple(map(len, adjacent))
    common = adjacent[u] & adjacent[v]
    expected = Counter(degrees[c] for c in common)
    ra = sum((Fraction(1, degrees[c]) for c in common), Fraction(0))
    assert powers[2][u][v] / powers[1][u][v] == ra
    ball = (adjacent[u] | adjacent[v]) - {u, v}
    incident = sorted(e for e in edges if e != query and (u in e or v in e))
    induced = sorted(e for e in edges if e != query and set(e) <= ball | {u, v})
    for extent in (4, 8):
        context = incident if extent == 4 else [(w,) for w in sorted(ball)] + induced
        tokens = [query, (u,), (v,), *context]
        profile: Counter[int] = Counter()
        for token in context:
            if extent == 4 or len(token) == 1:
                profile.update(degree_profile(powers, degrees, token, query))
        assert profile == expected, (n, edges, query, extent, profile, expected)
        marker_count = sum(
            len(token) == 2
            and tuple(column[0] for column in relative(powers, token, query))
            == (Fraction(1, 2), Fraction(1, 2))
            for token in tokens
        )
        assert marker_count == 1
        marker_mean = Fraction(marker_count, len(tokens))
        assert all(
            Fraction(count, len(tokens)) / marker_mean == count for count in expected.values()
        )
        assert all(
            relative(powers, token, query) == relative(powers, token, (v, u)) for token in tokens
        )
    absent = edges - {query}
    assert absent | {query} == edges
    absent_adjacent = neighbors(n, absent)
    assert common == absent_adjacent[u] & absent_adjacent[v]
    assert (degrees[u] - 1, degrees[v] - 1) == (len(absent_adjacent[u]), len(absent_adjacent[v]))
    for t in query:
        first, second = relative(powers, (t,), query)
        assert first[0] == 1 and second[0] == 0
        assert 1 / second[1] == degrees[t]


def check_exhaustive() -> int:
    checked = 0
    for n in range(2, 6):
        possible = tuple(combinations(range(n), 2))
        for mask in range(1 << len(possible)):
            edges = {edge for bit, edge in enumerate(possible) if mask & (1 << bit)}
            if not edges:
                continue
            powers = walk_powers(n, edges)
            for query in sorted(edges):
                check_query(n, edges, powers, query)
                checked += 1
    return checked


def check_separation() -> None:
    components: list[set[Edge]] = []
    for j, expected in ((3, Fraction(17, 256)), (4, Fraction(13, 256))):
        edges = {tuple(sorted((i, (i + 1) % 8))) for i in range(8)} | {(0, 8), (j, 8), (0, j)}
        components.append(edges - {(0, j)})
        powers = walk_powers(9, edges)
        check_query(9, edges, powers, (0, j))
        adjacent = neighbors(9, edges)
        assert adjacent[0] & adjacent[j] == {8}
        assert len(adjacent[0]) == len(adjacent[j]) == 4
        assert powers[1][0][j] / 4 == Fraction(1, 16)
        assert powers[2][0][j] / 4 == Fraction(1, 32)
        assert powers[3][0][j] / 4 == expected
    union = components[0] | {(u + 9, v + 9) for u, v in components[1]}
    for query, expected in (((0, 3), Fraction(17, 256)), ((9, 13), Fraction(13, 256))):
        powers = walk_powers(18, union | {query})
        check_query(18, union | {query}, powers, query)
        assert powers[3][query[0]][query[1]] / 4 == expected
    print("Strict separation: r_3(e_uv) = 17/256 versus 13/256; gap = 1/64, also within one graph.")


if __name__ == "__main__":
    count = check_exhaustive()
    print(
        f"Passed {count} forced-present graph/query cases through five vertices, covering {2 * count} original query-edge states."
    )
    check_separation()
