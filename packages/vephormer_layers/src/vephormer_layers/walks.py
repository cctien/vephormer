r"""Non-backtracking walk sequences over a batch of dense token adjacencies."""

import torch
from jaxtyping import Float
from torch import Tensor


def nonbacktracking_count_stack(
    adjacency: Float[Tensor, "B T T"],
    depth: int,
) -> Float[Tensor, "B K_plus_1 T T"]:
    r"""Non-backtracking count matrices $A_k^{\mathrm{nb}}$, indexed by walk length.

    $A_0^{\mathrm{nb}} = I$, $A_1^{\mathrm{nb}} = A$, $A_2^{\mathrm{nb}} = A^2 - D$ and
    $A_{k+1}^{\mathrm{nb}} = A A_k^{\mathrm{nb}} - (D - I) A_{k-1}^{\mathrm{nb}}$.

    The recursion needs a simple relation: a symmetric 0/1 adjacency with no
    self-loop. A padded or isolated token has a zero row, so every plane past
    the identity is zero on it.
    """
    batch, width, _ = adjacency.shape
    identity = torch.eye(width, device=adjacency.device, dtype=adjacency.dtype).expand(
        batch, width, width
    )
    if depth == 0:
        return identity[:, None]
    if depth == 1:
        return torch.stack((identity, adjacency), dim=1)
    degree = adjacency.sum(-1)
    planes = [identity, adjacency, adjacency @ adjacency - torch.diag_embed(degree)]
    turns = (degree - 1.0)[..., None]
    for _ in range(depth - 2):
        planes.append(adjacency @ planes[-1] - turns * planes[-2])
    return torch.stack(planes[: depth + 1], dim=1)


def nonbacktracking_probability_stack(
    adjacency: Float[Tensor, "B T T"],
    depth: int,
    *,
    arc_capacity: int | None = None,
) -> Float[Tensor, "B K_plus_1 T T"]:
    r"""$P_0^{\mathrm{nb}}=I$, $P_k^{\mathrm{nb}}=D^{-1}O\widehat H^{k-1}E$.

    The adjacency is symmetric, binary and loop-free. Arc signals are summed
    at their tails; gathering at a head and subtracting the reverse arc
    applies Hashimoto without an arc-by-arc matrix. First departures divide
    by the token degree, subsequent steps by the head degree minus one.
    Leaves stop the walk and isolated tokens retain only their identity.

    Eager callers extract compact arcs with ``nonzero``. Compiled callers
    supply a static ``arc_capacity`` bounding directed edges per graph;
    top-k extraction pads this capacity with zero-weight arcs. The bound
    affects storage only and is checked before propagation. Working storage
    is proportional to the number of extracted arcs times the token width.
    """
    batch, width, _ = adjacency.shape
    identity = torch.eye(width, device=adjacency.device, dtype=adjacency.dtype)
    planes = [identity.expand(batch, width, width)]
    if depth == 0:
        return torch.stack(planes, dim=1)
    if arc_capacity is None:
        graph, tail, head = adjacency.nonzero(as_tuple=True)
        live = adjacency[graph, tail, head]
    else:
        values, indices = adjacency.flatten(1).topk(
            min(arc_capacity, width * width), dim=1, sorted=False
        )
        torch._assert_async(
            (values.sum(1) == adjacency.sum((1, 2))).all(),
            "arc_capacity must cover every directed edge in each graph",
        )
        graph = torch.arange(batch, device=adjacency.device)[:, None].expand_as(indices).flatten()
        tail, head = indices.flatten() // width, indices.flatten() % width
        live = values.flatten()
    tails = graph * width + tail
    heads = graph * width + head
    lookup = torch.zeros(batch * width * width, device=adjacency.device, dtype=torch.long)
    lookup[tails * width + head] = torch.arange(tail.numel(), device=adjacency.device)
    reverse = lookup[heads * width + tail]
    degree = adjacency.sum(-1).flatten()
    continuation = live / (degree[heads] - 1).clamp_min(1)
    continuation = continuation * (degree[heads] > 1)
    carried = identity[head] * live[:, None]
    for length in range(1, depth + 1):
        outgoing = adjacency.new_zeros(batch * width, width).index_add(0, tails, carried)
        planes.append((outgoing / degree.clamp_min(1)[:, None]).reshape(batch, width, width))
        if length < depth:
            carried = (outgoing[heads] - carried[reverse]) * continuation[:, None]
    return torch.stack(planes, dim=1)
