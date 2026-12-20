"""Common neighbor computation using native PyTorch sparse operations.

For each edge (u, v) in target_edges, computes the set of common neighbors
N(u) ∩ N(v) and returns a sparse (num_edges, num_nodes) matrix.
"""

import torch
from jaxtyping import Int
from torch import Tensor

from vephormer.link_prediction.sparse.csr import expand_csr_rows


def _expand_neighbors(
    adj_csr: Tensor,
    nodes: Int[Tensor, " B"],
) -> tuple[Int[Tensor, " total"], Int[Tensor, " total"]]:
    """Expand CSR neighbor lists for a batch of nodes.

    Returns (edge_indices, neighbor_nodes) where edge_indices[i] is the
    index into `nodes` and neighbor_nodes[i] is the neighbor.
    """
    edge_idx, flat_idx = expand_csr_rows(adj_csr.crow_indices(), nodes)
    return edge_idx, adj_csr.col_indices()[flat_idx]


def adjoverlap(
    adj_csr: Tensor,
    target_edges: Int[Tensor, "2 B"],
) -> Tensor:
    """Compute common neighbors for target edges.

    For each edge (u, v) in target_edges, finds N(u) ∩ N(v) and returns
    a sparse (B, N) matrix where entry (i, j) = 1 if node j is a common
    neighbor of target_edges[0, i] and target_edges[1, i].
    """
    src, dst = target_edges[0], target_edges[1]
    num_edges = src.size(0)
    num_nodes = adj_csr.size(1)
    device = adj_csr.device

    src_edge_idx, src_neighbors = _expand_neighbors(adj_csr, src)
    dst_edge_idx, dst_neighbors = _expand_neighbors(adj_csr, dst)

    if src_neighbors.numel() == 0 or dst_neighbors.numel() == 0:
        # Empty sparse tensor is trivially coalesced.
        return torch.sparse_coo_tensor(
            torch.zeros(2, 0, dtype=torch.long, device=device),
            torch.zeros(0, device=device),
            (num_edges, num_nodes),
            is_coalesced=True,
        )

    # Pack (edge_idx, neighbor) into int64 keys for intersection
    keys_src = src_edge_idx.long() * num_nodes + src_neighbors.long()
    keys_dst = dst_edge_idx.long() * num_nodes + dst_neighbors.long()

    keys_src_sorted = torch.sort(keys_src).values
    keys_dst_sorted = torch.sort(keys_dst).values

    # Bisect the shorter array into the longer: the cost is one binary search per
    # probe, so probing from the smaller side is the cheaper orientation. Which
    # side that is decides the operands, not the arithmetic, which is written once.
    src_shorter = keys_src_sorted.numel() <= keys_dst_sorted.numel()
    probe, table = (
        (keys_src_sorted, keys_dst_sorted) if src_shorter else (keys_dst_sorted, keys_src_sorted)
    )
    pos = torch.searchsorted(table, probe).clamp(max=table.size(0) - 1)
    matched_keys = probe[table[pos] == probe]

    # Unpack matched keys back to (edge_idx, neighbor).
    # matched_keys is a boolean-masked subset of the already-sorted keys
    # array, so (edge_idx, neighbor) pairs are lex-sorted by (edge, nbr)
    # -- exactly PyTorch's COO layout convention. And each packed key is
    # unique by construction (one key per (edge, nbr)), so values are
    # unique too. Both properties together mean the tensor is coalesced
    # without needing to run coalesce()'s verification kernel.
    cn_edge_idx = torch.div(matched_keys, num_nodes, rounding_mode="floor")
    cn_neighbor = matched_keys % num_nodes
    return torch.sparse_coo_tensor(
        torch.stack([cn_edge_idx, cn_neighbor]),
        torch.ones(cn_edge_idx.size(0), device=device),
        (num_edges, num_nodes),
        is_coalesced=True,
    )
