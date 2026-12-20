"""Vephormer — Vertex-Edge Graph Transformer.

A pre-norm transformer over Levi-graph tokens (vertices and
edges), each carrying structural / positional features. The model core
(`vephormer.model`, `vephormer.transformer`,
`vephormer.attributes`) is task-agnostic; task pipelines live in
sub-packages such as `vephormer.link_prediction`.
"""
