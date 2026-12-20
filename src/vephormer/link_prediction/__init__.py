"""Link-prediction task pipeline for Vephormer.

Assembles three per-edge tokens ``(u, v, e_uv)`` from a graph and a batch
of candidate edges (`.tokenize`, backed by `.features`) and
trains/evaluates `vephormer.model.VephormerTransformer` under the
HeaRT protocol (`.data`, `.evaluate`, `.train`).
"""
