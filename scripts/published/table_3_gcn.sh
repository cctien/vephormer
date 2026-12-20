#!/usr/bin/env bash
# The GCN of Table 3 and of Table 5, which adds its encodings read on the given graph:
# seeds 0 to 4 on the Planetoid graphs and ogbl-collab, seeds 0 and 1 on ogbl-ppa, one GPU a run.
set -euo pipefail
cd "$(dirname "$0")/../.."
configs=configs/published/table_3
situations=(gcn_no_rwpe gcn_editable_rwpe gcn_rwpe_read_on_g)

for seed in 0 1 2 3 4; do
  for graph in cora citeseer pubmed ogbl-collab; do
    for situation in "${situations[@]}"; do
      uv run train-link --config "$configs/${graph}_$situation.yaml" "train.seed=$seed"
    done
  done
done

for seed in 0 1; do
  for situation in "${situations[@]}"; do
    uv run train-link --config "$configs/ogbl-ppa_$situation.yaml" "train.seed=$seed"
  done
done
