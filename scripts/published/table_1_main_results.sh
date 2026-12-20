#!/usr/bin/env bash
# Vephormer's row of Table 1: seeds 0 to 9 on the Planetoid graphs, one GPU a run,
# and seeds 0 to 4 on the OGB graphs, four GPUs a run.
set -euo pipefail
cd "$(dirname "$0")/../.."
configs=configs/published/table_1

for seed in 0 1 2 3 4 5 6 7 8 9; do
  for graph in cora citeseer pubmed; do
    uv run train-link --config "$configs/$graph.yaml" "train.seed=$seed"
  done
done

for seed in 0 1 2 3 4; do
  for graph in ogbl-collab ogbl-ppa ogbl-citation2; do
    uv run train-link --config "$configs/$graph.yaml" --gpus 4 "train.seed=$seed"
  done
done
