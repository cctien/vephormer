#!/usr/bin/env bash
# The walk-depth curves of Figure 5: seeds 0 to 9 on the Planetoid graphs, one GPU a run,
# seeds 0 to 4 on ogbl-collab and seeds 0 and 1 on ogbl-ppa, four GPUs a run.
# Depth 3 is Table 1's configuration, run by table_1_main_results.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
configs=configs/published/figure_5

for seed in 0 1 2 3 4 5 6 7 8 9; do
  for graph in cora citeseer pubmed; do
    for depth in 0 1 2 5 7 9; do
      uv run train-link --config "$configs/${graph}_depth_$depth.yaml" "train.seed=$seed"
    done
  done
done

for seed in 0 1 2 3 4; do
  for depth in 0 1 2 5; do
    uv run train-link --config "$configs/ogbl-collab_depth_$depth.yaml" --gpus 4 "train.seed=$seed"
  done
done

for seed in 0 1; do
  for depth in 0 1 2; do
    uv run train-link --config "$configs/ogbl-ppa_depth_$depth.yaml" --gpus 4 "train.seed=$seed"
  done
done
