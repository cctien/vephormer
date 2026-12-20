#!/usr/bin/env bash
# The ablation rows of Table 2: seeds 0 to 9 on the Planetoid graphs, one GPU a run,
# seeds 0 to 4 on ogbl-collab and seeds 0 and 1 on ogbl-ppa, four GPUs a run.
# The row "Vephormer (as in Table 1)" is table_1_main_results.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
configs=configs/published/table_2
ablations=(minus_attributes minus_context_tokens minus_edge_tokens subgraph_walks minus_edge_tokens_subgraph_walks plus_message_passing)

for seed in 0 1 2 3 4 5 6 7 8 9; do
  for graph in cora citeseer pubmed; do
    for ablation in "${ablations[@]}"; do
      uv run train-link --config "$configs/${graph}_$ablation.yaml" "train.seed=$seed"
    done
  done
done

for seed in 0 1 2 3 4; do
  for ablation in "${ablations[@]}"; do
    uv run train-link --config "$configs/ogbl-collab_$ablation.yaml" --gpus 4 "train.seed=$seed"
  done
done

for seed in 0 1; do
  for ablation in "${ablations[@]}"; do
    uv run train-link --config "$configs/ogbl-ppa_$ablation.yaml" --gpus 4 "train.seed=$seed"
  done
done
