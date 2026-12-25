#!/usr/bin/env bash
# The ten seeds of each OGB leaderboard entry, 0 to 9, four GPUs a run, one run after another.
#
#   scripts/published/ogb_leaderboard.sh [<graph>...]      (ogbl-collab ogbl-ppa ogbl-citation2)
#
# The first seed on ogbl-citation2 takes about nine hours more than the others, to compute the walk encodings of the
# whole validation and test sets, which the later seeds read from the feature cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ "$#" -gt 0 ] || set -- ogbl-collab ogbl-ppa ogbl-citation2

for graph in "$@"; do
  for seed in 0 1 2 3 4 5 6 7 8 9; do
    uv run train-link --config "configs/published/table_1/$graph.yaml" --gpus 4 "train.seed=$seed"
  done
done
