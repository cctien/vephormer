# Published scripts

One script for each of the paper's main-text tables and for Figure 5, each running every seed of every entry with
`configs/published/`, one run after another:

- `table_1_main_results.sh`: Table 1.
- `table_2_ablations.sh`: Table 2.
- `table_3_gcn.sh`: Tables 3 and 5.
- `figure_5_walk_depth.sh`: Figure 5.
- `check_heuristic_identities.py`: the exact-arithmetic check of the heuristic identities and the depth-3 separation on every simple graph of up to five vertices, run with `python scripts/published/check_heuristic_identities.py`.

Each run writes its scores into a directory of its own; the scripts aggregate nothing.
