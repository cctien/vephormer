# Published configurations

One fully resolved configuration for each entry of the paper's main-text tables and of Figure 5, run by `scripts/published/`:

- `table_1/<graph>.yaml`: Vephormer on each graph of Table 1.
- `table_2/<graph>_<ablation>.yaml`: each ablation of Table 2, whose first row is Table 1's configuration.
- `table_3/<graph>_<situation>.yaml`: the GCN of Tables 3 and 5 with no walk encoding, with editable RWPE, and with
  its walk encodings read on the given graph.
- `figure_5/<graph>_depth_<k>.yaml`: each walk depth of Figure 5 but depth 3, which is Table 1's configuration.

A configuration holds every field but the seed, which `train.seed=<n>` sets.
