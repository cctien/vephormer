# Vephormer

The code of [Links Are Tokens as Nodes Are: Incidence-Graph Transformers with Editable Walk Encodings for Link Prediction](https://openreview.net/forum?id=OX2wC9Lvrr), ICLR 2027.

Random-walk positional encodings (RWPE) are widely used in graph transformers, but not for link prediction, since they encode no edge and reveal whether the query edge is present.
This repository closes both gaps:

- **Incidence RWPE** takes the walk on the graph's directed incidence graph, so every edge has an encoding as every vertex does, and all of them come from the vertices' walks.
- **Editable RWPE** carries encodings computed once on the graph exactly onto the graph with the query edge added, by a closed-form rank-two correction whose cost a token does not depend on the graph's size.
- **Vephormer**, the Vertex-Edge Graph Transformer, is a standard transformer over the vertices and edges around a query, with no message passing and no vertex identifiers.

Its test scores, in percent as in the paper's Table 1, are the mean and the standard deviation over seeds 0 to 9 on the Planetoid graphs and 0 to 4 on the OGB graphs:

| graph          | protocol | metric   | Vephormer    |
| -------------- | -------- | -------- | ------------ |
| cora           | HeaRT    | MRR      | 17.48 ± 0.85 |
| citeseer       | HeaRT    | MRR      | 27.29 ± 0.70 |
| pubmed         | HeaRT    | MRR      | 11.46 ± 0.57 |
| ogbl-collab    | OGB      | Hits@50  | 70.96 ± 0.43 |
| ogbl-ppa       | OGB      | Hits@100 | 84.27 ± 0.45 |
| ogbl-citation2 | OGB      | MRR      | 92.98 ± 0.05 |

## Install

Vephormer runs on Linux, on an NVIDIA GPU with bf16, under Python 3.14, and installs with [uv](https://docs.astral.sh/uv/):

```sh
uv sync
```

The default dependency group installs PyTorch for CUDA from PyTorch's own index (`pyproject.toml`).
The model is `src/vephormer/`, and `packages/` holds the two packages it stands on, `vephormer_layers`, the layers and walk kernels, and `vephormer_workbench`, the runs' configuration, records, and multi-GPU launch.

## Data

`data_sources.toml` names every public archive the loaders read, pinned by size and SHA-256, and the
digest of every file built from one.
A first run downloads what its dataset needs under `<data_dir>/public/` and checks each file against its
pin, so the data a run reads is the data the pins name:

- Cora, CiteSeer and PubMed: HeaRT's splits, features and hard negatives, from HeaRT's archive.
- The OGB link-prediction datasets: OGB's original archives, with HeaRT's hard negatives.
- Chameleon, Squirrel and their filtered versions, and the MPLP graphs: the files their publishers serve
  from a pinned commit.

## Run

```sh
uv run train-link --config <config.yaml> [key=value ...]
```

A configuration is a YAML file whose schema is `vephormer.link_prediction.config.ExperimentConfig`, and
dot-separated `key=value` overrides follow the file.
`--gpus N` runs one experiment as N data-parallel processes on one host, each taking an equal share of a step's `train.batch_size` rows, so the count changes how a run executes and not what it computes.
A run writes its resolved configuration, its history and its scores into a directory of its own under
`results/link_prediction/<dataset>/`, or the configuration's `output_dir` where it names one, with its scores in
`results.json`.

## Reproduce the paper's results

`configs/published/` holds one configuration for each entry of the paper's main-text tables and of Figure 5,
and `scripts/published/` one script for each, running every seed of every entry:

```sh
scripts/published/table_1_main_results.sh   # Table 1, Vephormer
scripts/published/table_2_ablations.sh      # Table 2
scripts/published/table_3_gcn.sh            # Tables 3 and 5, the GCN
scripts/published/figure_5_walk_depth.sh    # Figure 5, the walk depth
```

A single entry is a single command, for example seed 0 of Table 1 on cora, on one GPU, and on ogbl-ppa, on four:

```sh
uv run train-link --config configs/published/table_1/cora.yaml train.seed=0
uv run train-link --config configs/published/table_1/ogbl-ppa.yaml --gpus 4 train.seed=0
```

The first takes about ten minutes on an RTX 4090, after HeaRT's archive of 880 MB has downloaded.

The scripts run the Planetoid graphs and the GCN on one GPU, and Vephormer on the OGB graphs on four.
An entry is the mean over its seeds of the test score at the epoch with the best validation score.

## OGB leaderboard

The ogbl-collab entry is Table 1's configuration over seeds 0 to 9, each on four GPUs:

```sh
for seed in 0 1 2 3 4 5 6 7 8 9; do
  uv run train-link --config configs/published/table_1/ogbl-collab.yaml --gpus 4 train.seed=$seed
done
```

A seed's Hits@50 is `metrics["best-benchmark"]["benchmark"]["Hits@50_global"]` in its `results.json`, the test score at the checkpoint with the best validation Hits@50, and the entry is their mean and standard deviation.
The test queries read the training graph with the validation edges added (`data.test_graph: "train+valid"`), which OGB allows on ogbl-collab once the hyperparameters are fixed on validation, whereas the validation queries read the training graph alone.

`python scripts/published/check_heuristic_identities.py` checks the paper's heuristic identities in exact arithmetic on every simple graph of up to five vertices.

## Citation and licence

```bibtex
@inproceedings{tien2027links,
  title     = {Links Are Tokens as Nodes Are: Incidence-Graph Transformers with Editable Walk Encodings for Link Prediction},
  author    = {Tien, Chih-chan and Stevens, Rick},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=OX2wC9Lvrr}
}
```

The code is released under the [MIT License](LICENSE).
