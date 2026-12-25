# Vephormer

[![arXiv 2612.32783](https://img.shields.io/badge/arXiv_2612.32783-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.32783)
[![ICLR 2027](https://img.shields.io/badge/ICLR_2027-8c1b13?style=flat-square)](https://openreview.net/forum?id=OX2wC9Lvrr)
[![MIT License](https://img.shields.io/badge/MIT_License-555?style=flat-square)](LICENSE)

The code of *Links Are Tokens as Nodes Are: Incidence-Graph Transformers with Editable Walk Encodings for Link Prediction*, by [Chih-chan Tien](https://cctien.github.io/) and [Rick Stevens](https://cs.uchicago.edu/people/rick-stevens/), ICLR 2027.
Read the paper on arXiv, [arXiv:2612.32783](https://arxiv.org/abs/2612.32783), whose latest version is the most current, whereas [OpenReview](https://openreview.net/forum?id=OX2wC9Lvrr) holds the ICLR record and its reviews.

![Vephormer on one query: walk encodings on G, a rank-two correction for adding the query edge, tokens encoded on G+, and a transformer that scores the query edge](assets/figures/method_overview.svg)

Random-walk positional encodings (RWPE) are widely used in graph transformers, but not for link prediction, since they encode no edge and reveal whether the query edge is present.
This repository closes both gaps:

- **Incidence RWPE** takes the walk on the graph's directed incidence graph, so every edge has an encoding as every vertex does, and all of them come from the vertices' walks.
- **Editable RWPE** carries encodings computed once on the graph exactly onto the graph with the query edge added, by a closed-form rank-two correction whose cost a token does not depend on the graph's size.
- **Vephormer**, the Vertex-Edge Graph Transformer, is a standard transformer over the vertices and edges around a query, with no message passing and no vertex identifiers.

[METHOD.md](METHOD.md) explains each of the three with the paper's figures, and names the modules that implement it.

Its test scores, in percent as in the paper's Table 1, are the mean and the standard deviation over seeds 0 to 9 on the Planetoid graphs and 0 to 4 on the OGB graphs:

| graph          | protocol | metric   | Vephormer    |
| -------------- | -------- | -------- | ------------ |
| cora           | HeaRT    | MRR      | 17.48 ± 0.85 |
| citeseer       | HeaRT    | MRR      | 27.29 ± 0.70 |
| pubmed         | HeaRT    | MRR      | 11.46 ± 0.57 |
| ogbl-collab    | OGB      | Hits@50  | 70.96 ± 0.43 |
| ogbl-ppa       | OGB      | Hits@100 | 84.27 ± 0.45 |
| ogbl-citation2 | OGB      | MRR      | 92.98 ± 0.05 |

Over seeds 0 to 9, which OGB's leaderboard entries report, ogbl-collab scores 70.79 ± 0.52, ogbl-ppa 83.81 ± 1.07, and ogbl-citation2 92.95 ± 0.06.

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

`python scripts/published/check_heuristic_identities.py` checks the paper's heuristic identities in exact arithmetic on every simple graph of up to five vertices.

### The OGB leaderboard entries

An entry is ten seeds, 0 to 9, of Table 1's configuration, and its two scores are the mean and the unbiased standard deviation over them:

```sh
scripts/published/ogb_leaderboard.sh ogbl-collab
python scripts/published/ogb_leaderboard_scores.py results/link_prediction/ogbl-collab/vephormer/*/

scripts/published/ogb_leaderboard.sh ogbl-ppa
python scripts/published/ogb_leaderboard_scores.py results/link_prediction/ogbl-ppa/vephormer/*/

scripts/published/ogb_leaderboard.sh ogbl-citation2
python scripts/published/ogb_leaderboard_scores.py results/link_prediction/ogbl-citation2/vephormer/*/
```

The first command runs the ten seeds one after another, each on four GPUs, and the second prints each seed's scores and the entry's.

## Citation and licence

```bibtex
@inproceedings{tien2027links,
  title         = {Links Are Tokens as Nodes Are: Incidence-Graph Transformers with Editable Walk Encodings for Link Prediction},
  author        = {Tien, Chih-chan and Stevens, Rick},
  booktitle     = {International Conference on Learning Representations},
  year          = {2027},
  url           = {https://arxiv.org/abs/2612.32783},
  eprint        = {2612.32783},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

The code is released under the [MIT License](LICENSE).
