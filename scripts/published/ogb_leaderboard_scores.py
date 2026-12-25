"""Print an OGB leaderboard entry from its finished runs: each seed's scores, and their mean and unbiased standard
deviation as the leaderboard's form takes them.

A seed's scores are OGB's metric on validation and test at the epoch with the best validation score. Where a run
evaluates a sample of the split each epoch, as on ogbl-citation2, they are the whole split's at that epoch, which the
run scores once it has trained.

    python scripts/published/ogb_leaderboard_scores.py results/link_prediction/ogbl-ppa/vephormer/*/
"""

import csv
import json
import statistics
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Final

METRICS: Final = {
    "ogbl-collab": "Hits@50_global",
    "ogbl-ppa": "Hits@100_global",
    "ogbl-citation2": "MRR",
}
SAMPLED: Final = frozenset({"ogbl-citation2"})
"""The graphs whose runs evaluate a sample each epoch."""


def seed_scores(run: Path) -> tuple[str, int, tuple[float, float]]:
    """A finished run's graph and seed, and its validation and test scores.

    Raises:
        ValueError: The graph has no entry, or the run has not scored the whole split.
    """
    config = json.loads((run / "config.json").read_text())
    results = json.loads((run / "results.json").read_text())
    graph, seed = config["data"]["dataset_name"], config["train"]["seed"]
    if graph not in METRICS:
        raise ValueError(f"{run}: {graph} is none of {sorted(METRICS)}")
    metric = METRICS[graph]
    if graph in SAMPLED:
        if "benchmark" not in results.get("pools", {}):
            raise ValueError(f"{run}: the whole split is not scored; run train-link --score {run}")
        whole = results["pools"]["benchmark"]["metrics"][metric]
        return graph, seed, (whole["valid"][0], whole["test"][0])
    test = results["metrics"]["best-benchmark"]["benchmark"][metric][0]
    with (run / "training_history.tsv").open() as history:
        epochs = [
            (float(row["valid"]), float(row["test"]))
            for row in csv.DictReader(history, delimiter="\t")
            if row["setting"] == "benchmark" and row["metric"] == metric
        ]
    valid, tested = max(epochs)
    if abs(tested - test) > 1e-5:
        raise ValueError(f"{run}: its best epoch tests {tested}, and its results say {test}")
    return graph, seed, (valid, test)


def seeds_of(runs: Iterable[Path]) -> dict[str, dict[int, tuple[float, float]]]:
    """Each graph's scores by seed, over the runs that have finished.

    Raises:
        ValueError: Two runs are one seed of one graph, so which counts is for the caller to say.
    """
    graphs: dict[str, dict[int, tuple[float, float]]] = {}
    for run in runs:
        if not (run / "results.json").is_file():
            continue
        graph, seed, scores = seed_scores(run)
        if seed in graphs.setdefault(graph, {}):
            raise ValueError(f"{run}: another run given is seed {seed} of {graph} too")
        graphs[graph][seed] = scores
    return graphs


def report(graph: str, seeds: Mapping[int, tuple[float, float]]) -> str:
    """An entry's lines: a seed a line, and the form's two score fields."""
    lines = [f"{graph}, {METRICS[graph].removesuffix('_global')}, {len(seeds)} seeds"]
    lines += [
        f"  seed {seed}: validation {v:.4f}, test {t:.4f}" for seed, (v, t) in sorted(seeds.items())
    ]
    if len(seeds) > 1:
        for name, column in (("test", 1), ("validation", 0)):
            values = [scores[column] for scores in seeds.values()]
            lines.append(f"  {name}: {statistics.mean(values):.6f},{statistics.stdev(values):.6f}")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("give the entry's run directories")
    for name, scores_by_seed in seeds_of(map(Path, sys.argv[1:])).items():
        print(report(name, scores_by_seed))
