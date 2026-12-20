"""Ranking metrics and eval-time losses, in torch alone.

Every metric here is computed from already-scored logits, in torch, with no
sklearn on the path -- so the whole eval tick runs wherever
``train._chunked_forward`` left the logits, which is the training device. The
two metrics sklearn would otherwise own, ROC-AUC and average precision, are
reproduced to float64 agreement by `auc_from_ranks` and
`compute_ap`; each docstring records the check.

Every per-metric function returns a ``(train, valid, test)`` triple whose
first slot repeats the valid score. Training-set metrics are not computed --
the per-epoch training loss is reported separately -- and the slot exists so
one tuple shape serves the history TSV, the tracker's metrics, and
``results.RunLogger`` alike.
"""

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor


def compute_ranks(
    pos_pred: Float[Tensor, " num_pos"],
    neg_pred: Float[Tensor, "num_pos num_neg"],
) -> Float[Tensor, " num_pos"]:
    """Compute ranks of positive samples among negatives using averaged optimistic/pessimistic ranking."""
    pos_pred = pos_pred.view(-1, 1)
    optimistic_rank = (neg_pred >= pos_pred).sum(dim=1)
    pessimistic_rank = (neg_pred > pos_pred).sum(dim=1)
    return 0.5 * (optimistic_rank + pessimistic_rank) + 1


def compute_mrr_and_hits(
    pos_pred: Float[Tensor, " num_pos"],
    neg_pred: Float[Tensor, "num_pos num_neg"],
    k_list: tuple[int, ...] = (1, 3, 10, 20, 50, 100),
) -> dict[str, float]:
    """Compute MRR and Hits@K from positive and per-sample negative predictions.

    Used for the HeaRT / hard-negatives setting, where each positive has its
    own K hard negatives and there is no shared pool. `Hits@K` here already
    encodes "positive beats its K-th-ranked hard negative", so no separate
    `Hits@K_global` key is emitted.
    """
    ranking = compute_ranks(pos_pred, neg_pred)
    return {
        "MRR": (1.0 / ranking.float()).mean().item(),
        **{f"Hits@{k}": (ranking <= k).float().mean().item() for k in k_list},
    }


def auc_from_ranks(
    ranking: Float[Tensor, " num_pos"],
    num_neg: int,
) -> float:
    """ROC-AUC over a shared negative pool, derived from averaged ranks.

    AUC is the normalized Mann-Whitney U statistic,
    ``P(pos > neg) + 0.5 * P(pos == neg)``, which the averaged
    optimistic/pessimistic rank already encodes. For positive ``i`` with
    rank ``r_i = 0.5 * (#{neg >= pos} + #{neg > pos}) + 1``::

        U_i = #{neg < pos_i} + 0.5 * #{neg == pos_i} = num_neg - (r_i - 1)
        AUC = mean_i(U_i) / num_neg

    This is *exact*, not an approximation: it reproduces
    ``sklearn.metrics.roc_auc_score`` bit-for-bit including its trapezoidal
    tie handling (verified to 1e-16 at ogbl-ppa scale). Computing it here
    rather than calling sklearn reuses the sort + searchsorted
    `compute_mrr_and_hits_shared` has already paid for, which at
    ogbl-ppa's ``benchmark`` scale (3.24M positives, 3.0M shared negatives) turns
    a 1.46 s sklearn pass into a free one, twice per eval tick.

    The reduction runs in float64: ``num_pos`` is in the millions on OGB
    splits, and a float32 accumulation over that many terms loses
    meaningful precision in the last digits of the reported metric.
    """
    if num_neg == 0:
        return 0.0
    u = num_neg - (ranking.double() - 1.0)
    return (u / num_neg).mean().item()


def compute_mrr_and_hits_shared(
    pos_pred: Float[Tensor, " num_pos"],
    neg_pred: Float[Tensor, " num_neg"],
    k_list: tuple[int, ...] = (1, 3, 10, 20, 50, 100),
) -> dict[str, float]:
    """Compute MRR, per-source Hits@K, OGB global-cutoff Hits@K, and AUC over a shared negative pool.

    Avoids expanding neg_pred to (num_pos, num_neg) which is prohibitive for large OGB datasets.
    Uses sorted negatives + searchsorted for O(num_pos * log(num_neg)) instead of O(num_pos * num_neg).

    Returns four families of keys:
      - MRR                 mean reciprocal of the averaged optimistic/pessimistic rank.
      - Hits@K              per-source: fraction of positives whose averaged rank within
                            the shared pool is <= K. Matches HeaRT's `mrr_hitK`
                            (evaluate_mrr) under the per-source convention.
      - Hits@K_global       OGB-style: fraction of positives whose score strictly exceeds
                            the K-th largest negative in the shared pool. Matches HeaRT's
                            `evaluate_hits` (OGB `Evaluator`) used under the existing
                            setting.
      - AUC                 ROC-AUC, read off the same ranks via `auc_from_ranks`
                            (exactly sklearn's value, without sklearn's separate sort).
    """
    neg_sorted, _ = torch.sort(neg_pred, descending=True)
    # Match OGB convention (same as compute_ranks):
    #   optimistic_rank  = count of neg >= pos   (side="right" on -sorted asc)
    #   pessimistic_rank = count of neg >  pos   (side="left"  on -sorted asc)
    # Since neg_sorted is descending, we negate into ascending order before
    # searchsorted.
    neg_asc = -neg_sorted
    pos_neg = -pos_pred.view(-1)
    optimistic_rank = torch.searchsorted(neg_asc, pos_neg, right=True)
    pessimistic_rank = torch.searchsorted(neg_asc, pos_neg)
    ranking = (0.5 * (optimistic_rank + pessimistic_rank) + 1).float()

    num_neg = neg_sorted.numel()
    return {
        "MRR": (1.0 / ranking).mean().item(),
        **{f"Hits@{k}": (ranking <= k).float().mean().item() for k in k_list},
        # A cutoff deeper than the pool has no K-th negative to beat, so the
        # global variant is simply absent rather than reported against a
        # clamped one.
        **{
            f"Hits@{k}_global": (pos_pred > neg_sorted[k - 1]).float().mean().item()
            for k in k_list
            if k <= num_neg
        },
        "AUC": auc_from_ranks(ranking, num_neg),
    }


def compute_ap(
    pos_pred: Float[Tensor, " num_pos"],
    neg_pred: Float[Tensor, " num_neg"],
) -> float:
    """Average precision from positive and negative predictions.

    AP cannot be read off the ranks the way `auc_from_ranks` reads
    AUC, because its tie handling groups by *distinct score threshold*
    rather than by rank. But that grouping is itself cheap to express: sort
    once, keep the last index of each run of equal scores, and accumulate
    ``Σ (R_i − R_{i−1}) · P_i`` over those thresholds — which is exactly
    what ``sklearn.metrics.average_precision_score`` computes via
    ``_binary_clf_curve``.

    Doing it here rather than in sklearn keeps the whole metrics path in
    torch, so it runs wherever the logits already live. At ogbl-ppa
    ``benchmark`` scale (3.24M positives, 3.0M negatives) the sklearn pass took
    1.19 s against 0.69 s for this on CPU, and 0.005 s on the GPU the eval
    path leaves the logits on.
    Verified equal to sklearn to 6e-17 on random scores,
    heavy ties, all-equal scores, and the separable case.

    The reduction runs in float64 for the same reason
    `auc_from_ranks` does: a float32 cumulative sum over millions of
    terms loses meaningful precision in the reported digits.
    """
    scores = torch.cat([pos_pred, neg_pred]).double()
    labels = torch.cat(
        [
            torch.ones_like(pos_pred, dtype=torch.float64),
            torch.zeros_like(neg_pred, dtype=torch.float64),
        ]
    )
    order = torch.argsort(scores, descending=True, stable=True)
    s, y = scores[order], labels[order]

    # Threshold boundaries: the last index of each run of equal scores.
    # Without this grouping, tied positives and negatives would be credited
    # in whatever order the sort happened to place them.
    changes = torch.nonzero(s[1:] - s[:-1], as_tuple=False).flatten()
    idx = torch.cat([changes, torch.tensor([s.numel() - 1], device=s.device)])

    tps = torch.cumsum(y, dim=0)[idx]
    fps = (idx + 1).to(tps.dtype) - tps
    precision = tps / (tps + fps).clamp_min(1e-12)
    recall = tps / tps[-1].clamp_min(1e-12)
    d_recall = torch.cat([recall[:1], recall[1:] - recall[:-1]])
    return float((d_recall * precision).sum())


def metrics_from_scores(
    pos_valid: Float[Tensor, " num_valid"],
    pos_test: Float[Tensor, " num_test"],
    neg_valid: Float[Tensor, " ..."],
    neg_test: Float[Tensor, " ..."],
    neg_3d: bool,
) -> dict[str, tuple[float, float, float]]:
    """Per-split MRR / Hits / (AUC, AP) from already-computed scores.

    ``neg_3d=True`` is the per-positive-K-negatives layout
    (HeaRT, and ogbl-citation2 under ``benchmark``) — uses
    `compute_mrr_and_hits`,
    no AUC. ``neg_3d=False`` is the shared-random-pool layout
    (every other ``benchmark`` split) — uses `compute_mrr_and_hits_shared`
    (which yields AUC alongside the ranking metrics) plus
    `compute_ap` for AP.

    The "train" slot of each output tuple reuses the valid value —
    the pipeline convention (same as `bce_losses_from_logits`;
    the training loss is reported separately as a per-epoch scalar).
    Valid metrics are computed once, not once per slot: at ogbl-ppa
    scale the shared-pool branch ranks 3.24M+ scores per call, so
    computing per slot would double every eval tick's
    ranking-metric cost.

    Args:
        pos_valid: The valid split's positive scores, 1D.
        pos_test: The test split's positive scores, 1D.
        neg_valid: The valid split's negatives: 2D ``(num_pos, K)`` per-positive
            negatives when ``neg_3d`` is True, else 1D shared negatives. The
            ``"..."`` jaxtyping annotation captures both shapes;
            the dispatched helper enforces the actual shape it needs.
        neg_test: The test split's negatives, in the layout of ``neg_valid``.
        neg_3d: Which layout ``neg_valid`` and ``neg_test`` carry.

    Returns:
        ``{metric: (train, valid, test)}`` with ``train == valid``.
        ``Hits@K_global`` is absent from a split whose negative pool is
        shallower than K (see `compute_mrr_and_hits_shared`); a
        triple needs both splits, so the merged cell keeps the keys both
        splits computed.
    """
    if neg_3d:
        valid_m = compute_mrr_and_hits(pos_valid, neg_valid)
        test_m = compute_mrr_and_hits(pos_test, neg_test)
        return {k: (valid_m[k], valid_m[k], test_m[k]) for k in valid_m}

    valid_m = compute_mrr_and_hits_shared(pos_valid, neg_valid)
    test_m = compute_mrr_and_hits_shared(pos_test, neg_test)
    cell: dict[str, tuple[float, float, float]] = {
        k: (valid_m[k], valid_m[k], test_m[k]) for k in valid_m if k in test_m
    }
    ap_valid = compute_ap(pos_valid, neg_valid)
    ap_test = compute_ap(pos_test, neg_test)
    cell["AP"] = (ap_valid, ap_valid, ap_test)
    return cell


def bce_losses_from_logits(
    valid_pos_logits: Tensor,
    valid_neg_logits: Tensor,
    test_pos_logits: Tensor,
    test_neg_logits: Tensor,
) -> tuple[float, float, float]:
    """BCE-with-logits over validation / test pos+neg logit tensors.

    Returns ``(train, valid, test)`` in the same tuple shape as the
    ranking metrics from `metrics_from_scores`. Following the
    convention that the eval pipeline's "train" slot reuses the valid
    score (the training loss is reported separately as a global
    per-epoch scalar), the train slot here is ``valid_loss``.

    Interpretation caveat: under HeaRT, the negative-to-positive ratio
    in the loss is ~500:1 (per-positive hard-negative banks), much
    larger than training's 1:1 sampled negatives. So absolute valid /
    test loss values are not directly comparable to training loss —
    only the *trajectory* matters. Under ``benchmark`` the ratio is closer
    and the comparison is more direct.

    Computed as `softplus` sums rather than
    through ``binary_cross_entropy_with_logits``: the labels are constant
    per tensor, so the closed forms ``softplus(-x)`` at a positive and
    ``softplus(x)`` at a negative give the same value without building a
    concatenation and a label tensor the size of the logits. Under HeaRT
    those are 500 negatives per positive, so the two would be the largest
    allocations of an eval tick.
    """

    def _mean_bce(pos: Tensor, neg: Tensor) -> float:
        n = pos.numel() + neg.numel()
        if n == 0:
            return 0.0
        total = F.softplus(-pos.flatten()).sum() + F.softplus(neg.flatten()).sum()
        return (total / n).item()

    v_loss = _mean_bce(valid_pos_logits, valid_neg_logits)
    return (v_loss, v_loss, _mean_bce(test_pos_logits, test_neg_logits))
