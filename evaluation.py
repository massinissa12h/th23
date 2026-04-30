
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    precision_at_k:       dict[int, float]
    map_at_k:             dict[int, float]
    recall_at_k:          dict[int, float]
    novelty:              float
    intra_list_diversity: float
    coverage:             float
    n_users_evaluated:    int
    notes:                list[str] = field(default_factory=list)

    def report(self) -> str:
        lines = [
            "=" * 55,
            "        OFFLINE EVALUATION REPORT",
            "=" * 55,
            f"  Users evaluated : {self.n_users_evaluated}",
            "",
            "  Precision@K",
        ]
        for k, v in sorted(self.precision_at_k.items()):
            lines.append(f"    @{k:<3}: {v:.4f}")

        lines.append("  MAP@K (Mean Average Precision)")
        for k, v in sorted(self.map_at_k.items()):
            lines.append(f"    @{k:<3}: {v:.4f}")

        lines.append("  Recall@K")
        for k, v in sorted(self.recall_at_k.items()):
            lines.append(f"    @{k:<3}: {v:.4f}")

        lines += [
            "",
            f"  Novelty (↑ = more long-tail) : {self.novelty:.4f}",
            f"  Intra-List Diversity (↑ = more diverse) : {self.intra_list_diversity:.4f}",
            f"  Catalog Coverage (↑ = broader reach)    : {self.coverage:.4f}",
        ]

        if self.notes:
            lines.append("\n  Notes:")
            for n in self.notes:
                lines.append(f"    • {n}")

        lines.append("=" * 55)
        return "\n".join(lines)

def build_ground_truth(client) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    try:
        orders_resp = client.table("orders").select("id, user_id").execute()
        items_resp  = client.table("order_items").select("order_id, product_id").execute()

        orders_df = pd.DataFrame(orders_resp.data or [])
        items_df  = pd.DataFrame(items_resp.data or [])

        if not orders_df.empty and not items_df.empty:
            purchases = items_df.merge(orders_df, left_on="order_id", right_on="id")
            purchases = (
                purchases[["user_id", "product_id"]]
                .rename(columns={"product_id": "item_id"})
                .dropna()
            )
            purchases["source"] = "purchase"
            frames.append(purchases)
            logger.info("Ground truth: %d purchase records.", len(purchases))
        else:
            logger.warning("Ground truth: orders or order_items table is empty.")
    except Exception as exc:
        logger.error("Ground truth: failed to fetch purchases: %s", exc)

    try:
        resp = (
            client.table("reviews")
            .select("user_id, product_id, rating")
            .gte("rating", 4)
            .execute()
        )
        reviews_df = pd.DataFrame(resp.data or [])
        if not reviews_df.empty:
            reviews_df = (
                reviews_df[["user_id", "product_id"]]
                .rename(columns={"product_id": "item_id"})
                .dropna()
            )
            reviews_df["source"] = "positive_review"
            frames.append(reviews_df)
            logger.info("Ground truth: %d positive reviews (rating >= 4).", len(reviews_df))
        else:
            logger.warning("Ground truth: no reviews with rating >= 4.")
    except Exception as exc:
        logger.error("Ground truth: failed to fetch reviews: %s", exc)

    if not frames:
        raise RuntimeError(
            "No ground truth data available. "
            "Need at least one of: order_items, reviews with rating >= 4."
        )

    ground_truth = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["user_id", "item_id"])
        .reset_index(drop=True)
    )

    logger.info(
        "Ground truth: %d total (user, item) relevant pairs across %d users.",
        len(ground_truth),
        ground_truth["user_id"].nunique(),
    )
    return ground_truth

def precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    top_k = recommended[:k]
    hits  = sum(1 for r in top_k if r in relevant)
    return hits / k if k else 0.0

def recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    top_k = recommended[:k]
    hits  = sum(1 for r in top_k if r in relevant)
    return hits / len(relevant) if relevant else 0.0

def average_precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    score = 0.0
    hits  = 0
    for i, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits  += 1
            score += hits / i
    denom = min(len(relevant), k)
    return score / denom if denom else 0.0

def novelty_score(recommended: list[str], item_popularity: dict[str, int]) -> float:
    total = sum(item_popularity.values()) or 1
    scores = []
    for item in recommended:
        pop  = item_popularity.get(item, 1)
        prob = pop / total
        scores.append(-np.log2(prob + 1e-10))
    return float(np.mean(scores)) if scores else 0.0

def intra_list_diversity(
    recommended: list[str],
    tfidf_matrix,
    item_to_idx: dict[str, int],
) -> float:
    indices = [item_to_idx[r] for r in recommended if r in item_to_idx]
    if len(indices) < 2:
        return 0.0

    vecs = tfidf_matrix[indices]
    sim  = cosine_similarity(vecs)

    n    = len(indices)
    diss = []
    for i in range(n):
        for j in range(i + 1, n):
            diss.append(1.0 - sim[i, j])

    return float(np.mean(diss)) if diss else 0.0

def run_evaluation(
    recommend_fn:    Callable[[str, str], list[str]],
    train_ratings:   pd.DataFrame,
    ground_truth:    pd.DataFrame,
    all_product_ids: list[str],
    tfidf_matrix=None,
    item_to_idx:     Optional[dict[str, int]] = None,
    ks:              list[int] = [3, 5, 10],
) -> EvaluationResult:
    notes: list[str] = []

    user_relevant: dict[str, set[str]] = (
        ground_truth.groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )

    item_popularity: dict[str, int] = (
        train_ratings.groupby("item_id").size().to_dict()
    )

    train_users = set(train_ratings["user_id"].unique())
    eval_users  = [u for u in user_relevant if u in train_users]

    if not eval_users:
        raise RuntimeError(
            "No overlap between training users and ground truth users. "
            "The model has never seen the users in the ground truth set. "
            "Check your data — you may not have enough interactions."
        )

    logger.info("Evaluating on %d users (out of %d with ground truth)...",
                len(eval_users), len(user_relevant))

    if len(eval_users) < len(user_relevant):
        notes.append(
            f"{len(user_relevant) - len(eval_users)} ground-truth users had no "
            "training data and were skipped."
        )

    max_k = max(ks)
    precision_sums: dict[int, float] = {k: 0.0 for k in ks}
    map_sums:       dict[int, float] = {k: 0.0 for k in ks}
    recall_sums:    dict[int, float] = {k: 0.0 for k in ks}
    novelty_scores: list[float]      = []
    diversity_scores: list[float]    = []
    all_recommended: set[str]        = set()
    evaluated_count  = 0
    skipped_count    = 0

    for user_id in eval_users:
        relevant = user_relevant[user_id]

        user_train = train_ratings[train_ratings["user_id"] == user_id]
        if user_train.empty:
            skipped_count += 1
            continue

        seed_item = user_train.iloc[-1]["item_id"]

        try:
            recs = recommend_fn(user_id, seed_item)[:max_k]
        except Exception as exc:
            logger.warning("recommend_fn failed for user=%s: %s", user_id, exc)
            skipped_count += 1
            continue

        if not recs:
            skipped_count += 1
            continue

        all_recommended.update(recs)
        evaluated_count += 1

        novelty_scores.append(novelty_score(recs, item_popularity))

        if tfidf_matrix is not None and item_to_idx is not None:
            diversity_scores.append(
                intra_list_diversity(recs, tfidf_matrix, item_to_idx)
            )

        for k in ks:
            precision_sums[k] += precision_at_k(recs, relevant, k)
            recall_sums[k]    += recall_at_k(recs, relevant, k)
            map_sums[k]       += average_precision_at_k(recs, relevant, k)

    if evaluated_count == 0:
        raise RuntimeError(
            "All users were skipped during evaluation. "
            "Check recommend_fn and training data."
        )

    if skipped_count > 0:
        notes.append(f"{skipped_count} users skipped (empty recs or no training items).")

    n = evaluated_count
    return EvaluationResult(
        precision_at_k       = {k: precision_sums[k] / n for k in ks},
        map_at_k             = {k: map_sums[k] / n for k in ks},
        recall_at_k          = {k: recall_sums[k] / n for k in ks},
        novelty              = float(np.mean(novelty_scores)) if novelty_scores else 0.0,
        intra_list_diversity = float(np.mean(diversity_scores)) if diversity_scores else 0.0,
        coverage             = len(all_recommended) / len(all_product_ids) if all_product_ids else 0.0,
        n_users_evaluated    = n,
        notes                = notes,
    )

def compare_models(
    results: dict[str, EvaluationResult],
    k: int = 5,
) -> str:
    lines = [
        "=" * 70,
        f"  MODEL COMPARISON @ K={k}",
        "=" * 70,
        f"  {'Model':<35} {'P@K':>8} {'MAP@K':>8} {'R@K':>8} {'Novelty':>8}",
        "  " + "-" * 66,
    ]
    for name, r in results.items():
        lines.append(
            f"  {name:<35} "
            f"{r.precision_at_k.get(k, 0):.4f}   "
            f"{r.map_at_k.get(k, 0):.4f}   "
            f"{r.recall_at_k.get(k, 0):.4f}   "
            f"{r.novelty:.4f}"
        )
    lines.append("=" * 70)
    return "\n".join(lines)