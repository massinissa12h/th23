
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

class ColouredFormatter(logging.Formatter):
    COLOURS = {
        logging.DEBUG:    "\033[36m",
        logging.INFO:     "\033[32m",
        logging.WARNING:  "\033[33m",
        logging.ERROR:    "\033[31m",
        logging.CRITICAL: "\033[1;31m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        record    = logging.makeLogRecord(record.__dict__)
        colour    = self.COLOURS.get(record.levelno, self.RESET)
        record.levelname = f"{colour}{record.levelname}{self.RESET}"
        return super().format(record)

console_handler = logging.StreamHandler(stream=sys.stdout)
console_handler.setFormatter(ColouredFormatter("%(levelname)s | %(message)s"))
file_handler = logging.FileHandler("recommender.log")
file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logging.basicConfig(level=logging.INFO, handlers=[console_handler, file_handler])
logger = logging.getLogger(__name__)

@dataclass
class RecommenderConfig:
    top_k_users: int = 2

    min_ratings_per_user: int = 2

    weight_content: float = 0.9
    weight_collaborative: float = 0.1

    svd_factors: int = 20

    default_n: int = 3

    cold_start_threshold: int = 3
    warm_threshold: int = 10

    def __post_init__(self):
        if abs(self.weight_content + self.weight_collaborative - 1.0) > 1e-6:
            raise ValueError("weight_content and weight_collaborative must sum to 1.0")
        if self.top_k_users < 1:
            raise ValueError("top_k_users must be at least 1")
        if self.min_ratings_per_user < 1:
            raise ValueError("min_ratings_per_user must be at least 1")
        if self.default_n < 1:
            raise ValueError("default_n must be at least 1")
        if self.svd_factors < 1:
            raise ValueError("svd_factors must be at least 1")

def validate_products(products: list[dict]) -> None:
    if not products:
        raise ValueError("Products list must not be empty.")
    required = {"id", "name", "rich_text"}
    for i, p in enumerate(products):
        missing = required - p.keys()
        if missing:
            raise ValueError(f"Product at index {i} is missing fields: {missing}")
    ids = [p["id"] for p in products]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate product IDs found.")

def validate_ratings(ratings: pd.DataFrame) -> None:
    if ratings.empty:
        raise ValueError("Ratings DataFrame must not be empty.")
    required = {"user_id", "item_id", "rating"}
    missing  = required - set(ratings.columns)
    if missing:
        raise ValueError(f"Ratings DataFrame is missing columns: {missing}")
    if not pd.api.types.is_numeric_dtype(ratings["rating"]):
        raise ValueError("Rating column must be numeric.")

class IndexMapper:

    def __init__(self, ids: list[str]):
        self._to_int:  dict[str, int] = {uid: i for i, uid in enumerate(ids)}
        self._to_uuid: dict[int, str] = {i: uid for uid, i in self._to_int.items()}

    def to_int(self, uid: str) -> Optional[int]:
        return self._to_int.get(uid)

    def to_uuid(self, idx: int) -> Optional[str]:
        return self._to_uuid.get(idx)

    def __len__(self) -> int:
        return len(self._to_int)

@dataclass
class Recommendation:
    item_id:     str
    name:        str
    score:       float
    sources:     dict = field(default_factory=dict)
    explanation: str  = ""

    def __repr__(self):
        src = ", ".join(f"{k}={v:.3f}" for k, v in self.sources.items())
        return (
            f"Recommendation(id={self.item_id}, name={self.name!r}, "
            f"score={self.score:.3f}, [{src}])"
        )

def compute_dynamic_weights(
    interaction_count: int,
    config: RecommenderConfig,
) -> tuple[float, float]:
    low  = config.cold_start_threshold
    high = config.warm_threshold

    if interaction_count < low:
        return 1.0, 0.0

    if interaction_count >= high:
        return 0.5, 0.5

    t         = (interaction_count - low) / (high - low)
    w_content = 0.9 - (0.4 * t)
    w_collab  = 0.1 + (0.4 * t)
    return round(w_content, 4), round(w_collab, 4)

def build_explanation(
    sources:           dict,
    item_name:         str,
    viewed_item_name:  str = "",
    shared_tags:       list[str] = None,
    neighbour_count:   int = 0,
    w_content:         float = 0.0,
    w_collab:          float = 0.0,
) -> str:
    shared_tags = shared_tags or []
    active_engines = set(sources.keys())

    if active_engines == {"popularity"}:
        return (
            f"'{item_name}' is currently trending based on overall "
            "user activity across the platform."
        )

    if active_engines == {"svd"}:
        return (
            f"'{item_name}' was identified through latent preference patterns "
            "learned from the entire user base via matrix factorisation (SVD). "
            "Users with similar hidden preferences have engaged with this item."
        )

    if active_engines == {"content"}:
        if shared_tags:
            tag_str = ", ".join(f"'{t}'" for t in shared_tags[:3])
            return (
                f"'{item_name}' shares characteristics ({tag_str}) "
                f"with '{viewed_item_name}', making it a strong content match."
            )
        if viewed_item_name:
            return (
                f"'{item_name}' is similar in category and description "
                f"to '{viewed_item_name}' based on TF-IDF content analysis."
            )
        return (
            f"'{item_name}' closely matches the content profile "
            "of the item you are currently viewing."
        )

    if active_engines == {"collaborative"}:
        if neighbour_count > 0:
            return (
                f"'{item_name}' was liked by {neighbour_count} user(s) "
                "whose interaction history is most similar to yours."
            )
        return (
            f"'{item_name}' was frequently interacted with by users "
            "who share your browsing and purchase patterns."
        )

    if "content" in active_engines and "collaborative" in active_engines:
        content_pct = round(w_content * 100)
        collab_pct  = round(w_collab  * 100)
        parts = []
        if shared_tags:
            tag_str = ", ".join(f"'{t}'" for t in shared_tags[:2])
            parts.append(f"content similarity ({tag_str})")
        else:
            parts.append("content similarity")
        parts.append(f"preferences of {neighbour_count} similar user(s)")

        return (
            f"'{item_name}' was recommended using a hybrid model: "
            f"{content_pct}% based on {parts[0]} and "
            f"{collab_pct}% based on {parts[1]}."
        )

    return f"'{item_name}' was selected by the recommendation engine."

class PopularityRecommender:

    def __init__(self, ratings: pd.DataFrame, products: pd.DataFrame):
        self.products = products.set_index("id")

        if ratings.empty:
            self.popularity = pd.DataFrame(
                {"score": [1.0] * len(products)},
                index=products["id"],
            )
            return

        popularity = (
            ratings.groupby("item_id")["rating"]
            .agg(count="count", mean="mean")
            .assign(score=lambda d: d["mean"] * np.log1p(d["count"]))
        )
        scaler = MinMaxScaler()
        popularity["score"] = scaler.fit_transform(popularity[["score"]])
        self.popularity = popularity.sort_values("score", ascending=False)

    def recommend(
        self,
        exclude_ids: Optional[list[str]] = None,
        n: int = 3,
    ) -> list[Recommendation]:
        exclude_ids = set(exclude_ids or [])
        results = []
        for item_id, row in self.popularity.iterrows():
            if item_id in exclude_ids:
                continue
            name  = self.products.at[item_id, "name"] if item_id in self.products.index else str(item_id)
            score = float(row["score"])
            results.append(Recommendation(
                item_id     = str(item_id),
                name        = name,
                score       = score,
                sources     = {"popularity": score},
                explanation = build_explanation({"popularity": score}, name),
            ))
            if len(results) >= n:
                break
        return results

class ContentRecommender:

    def __init__(self, products: list[dict], avg_ratings: dict[str, float]):
        self.df          = pd.DataFrame(products).set_index("id")
        self.avg_ratings = avg_ratings

        self.vectorizer   = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["rich_text"])

        self.item_to_idx = {uid: i for i, uid in enumerate(self.df.index)}

    def get_shared_tags(self, item_id_a: str, item_id_b: str) -> list[str]:
        try:
            tags_a = set(self.df.at[item_id_a, "rich_text"].lower().split())
            tags_b = set(self.df.at[item_id_b, "rich_text"].lower().split())
            stop   = {"the", "a", "an", "and", "or", "for", "in", "of", "with", "to"}
            shared = (tags_a & tags_b) - stop
            return sorted(shared)[:5]
        except Exception:
            return []

    def recommend(self, item_id: str, n: int = 3) -> list[Recommendation]:
        idx = self.item_to_idx.get(item_id)
        if idx is None:
            logger.warning("Content: unknown item_id=%s — cold-start triggered.", item_id)
            return []

        viewed_name = self.df.iloc[idx]["name"] if idx < len(self.df) else ""

        sim_scores  = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        sim_scores[idx] = 0.0

        top_indices = sim_scores.argsort()[::-1]
        top_indices = top_indices[top_indices != idx][:n * 2]

        weighted_results = []
        for i in top_indices:
            product_id  = self.df.index[i]
            avg_rating  = self.avg_ratings.get(str(product_id), 1.0)
            score       = float(sim_scores[i])
            weighted    = score * avg_rating
            weighted_results.append((i, weighted))

        weighted_results.sort(key=lambda x: x[1], reverse=True)

        recs = []
        for i, score in weighted_results[:n]:
            product_id  = str(self.df.index[i])
            name        = self.df.iloc[i]["name"]
            shared_tags = self.get_shared_tags(item_id, product_id)
            recs.append(Recommendation(
                item_id     = product_id,
                name        = name,
                score       = score,
                sources     = {"content": score},
                explanation = build_explanation(
                    {"content": score},
                    name,
                    viewed_item_name = viewed_name,
                    shared_tags      = shared_tags,
                ),
            ))
        return recs

class SVDRecommender:

    def __init__(self, ratings: pd.DataFrame, products: pd.DataFrame, config: RecommenderConfig):
        self.products    = products.set_index("id")
        self.config      = config

        self.user_mapper = IndexMapper(ratings["user_id"].unique().tolist())
        self.item_mapper = IndexMapper(ratings["item_id"].unique().tolist())

        r = ratings.copy()
        r["user_idx"] = r["user_id"].map(self.user_mapper.to_int)
        r["item_idx"] = r["item_id"].map(self.item_mapper.to_int)

        self.full_matrix = (
            r.pivot_table(index="user_idx", columns="item_idx", values="rating")
            .fillna(0)
        )

        self.user_means  = self.full_matrix.replace(0, np.nan).mean(axis=1).fillna(0)
        matrix_centered  = self.full_matrix.subtract(self.user_means, axis=0).fillna(0)

        n_users, n_items = matrix_centered.shape
        k = min(config.svd_factors, n_users - 1, n_items - 1)
        if k < 1:
            raise ValueError(
                f"Not enough data for SVD: {n_users} users, {n_items} items. "
                "Need at least 2 of each."
            )

        logger.info("SVD: decomposing %dx%d matrix with k=%d factors.", n_users, n_items, k)

        U, sigma, Vt = svds(matrix_centered.values.astype(float), k=k)

        self.predicted_ratings = (
            pd.DataFrame(
                np.dot(np.dot(U, np.diag(sigma)), Vt),
                index   = self.full_matrix.index,
                columns = self.full_matrix.columns,
            )
            .add(self.user_means, axis=0)
        )

        logger.info("SVD: decomposition complete.")

    def recommend(self, user_id: str, n: int = 3) -> list[Recommendation]:
        user_idx = self.user_mapper.to_int(user_id)

        if user_idx is None or user_idx not in self.predicted_ratings.index:
            logger.warning("SVD: unknown user_id=%s — cold-start triggered.", user_id)
            return []

        predicted_row  = self.predicted_ratings.loc[user_idx]
        already_rated  = self.full_matrix.loc[user_idx]
        already_rated  = already_rated[already_rated > 0].index

        candidates = predicted_row.drop(index=already_rated, errors="ignore")
        candidates = candidates.sort_values(ascending=False).head(n)

        results = []
        for item_idx, score in candidates.items():
            item_uuid = self.item_mapper.to_uuid(item_idx)
            if item_uuid is None:
                continue
            name = (
                self.products.at[item_uuid, "name"]
                if item_uuid in self.products.index
                else item_uuid
            )
            results.append(Recommendation(
                item_id     = item_uuid,
                name        = name,
                score       = float(score),
                sources     = {"svd": float(score)},
                explanation = build_explanation({"svd": float(score)}, name),
            ))
        return results

class _BaseCollaborativeRecommender:
    products: pd.DataFrame = pd.DataFrame(columns=["name"]).set_index(
        pd.Index([], name="id")
    )

    def recommend(self, user_id: str, n: int = 3) -> list[Recommendation]:
        raise NotImplementedError

    def interaction_count(self, user_id: str) -> int:
        return 0

class CollaborativeRecommender(_BaseCollaborativeRecommender):

    def __init__(self, ratings: pd.DataFrame, products: pd.DataFrame, config: RecommenderConfig):
        self.products    = products.set_index("id")
        self.top_k_users = config.top_k_users

        self.user_mapper = IndexMapper(ratings["user_id"].unique().tolist())
        self.item_mapper = IndexMapper(ratings["item_id"].unique().tolist())

        r = ratings.copy()
        r["user_idx"] = r["user_id"].map(self.user_mapper.to_int)
        r["item_idx"] = r["item_id"].map(self.item_mapper.to_int)

        full_matrix = (
            r.pivot_table(index="user_idx", columns="item_idx", values="rating")
            .fillna(0)
        )

        valid_users = full_matrix[
            full_matrix.gt(0).sum(axis=1) >= config.min_ratings_per_user
        ].index

        if valid_users.empty:
            raise ValueError(
                f"No users have at least {config.min_ratings_per_user} interactions. "
                "Lower min_ratings_per_user in RecommenderConfig."
            )
        self.matrix = full_matrix.loc[valid_users]

        user_means      = self.matrix.replace(0, np.nan).mean(axis=1)
        matrix_centered = self.matrix.subtract(user_means, axis=0).fillna(0)

        sim = cosine_similarity(matrix_centered)
        self.user_sim = pd.DataFrame(
            sim,
            index   = self.matrix.index,
            columns = self.matrix.index,
        )

    def interaction_count(self, user_id: str) -> int:
        user_idx = self.user_mapper.to_int(user_id)
        if user_idx is None or user_idx not in self.matrix.index:
            return 0
        row = self.matrix.loc[user_idx]
        return int((row > 0).sum())

    def recommend(self, user_id: str, n: int = 3) -> list[Recommendation]:
        user_idx = self.user_mapper.to_int(user_id)

        if user_idx is None or user_idx not in self.user_sim.index:
            logger.warning("Collaborative: unknown user_id=%s — cold-start triggered.", user_id)
            return []

        neighbours = (
            self.user_sim[user_idx]
            .drop(index=user_idx, errors="ignore")
            .sort_values(ascending=False)
            .head(self.top_k_users)
        )

        n_neighbours = len(neighbours)

        weighted_sum = pd.Series(0.0, index=self.matrix.columns)
        sim_sum      = pd.Series(0.0, index=self.matrix.columns)
        for neighbour_idx, sim_score in neighbours.items():
            weighted_sum += self.matrix.loc[neighbour_idx] * sim_score
            sim_sum      += (self.matrix.loc[neighbour_idx] > 0).astype(float) * sim_score

        predicted = (weighted_sum / sim_sum.replace(0, np.nan)).dropna()

        rated_row     = self.matrix.loc[user_idx]
        already_rated = rated_row[rated_row > 0].index
        predicted     = predicted.drop(index=already_rated, errors="ignore")
        predicted     = predicted.sort_values(ascending=False).head(n)

        results = []
        for item_idx, score in predicted.items():
            item_uuid = self.item_mapper.to_uuid(item_idx)
            if item_uuid is None:
                continue
            name = (
                self.products.at[item_uuid, "name"]
                if item_uuid in self.products.index
                else item_uuid
            )
            results.append(Recommendation(
                item_id     = item_uuid,
                name        = name,
                score       = float(score),
                sources     = {"collaborative": float(score)},
                explanation = build_explanation(
                    {"collaborative": float(score)},
                    name,
                    neighbour_count = n_neighbours,
                ),
            ))
        return results

class _NullCollaborativeRecommender(_BaseCollaborativeRecommender):
    def recommend(self, user_id: str, n: int = 3) -> list[Recommendation]:
        return []

    def interaction_count(self, user_id: str) -> int:
        return 0

class HybridRecommender:

    def __init__(
        self,
        content:       ContentRecommender,
        collaborative: _BaseCollaborativeRecommender,
        popularity:    PopularityRecommender,
        config:        RecommenderConfig,
        svd:           Optional[SVDRecommender] = None,
    ):
        self.content       = content
        self.collaborative = collaborative
        self.popularity    = popularity
        self.svd           = svd
        self.config        = config
        self.w_content     = config.weight_content
        self.w_collab      = config.weight_collaborative

    def recommend(self, user_id: str, item_id: str, n: int = 3) -> list[Recommendation]:
        interaction_count  = self.collaborative.interaction_count(user_id)
        w_content, w_collab = compute_dynamic_weights(interaction_count, self.config)

        logger.debug(
            "Dynamic weights for user=%s (interactions=%d): content=%.2f collab=%.2f",
            user_id, interaction_count, w_content, w_collab,
        )

        collab_recs  = self.collaborative.recommend(user_id, n=n * 2)
        content_recs = self.content.recommend(item_id, n=n * 2)

        cold_start_user = not collab_recs
        cold_start_item = not content_recs

        if cold_start_user:
            logger.info("Cold-start: unknown user_id=%s → using popularity.", user_id)
            collab_recs = self.popularity.recommend(n=n * 2)

        if cold_start_item:
            logger.info("Cold-start: unknown item_id=%s → using popularity.", item_id)
            content_recs = self.popularity.recommend(n=n * 2)

        score_map: dict[str, dict] = {}

        for rec in collab_recs:
            weight  = 1.0 if cold_start_user else w_collab
            weighted = rec.score * weight
            if weighted > 0:
                score_map.setdefault(rec.item_id, {})["collaborative"] = weighted

        for rec in content_recs:
            weight  = 1.0 if cold_start_item else w_content
            weighted = rec.score * weight
            if weighted > 0:
                score_map.setdefault(rec.item_id, {})["content"] = weighted

        combined: list[Recommendation] = []
        viewed_name = self._lookup_name(item_id)

        for iid, srcs in score_map.items():
            name        = self._lookup_name(iid)
            shared_tags = self.content.get_shared_tags(item_id, iid)
            explanation = build_explanation(
                srcs,
                name,
                viewed_item_name = viewed_name,
                shared_tags      = shared_tags,
                neighbour_count  = self.config.top_k_users,
                w_content        = w_content,
                w_collab         = w_collab,
            )
            combined.append(Recommendation(
                item_id     = iid,
                name        = name,
                score       = sum(srcs.values()),
                sources     = srcs,
                explanation = explanation,
            ))

        if not combined:
            logger.warning(
                "No recommendations for user=%s, item=%s → full popularity fallback.",
                user_id, item_id,
            )
            return self.popularity.recommend(n=n)

        if len(combined) > 1:
            max_s = max(r.score for r in combined)
            min_s = min(r.score for r in combined)
            for r in combined:
                r.score = (r.score - min_s) / (max_s - min_s) if max_s > min_s else 1.0

        combined.sort(key=lambda r: r.score, reverse=True)

        if not cold_start_user:
            combined = [r for r in combined if r.item_id != item_id]

        return combined[:n]

    def _lookup_name(self, item_id: str) -> str:
        try:
            return self.content.df.at[item_id, "name"]
        except KeyError:
            return item_id

def precision_at_k(recommended: list[str], relevant: list[str], k: int) -> float:
    top_k = recommended[:k]
    return len(set(top_k) & set(relevant)) / k if k else 0.0

def recall_at_k(recommended: list[str], relevant: list[str], k: int) -> float:
    top_k = recommended[:k]
    return len(set(top_k) & set(relevant)) / len(relevant) if relevant else 0.0

def build_engines_with_avg_ratings(
    products:    list[dict],
    ratings:     pd.DataFrame,
    config:      RecommenderConfig,
    avg_ratings: dict[str, float],
) -> HybridRecommender:
    if not products:
        raise ValueError("Cannot build engines: no products available.")

    validate_products(products)
    products_df = pd.DataFrame(products)

    content_rec    = ContentRecommender(products, avg_ratings)
    popularity_rec = PopularityRecommender(ratings, products_df)

    collab_rec: _BaseCollaborativeRecommender
    svd_rec: Optional[SVDRecommender] = None

    if not ratings.empty:
        validate_ratings(ratings)

        try:
            collab_rec = CollaborativeRecommender(ratings, products_df, config)
            logger.info("Collaborative engine (user-user) built successfully.")
        except ValueError as exc:
            logger.warning("Collaborative engine disabled: %s", exc)
            collab_rec = _NullCollaborativeRecommender()

        try:
            svd_rec = SVDRecommender(ratings, products_df, config)
            logger.info("SVD engine built successfully.")
        except ValueError as exc:
            logger.warning("SVD engine disabled: %s", exc)
            svd_rec = None
    else:
        logger.warning("No ratings — collaborative filtering and SVD disabled.")
        collab_rec = _NullCollaborativeRecommender()

    return HybridRecommender(content_rec, collab_rec, popularity_rec, config, svd=svd_rec)

def build_engines(
    products: list[dict],
    ratings:  pd.DataFrame,
    config:   RecommenderConfig,
) -> HybridRecommender:
    return build_engines_with_avg_ratings(products, ratings, config, avg_ratings={})