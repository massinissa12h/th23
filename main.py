
from __future__ import annotations

import asyncio
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from typing import Annotated, Optional

import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import database as db
import recommender as rec

logger = logging.getLogger(__name__)

class Settings:
    def __init__(self):
        self.supabase_url               = os.getenv("SUPABASE_URL")
        self.supabase_key               = os.getenv("SUPABASE_KEY")
        self.api_key                    = os.getenv("API_KEY", "dev-key-change-me")
        self.retrain_cooldown_seconds   = int(os.getenv("RETRAIN_COOLDOWN_SECONDS", "30"))
        self.rate_limit_requests        = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))
        self.rate_limit_window_seconds  = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
        self.max_recommendations        = int(os.getenv("MAX_RECOMMENDATIONS", "50"))

        if not self.supabase_url or not self.supabase_key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set")

settings = Settings()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window       = window_seconds
        self._history: dict[str, list[float]] = {}
        self._lock = asyncio.Lock()

    async def is_allowed(self, key: str) -> bool:
        now = time.time()
        async with self._lock:
            history = self._history.get(key, [])
            history = [t for t in history if now - t < self.window]
            if len(history) >= self.max_requests:
                self._history[key] = history
                return False
            history.append(now)
            self._history[key] = history
            return True

rate_limiter = SlidingWindowRateLimiter(
    settings.rate_limit_requests,
    settings.rate_limit_window_seconds,
)

async def verify_api_key(x_api_key: Annotated[str, Header(..., alias="X-API-Key")]):
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return x_api_key

_state: dict = {
    "hybrid":       None,
    "client":       None,
    "last_retrain": 0.0,
    "retrain_lock": asyncio.Lock(),
    "executor":     None,
}

CONFIG = rec.RecommenderConfig(
    top_k_users              = 2,
    min_ratings_per_user     = 2,
    weight_content           = 0.9,
    weight_collaborative     = 0.1,
    svd_factors              = 20,
    default_n                = 3,
    cold_start_threshold     = 3,
    warm_threshold           = 10,
)

def _build_engines_sync(
    products:    list[dict],
    ratings_dict: list[dict],
    avg_ratings: dict[str, float],
) -> rec.HybridRecommender:
    ratings = pd.DataFrame(ratings_dict) if ratings_dict else pd.DataFrame(
        columns=["user_id", "item_id", "rating"]
    )
    return rec.build_engines_with_avg_ratings(products, ratings, CONFIG, avg_ratings)

async def _retrain() -> None:
    async with _state["retrain_lock"]:
        now = time.time()
        if now - _state["last_retrain"] < settings.retrain_cooldown_seconds:
            logger.debug("Retrain skipped: within cooldown window.")
            return

        client = _state.get("client")
        if client is None:
            logger.warning("Retrain skipped: no Supabase client.")
            return

        try:
            logger.info("Starting model retrain...")
            products     = await asyncio.to_thread(db.fetch_products, client)
            ratings_df   = await asyncio.to_thread(db.fetch_ratings, client)
            ratings_dict = ratings_df.to_dict("records") if not ratings_df.empty else []
            avg_ratings  = await asyncio.to_thread(db.fetch_avg_ratings, client)

            loop   = asyncio.get_running_loop()
            hybrid = await loop.run_in_executor(
                _state["executor"],
                _build_engines_sync,
                products,
                ratings_dict,
                avg_ratings,
            )

            _state["hybrid"]       = hybrid
            _state["last_retrain"] = time.time()
            logger.info("Model retrained successfully.")
        except Exception as exc:
            logger.error("Retrain failed: %s", exc, exc_info=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up...")
    _state["client"]   = db.get_client(settings.supabase_url, settings.supabase_key)
    _state["executor"] = ProcessPoolExecutor(max_workers=1)
    await _retrain()
    yield
    logger.info("Shutting down...")
    if _state["executor"]:
        _state["executor"].shutdown(wait=True)

app = FastAPI(
    title="Hybrid Recommender API",
    version="3.0.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def production_middleware(request: Request, call_next):
    if request.url.path != "/health":
        client_ip = request.client.host if request.client else "unknown"
        allowed   = await rate_limiter.is_allowed(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again later."},
            )

    start    = time.time()
    response = await call_next(request)
    duration = (time.time() - start) * 1000
    logger.info(
        "%s %s — %d — %.2fms",
        request.method, request.url.path, response.status_code, duration,
    )
    return response

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error(
        "Unhandled exception at %s %s: %s",
        request.method, request.url.path, exc, exc_info=True,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )

class InteractionIn(BaseModel):
    user_id:    str
    product_id: str
    action:     str

class RecommendationOut(BaseModel):
    item_id:     str
    name:        str
    score:       float
    sources:     dict
    explanation: str

class HomepageOut(BaseModel):
    item_id:      str
    name:         str
    score:        float
    sources:      dict
    personalised: bool
    explanation:  str

class HealthOut(BaseModel):
    status:       str
    model_ready:  bool
    last_retrain: float | None
    uptime_hint:  str
    svd_ready:    bool

class EvaluationOut(BaseModel):
    precision_at_k:       dict[str, float]
    map_at_k:             dict[str, float]
    recall_at_k:          dict[str, float]
    novelty:              float
    intra_list_diversity: float
    coverage:             float
    n_users_evaluated:    int
    notes:                list[str]

class ModelComparisonOut(BaseModel):
    hybrid: EvaluationOut
    svd:    Optional[EvaluationOut]
    report: str

@app.get("/health", response_model=HealthOut)
def health():
    hybrid = _state.get("hybrid")
    last   = _state.get("last_retrain")
    return {
        "status":       "ok",
        "model_ready":  hybrid is not None,
        "last_retrain": last,
        "uptime_hint":  f"{int(time.time() - last)}s ago" if last else "never",
        "svd_ready":    hybrid is not None and hybrid.svd is not None,
    }

@app.get("/homepage", response_model=list[HomepageOut], dependencies=[Depends(verify_api_key)])
async def homepage(
    n: int = Query(3, ge=1, le=settings.max_recommendations),
    user_id: Optional[str] = Query(None, description="UUID of the user (optional)"),
):
    hybrid = _state["hybrid"]

    if hybrid is None:
        raise HTTPException(status_code=503, detail="Model not ready yet.")

    if user_id is None:
        recs = hybrid.popularity.recommend(n=n)
        return [
            HomepageOut(
                item_id      = r.item_id,
                name         = r.name,
                score        = r.score,
                sources      = r.sources,
                personalised = False,
                explanation  = r.explanation,
            )
            for r in recs
        ]

    collab_recs = hybrid.collaborative.recommend(user_id=user_id, n=n)

    if collab_recs:
        max_s = max(r.score for r in collab_recs)
        min_s = min(r.score for r in collab_recs)
        for r in collab_recs:
            normalised  = (r.score - min_s) / (max_s - min_s) if max_s > min_s else 1.0
            r.score     = normalised
            r.sources   = {"collaborative": normalised}

        collab_recs = [r for r in collab_recs if r.score > 0]

        if len(collab_recs) < n:
            already_shown = [r.item_id for r in collab_recs]
            filler        = hybrid.popularity.recommend(
                exclude_ids = already_shown,
                n           = n - len(collab_recs),
            )
            collab_recs += filler

        return [
            HomepageOut(
                item_id      = r.item_id,
                name         = r.name,
                score        = r.score,
                sources      = r.sources,
                personalised = "popularity" not in r.sources,
                explanation  = r.explanation,
            )
            for r in collab_recs
        ]

    logger.info("Homepage: unknown or new user_id=%s → popularity fallback.", user_id)
    recs = hybrid.popularity.recommend(n=n)
    return [
        HomepageOut(
            item_id      = r.item_id,
            name         = r.name,
            score        = r.score,
            sources      = r.sources,
            personalised = False,
            explanation  = r.explanation,
        )
        for r in recs
    ]

@app.get("/recommend", response_model=list[RecommendationOut], dependencies=[Depends(verify_api_key)])
async def recommend(
    user_id: str  = Query(..., description="UUID of the user"),
    item_id: str  = Query(..., description="UUID of the product being viewed"),
    n:       int  = Query(3, ge=1, le=settings.max_recommendations),
    refresh: bool = Query(False, description="Bypass cache and recompute"),
):
    client = _state["client"]
    hybrid = _state["hybrid"]

    if hybrid is None:
        raise HTTPException(status_code=503, detail="Model not ready yet.")

    if not refresh:
        cached = await asyncio.to_thread(
            db.fetch_cached_recommendations, client, user_id, item_id
        )
        if cached:
            logger.info("Cache hit for user=%s item=%s", user_id, item_id)
            return [
                RecommendationOut(
                    item_id     = r["recommended"],
                    name        = hybrid._lookup_name(r["recommended"]),
                    score       = r["score"],
                    sources     = r["sources"],
                    explanation = r.get("explanation", ""),
                )
                for r in cached[:n]
            ]

    results = hybrid.recommend(user_id=user_id, item_id=item_id, n=n)

    await asyncio.to_thread(
        db.upsert_recommendations,
        client,
        user_id,
        item_id,
        [
            {
                "recommended": r.item_id,
                "score":       r.score,
                "sources":     r.sources,
                "explanation": r.explanation,
            }
            for r in results
        ],
    )

    return [
        RecommendationOut(
            item_id     = r.item_id,
            name        = r.name,
            score       = r.score,
            sources     = r.sources,
            explanation = r.explanation,
        )
        for r in results
    ]

def _insert_interaction_sync(client, user_id: str, product_id: str, action: str):
    try:
        resp = client.table("interactions").insert({
            "user_id":    user_id,
            "product_id": product_id,
            "action":     action,
        }).execute()
        logger.info(
            "Inserted interaction: user=%s product=%s action=%s",
            user_id, product_id, action,
        )
        return resp
    except Exception as exc:
        logger.error("Supabase insert failed: %s", exc, exc_info=True)
        raise

@app.post("/ratings", status_code=202, dependencies=[Depends(verify_api_key)])
async def add_interaction(
    interaction: InteractionIn,
    background_tasks: BackgroundTasks,
):
    client = _state["client"]

    if interaction.action not in db.INTERACTION_WEIGHTS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unknown action '{interaction.action}'. "
                f"Valid: {list(db.INTERACTION_WEIGHTS.keys())}"
            ),
        )

    try:
        await asyncio.to_thread(
            _insert_interaction_sync,
            client,
            interaction.user_id,
            interaction.product_id,
            interaction.action,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Database insert failed: {str(exc)}")

    background_tasks.add_task(_retrain)

    return {"detail": "Interaction recorded. Model update scheduled."}

@app.post("/retrain", status_code=200, dependencies=[Depends(verify_api_key)])
async def manual_retrain():
    await _retrain()
    if _state["hybrid"] is None:
        raise HTTPException(status_code=500, detail="Retrain failed — check logs.")
    return {"detail": "Model retrained successfully."}

@app.post("/evaluate", response_model=EvaluationOut, dependencies=[Depends(verify_api_key)])
async def evaluate_model(
    ks: str = Query("3,5,10", description="Comma-separated K values, e.g. '3,5,10'"),
):
    from evaluation import build_ground_truth, run_evaluation

    hybrid = _state["hybrid"]
    client = _state["client"]

    if hybrid is None:
        raise HTTPException(status_code=503, detail="Model not ready.")

    k_values = [int(k.strip()) for k in ks.split(",") if k.strip().isdigit()]
    if not k_values:
        raise HTTPException(status_code=422, detail="Invalid ks parameter.")

    ratings  = await asyncio.to_thread(db.fetch_ratings, client)
    gt       = await asyncio.to_thread(build_ground_truth, client)
    products = await asyncio.to_thread(db.fetch_products, client)
    prod_ids = [p["id"] for p in products]

    def recommend_fn(user_id: str, item_id: str) -> list[str]:
        return [r.item_id for r in hybrid.recommend(user_id, item_id, n=max(k_values))]

    result = await asyncio.to_thread(
        run_evaluation,
        recommend_fn,
        ratings,
        gt,
        prod_ids,
        hybrid.content.tfidf_matrix,
        hybrid.content.item_to_idx,
        k_values,
    )

    logger.info("\n%s", result.report())

    return EvaluationOut(
        precision_at_k       = {str(k): v for k, v in result.precision_at_k.items()},
        map_at_k             = {str(k): v for k, v in result.map_at_k.items()},
        recall_at_k          = {str(k): v for k, v in result.recall_at_k.items()},
        novelty              = result.novelty,
        intra_list_diversity = result.intra_list_diversity,
        coverage             = result.coverage,
        n_users_evaluated    = result.n_users_evaluated,
        notes                = result.notes,
    )

@app.post("/evaluate/compare", response_model=ModelComparisonOut, dependencies=[Depends(verify_api_key)])
async def compare_models(
    ks: str = Query("3,5,10", description="Comma-separated K values"),
):
    from evaluation import build_ground_truth, run_evaluation, compare_models as fmt_compare

    hybrid = _state["hybrid"]
    client = _state["client"]

    if hybrid is None:
        raise HTTPException(status_code=503, detail="Model not ready.")

    k_values = [int(k.strip()) for k in ks.split(",") if k.strip().isdigit()]
    if not k_values:
        raise HTTPException(status_code=422, detail="Invalid ks parameter.")

    ratings  = await asyncio.to_thread(db.fetch_ratings, client)
    gt       = await asyncio.to_thread(build_ground_truth, client)
    products = await asyncio.to_thread(db.fetch_products, client)
    prod_ids = [p["id"] for p in products]

    def hybrid_recommend_fn(user_id: str, item_id: str) -> list[str]:
        return [r.item_id for r in hybrid.recommend(user_id, item_id, n=max(k_values))]

    hybrid_result = await asyncio.to_thread(
        run_evaluation,
        hybrid_recommend_fn,
        ratings,
        gt,
        prod_ids,
        hybrid.content.tfidf_matrix,
        hybrid.content.item_to_idx,
        k_values,
    )

    svd_result = None
    if hybrid.svd is not None:
        def svd_recommend_fn(user_id: str, item_id: str) -> list[str]:
            return [r.item_id for r in hybrid.svd.recommend(user_id, n=max(k_values))]

        svd_result = await asyncio.to_thread(
            run_evaluation,
            svd_recommend_fn,
            ratings,
            gt,
            prod_ids,
            None,
            None,
            k_values,
        )
    else:
        logger.warning("SVD engine not available — skipping SVD evaluation.")

    models_dict = {"Hybrid (TF-IDF + User-User)": hybrid_result}
    if svd_result:
        models_dict["SVD (Matrix Factorisation)"] = svd_result

    k_for_report = k_values[1] if len(k_values) > 1 else k_values[0]
    report       = fmt_compare(models_dict, k=k_for_report)
    logger.info("\n%s", report)

    def to_out(r) -> EvaluationOut:
        return EvaluationOut(
            precision_at_k       = {str(k): v for k, v in r.precision_at_k.items()},
            map_at_k             = {str(k): v for k, v in r.map_at_k.items()},
            recall_at_k          = {str(k): v for k, v in r.recall_at_k.items()},
            novelty              = r.novelty,
            intra_list_diversity = r.intra_list_diversity,
            coverage             = r.coverage,
            n_users_evaluated    = r.n_users_evaluated,
            notes                = r.notes,
        )

    return ModelComparisonOut(
        hybrid = to_out(hybrid_result),
        svd    = to_out(svd_result) if svd_result else None,
        report = report,
    )

