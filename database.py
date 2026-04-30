
from __future__ import annotations

import logging
import os
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()
logger = logging.getLogger(__name__)

INTERACTION_WEIGHTS: dict[str, float] = {
    "view":        1.0,
    "add_to_cart": 3.0,
    "purchase":    5.0,
}

def get_client(url: Optional[str] = None, key: Optional[str] = None) -> Client:
    url = url or os.environ.get("SUPABASE_URL")
    key = key or os.environ.get("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set")
    return create_client(url, key)

def fetch_products(client: Client, batch_size: int = 1000) -> list[dict]:
    all_products: list[dict] = []
    offset = 0

    while True:
        try:
            resp = (
                client.table("products")
                .select("id, name, description, category, product_tags!product_tags_product_id_fkey(tag)")
                .range(offset, offset + batch_size - 1)
                .execute()
            )
            batch = resp.data
        except Exception as exc:
            logger.error("Failed to fetch products (offset %d): %s", offset, exc)
            break

        if not batch:
            break

        for p in batch:
            tags  = [t["tag"] for t in p.pop("product_tags", [])]
            parts = [
                p.get("name")        or "",
                p.get("description") or "",
                p.get("category")    or "",
            ]
            p["rich_text"] = " ".join(filter(None, parts + tags))

        all_products.extend(batch)
        offset += batch_size

        if len(batch) < batch_size:
            break

    if not all_products:
        logger.warning("Products table is empty — no recommendations possible.")
    else:
        logger.info("Fetched %d products from Supabase.", len(all_products))

    return all_products

def fetch_ratings(client: Client) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["user_id", "item_id", "rating"])

    reviews_df = pd.DataFrame(columns=["user_id", "item_id", "rating"])
    try:
        resp = client.table("reviews").select("user_id, product_id, rating").execute()
        rows = resp.data
        if rows:
            reviews_df = (
                pd.DataFrame(rows)
                .rename(columns={"product_id": "item_id"})
                .dropna(subset=["user_id", "item_id", "rating"])
            )
            reviews_df["rating"] = reviews_df["rating"].astype(float)
            logger.info("Fetched %d reviews from Supabase.", len(reviews_df))
        else:
            logger.warning("Reviews table is empty — falling back to interactions only.")
    except Exception as exc:
        logger.error("Failed to fetch reviews: %s", exc)

    interactions_df = pd.DataFrame(columns=["user_id", "item_id", "rating"])
    try:
        resp = client.table("interactions").select("user_id, product_id, action").execute()
        rows = resp.data
        if rows:
            df = pd.DataFrame(rows).rename(columns={"product_id": "item_id"})
            df["rating"] = df["action"].map(INTERACTION_WEIGHTS)
            df = df.dropna(subset=["rating"])

            if not df.empty:
                df = df.sort_values("rating", ascending=False)
                df = df.drop_duplicates(subset=["user_id", "item_id"], keep="first")
                interactions_df = df[["user_id", "item_id", "rating"]].reset_index(drop=True)
                logger.info(
                    "Fetched %d synthetic ratings from interactions.", len(interactions_df)
                )
    except Exception as exc:
        logger.error("Failed to fetch interactions: %s", exc)

    if reviews_df.empty and interactions_df.empty:
        logger.warning("No ratings or interactions found — collaborative filtering disabled.")
        return empty

    if reviews_df.empty:
        return interactions_df

    if interactions_df.empty:
        return reviews_df[["user_id", "item_id", "rating"]].reset_index(drop=True)

    reviewed_pairs    = set(zip(reviews_df["user_id"], reviews_df["item_id"]))
    interaction_only  = interactions_df[
        ~interactions_df.apply(
            lambda row: (row["user_id"], row["item_id"]) in reviewed_pairs,
            axis=1,
        )
    ]

    combined = pd.concat(
        [reviews_df[["user_id", "item_id", "rating"]], interaction_only],
        ignore_index=True,
    )

    logger.info(
        "Final ratings: %d from reviews + %d from interactions only = %d total.",
        len(reviews_df), len(interaction_only), len(combined),
    )
    return combined

def fetch_avg_ratings(client: Client) -> dict[str, float]:
    try:
        resp    = client.table("reviews").select("product_id, rating").execute()
        reviews = pd.DataFrame(resp.data or [])
    except Exception as exc:
        logger.error("Failed to fetch reviews for avg ratings: %s", exc)
        reviews = pd.DataFrame(columns=["product_id", "rating"])

    try:
        resp         = client.table("interactions").select("product_id, action").execute()
        interactions = pd.DataFrame(resp.data or [])
        if not interactions.empty:
            interactions["rating"] = interactions["action"].map(INTERACTION_WEIGHTS)
            interactions = interactions.dropna(subset=["rating"])
        else:
            interactions = pd.DataFrame(columns=["product_id", "rating"])
    except Exception as exc:
        logger.error("Failed to fetch interactions for avg ratings: %s", exc)
        interactions = pd.DataFrame(columns=["product_id", "rating"])

    all_ratings = pd.concat(
        [reviews[["product_id", "rating"]], interactions[["product_id", "rating"]]],
        ignore_index=True,
    )

    if all_ratings.empty:
        return {}

    return all_ratings.groupby("product_id")["rating"].mean().to_dict()

def fetch_purchase_history(client: Client) -> pd.DataFrame:
    try:
        orders_resp = client.table("orders").select("id, user_id").execute()
        items_resp  = client.table("order_items").select("order_id, product_id").execute()

        orders_df = pd.DataFrame(orders_resp.data or [])
        items_df  = pd.DataFrame(items_resp.data or [])

        if orders_df.empty or items_df.empty:
            logger.warning("fetch_purchase_history: orders or order_items is empty.")
            return pd.DataFrame(columns=["user_id", "item_id", "source"])

        purchases = items_df.merge(orders_df, left_on="order_id", right_on="id")
        purchases = (
            purchases[["user_id", "product_id"]]
            .rename(columns={"product_id": "item_id"})
            .dropna()
        )
        purchases["source"] = "purchase"
        logger.info("Fetched %d purchase records for evaluation.", len(purchases))
        return purchases.reset_index(drop=True)

    except Exception as exc:
        logger.error("Failed to fetch purchase history: %s", exc)
        return pd.DataFrame(columns=["user_id", "item_id", "source"])

def upsert_recommendations(
    client: Client,
    user_id: str,
    item_id: str,
    recommendations: list[dict],
) -> None:
    if not recommendations:
        return

    rows = [
        {
            "user_id":     user_id,
            "item_id":     item_id,
            "recommended": r["recommended"],
            "score":       r["score"],
            "sources":     r["sources"],
        }
        for r in recommendations
    ]

    try:
        client.table("recommendations").upsert(rows).execute()
        logger.info(
            "Cached %d recommendations for user=%s item=%s.",
            len(rows), user_id, item_id,
        )
    except Exception as exc:
        logger.error("Cache upsert failed: %s", exc)

def fetch_cached_recommendations(
    client: Client,
    user_id: str,
    item_id: str,
) -> list[dict] | None:
    try:
        resp = (
            client.table("recommendations")
            .select("recommended, score, sources")
            .eq("user_id", user_id)
            .eq("item_id", item_id)
            .order("score", desc=True)
            .execute()
        )
        return resp.data if resp.data else None
    except Exception as exc:
        logger.error("Failed to fetch cached recommendations: %s", exc)
        return None