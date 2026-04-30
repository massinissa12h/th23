import database as db
import recommender as rec

client = db.get_client()

products = db.fetch_products(client)
ratings = db.fetch_ratings(client)
avg_ratings = db.fetch_avg_ratings(client)

config = rec.RecommenderConfig()
hybrid = rec.build_engines_with_avg_ratings(products, ratings, config, avg_ratings)

user_id_alice = "00000000-0000-0000-0000-000000000001"
item_id_gaming_mouse = "00000000-0000-0000-0001-000000000004"
n = 6

print("=== TEST ALICE REGARDE GAMING MOUSE (PRODUIT INCONNU) ===")
results = hybrid.recommend(user_id=user_id_alice, item_id=item_id_gaming_mouse, n=n)

for i, r in enumerate(results, 1):
    print(f"{i}. {r.name} (score: {r.score:.3f}, sources: {r.sources})")