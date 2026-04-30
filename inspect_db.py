import database as db

client = db.get_client()

products = client.table("products").select("*").execute().data
print(f"Nombre de produits : {len(products)}")

reviews = client.table("reviews").select("*").execute().data
print(f"Nombre de reviews : {len(reviews)}")

interactions = client.table("interactions").select("*").execute().data
print(f"Nombre d'interactions : {len(interactions)}")