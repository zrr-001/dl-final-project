
import csv, json

CATEGORIES = ["Shirts & Tops", "Dresses", "Shoes", "Watches",
              "Coats & Jackets", "Headphones & Headsets"]
MIN_POS, MIN_NEG = 1000, 500

schema = {c: [] for c in CATEGORIES}
with open("data/label_stats.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        c = row["category"]
        if c in schema and int(row["pos"]) >= MIN_POS and int(row["neg"]) >= MIN_NEG:
            schema[c].append(row["attribute"])
            print(f"  keep  {c:25s} {row['attribute']:25s} pos={row['pos']:>7} neg={row['neg']:>5}")

with open("data/schema.json", "w", encoding="utf-8") as f:
    json.dump(schema, f, indent=2, ensure_ascii=False)
print("wrote data/schema.json:", {c: len(a) for c, a in schema.items()})
