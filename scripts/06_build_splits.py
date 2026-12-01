"""
Inputs : data/candidates.jsonl, data/texts.jsonl (output of the official MAVE cleaning script)
Outputs: data/train.jsonl, data/val.jsonl, data/test.jsonl, data/stats.md
"""
import collections, json, random

SEED = 42
PER_CATEGORY = 2000                 # 6 categories x 2000 = 12,000
VAL_SHARE = TEST_SHARE = 1 / 12     # -> ~10,000 / 1,000 / 1,000

random.seed(SEED)
texts = {}
with open("data/texts.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        texts[d["id"]] = d["paragraphs"]

by_cat = collections.defaultdict(list)
missing = 0
with open("data/candidates.jsonl", encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        if c["id"] not in texts:
            missing += 1
            continue
        c["paragraphs"] = texts[c["id"]]
        by_cat[c["category"]].append(c)
print(f"candidates without text (dropped): {missing}")

splits = {"train": [], "val": [], "test": []}
for cat in sorted(by_cat):
    recs = by_cat[cat]                  # candidates.jsonl is already shuffled with a fixed seed
    if len(recs) < PER_CATEGORY:
        print(f"  [warn] {cat}: only {len(recs)} products with text (wanted {PER_CATEGORY})")
    recs = recs[:PER_CATEGORY]
    n_val, n_test = round(len(recs) * VAL_SHARE), round(len(recs) * TEST_SHARE)
    splits["test"] += recs[:n_test]
    splits["val"] += recs[n_test:n_test + n_val]
    splits["train"] += recs[n_test + n_val:]

for name, recs in splits.items():
    random.shuffle(recs)
    with open(f"data/{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote data/{name}.jsonl  ({len(recs):,} products)")

# ---- statistics for the report ----
lines = ["# Dataset statistics", ""]
lines += ["| split | products | attribute slots | null share | multi-attribute products |", "|---|---|---|---|---|"]
for name, recs in splits.items():
    slots = sum(len(r["attributes"]) for r in recs)
    nulls = sum(v is None for r in recs for v in r["target"].values())
    multi = sum(len(r["attributes"]) >= 2 for r in recs)
    lines.append(f"| {name} | {len(recs):,} | {slots:,} | {nulls / max(slots, 1):.1%} | {multi / max(len(recs), 1):.1%} |")

lines += ["", "## Per category / attribute (all splits)", "",
          "| category | attribute | with value | null |", "|---|---|---|---|"]
counts = collections.defaultdict(lambda: [0, 0])
for recs in splits.values():
    for r in recs:
        for k, v in r["target"].items():
            counts[(r["category"], k)][v is None] += 1
for (cat, k), (pos, neg) in sorted(counts.items()):
    lines.append(f"| {cat} | {k} | {pos} | {neg} |")

lens = sorted(len(" ".join(p["text"] for p in r["paragraphs"]).split()) for recs in splits.values() for r in recs)
lines += ["", f"Text length (words): median {lens[len(lens) // 2]}, 90th pct {lens[int(len(lens) * .9)]}, max {lens[-1]}"]
with open("data/stats.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("wrote data/stats.md")
