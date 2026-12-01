
import collections, csv, json, os

LABEL_DIR = "MAVE/labels"
pos, neg = collections.Counter(), collections.Counter()
for fn, counter in [("mave_positives_labels.jsonl", pos), ("mave_negatives_labels.jsonl", neg)]:
    with open(os.path.join(LABEL_DIR, fn), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            for a in d["attributes"]:
                counter[(d["category"], a["key"])] += 1

os.makedirs("data", exist_ok=True)
pairs = sorted(set(pos) | set(neg), key=lambda p: -pos[p])
with open("data/label_stats.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["category", "attribute", "pos", "neg"])
    for c, k in pairs:
        w.writerow([c, k, pos[(c, k)], neg[(c, k)]])
print(f"wrote data/label_stats.csv with {len(pairs)} (category, attribute) pairs")
