
import json, os

LABEL_DIR = "MAVE/labels"
schema = json.load(open("data/schema.json", encoding="utf-8"))
products = {}   # id -> {"category": ..., "labels": {attr: [values] or None}}

def load(fn, is_negative):
    with open(os.path.join(LABEL_DIR, fn), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            cat = d["category"]
            if cat not in schema:
                continue
            for a in d["attributes"]:
                if a["key"] not in schema[cat]:
                    continue
                p = products.setdefault(d["id"], {"category": cat, "labels": {}})
                if is_negative:
                    p["labels"].setdefault(a["key"], None)      # positive label wins if both exist
                else:
                    ev = sorted(a["evidences"], key=lambda e: (e["pid"], e["begin"]))
                    values = list(dict.fromkeys(e["value"] for e in ev))  # unique, earliest first
                    p["labels"][a["key"]] = values

load("mave_positives_labels.jsonl", is_negative=False)
load("mave_negatives_labels.jsonl", is_negative=True)

n = 0
with open("data/merged_labels.jsonl", "w", encoding="utf-8") as out:
    for pid, p in products.items():
        attrs = sorted(p["labels"])
        if not attrs:
            continue
        rec = {"id": pid, "category": p["category"], "attributes": attrs,
               "target": {k: (p["labels"][k][0] if p["labels"][k] else None) for k in attrs},
               "gold_values": {k: p["labels"][k] for k in attrs}}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
print(f"wrote data/merged_labels.jsonl with {n:,} products")
