
import collections, json, random

SEED = 42
PER_CATEGORY = 2700      # 6 categories x 2700 ~= 16k (final 12k + ~30% buffer)
NULL_TARGET = 0.30       # target share of null attribute slots
MULTI_SHARE = 0.60       # target share of products with >= 2 attributes
ATTR_CAP = 0.50          # one attribute may appear in at most 50% of a category's products

random.seed(SEED)
by_cat = collections.defaultdict(list)
with open("data/merged_labels.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        by_cat[r["category"]].append(r)

selected = []
for cat in sorted(by_cat):
    recs = by_cat[cat]
    random.shuffle(recs)
    pools = collections.defaultdict(list)   # (is_multi, has_null) -> records
    for r in recs:
        pools[(len(r["attributes"]) >= 2, None in r["target"].values())].append(r)

    chosen, attr_count = [], collections.Counter()
    slots = null_slots = multi = 0
    cap = int(PER_CATEGORY * ATTR_CAP)
    while len(chosen) < PER_CATEGORY:
        want_multi = multi < MULTI_SHARE * (len(chosen) + 1)
        want_null = slots == 0 or null_slots / slots < NULL_TARGET
        order = [(want_multi, want_null), (want_multi, not want_null),
                 (not want_multi, want_null), (not want_multi, not want_null)]
        picked = None
        for key in order:
            pool = pools[key]
            while pool:
                r = pool.pop()
                if all(attr_count[a] < cap for a in r["attributes"]):
                    picked = r
                    break
            if picked:
                break
        if picked is None:
            print(f"  [warn] {cat}: ran out of products at {len(chosen)}")
            break
        chosen.append(picked)
        attr_count.update(picked["attributes"])
        slots += len(picked["attributes"])
        null_slots += sum(v is None for v in picked["target"].values())
        multi += len(picked["attributes"]) >= 2
    print(f"{cat:25s} n={len(chosen):5d}  null={null_slots/slots:.0%}  multi-attr={multi/len(chosen):.0%}  "
          + ", ".join(f"{a}:{c}" for a, c in attr_count.most_common()))
    selected.extend(chosen)

random.shuffle(selected)
with open("data/candidates.jsonl", "w", encoding="utf-8") as f:
    for r in selected:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open("data/candidate_asins.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(r["id"] for r in selected) + "\n")
print(f"wrote {len(selected):,} candidates -> data/candidates.jsonl, data/candidate_asins.txt")
