"""Score a file of raw model outputs against data/test.jsonl.

Usage (from the project folder):
    python scripts/08_evaluate.py results/baseline_test_raw.jsonl
Writes  results/<name>_metrics.json  and  results/<name>_errors.jsonl
"""
import json, os, sys
sys.path.insert(0, "src")
from metrics import evaluate

raw_path = sys.argv[1]
gold_path = sys.argv[2] if len(sys.argv) > 2 else "data/test.jsonl"
records = [json.loads(l) for l in open(gold_path, encoding="utf-8")]
raw = {}
for l in open(raw_path, encoding="utf-8"):
    d = json.loads(l)
    raw[d["id"]] = d["raw_output"]

result, errors = evaluate(records, raw)
stem = os.path.splitext(raw_path)[0].removesuffix("_raw")
json.dump(result, open(stem + "_metrics.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
with open(stem + "_errors.jsonl", "w", encoding="utf-8") as f:
    for e in errors:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")

print(f"products: {result['n_products']}   attribute slots: {result['n_slots']}\n")
print(f"{'':28s}{'precision':>10s}{'recall':>10s}{'F1':>10s}")
for m in ("exact", "normalized"):
    r = result[m]
    print(f"{m + ' match':28s}{r['precision']:>10.1%}{r['recall']:>10.1%}{r['f1']:>10.1%}")
print(f"\ntoken-F1 (partial credit, slots with a value): {result['token_f1_on_valued_slots']:.1%}")
print(f"null accuracy (said null when gold is null):    {result['null_accuracy']:.1%}")
print(f"hallucination rate (invented a value):          {result['hallucination_rate']:.1%}")
print("\nformat:")
for k, v in result["format"].items():
    print(f"  {k:24s}{v:.1%}")
print("\nper category (normalized F1):")
for c, r in result["per_category_normalized"].items():
    print(f"  {c:24s}{r['f1']:.1%}")
print("\nerror counts:", result["error_counts"])
print(f"\nwrote {stem}_metrics.json and {stem}_errors.jsonl")
