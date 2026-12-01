"""Evaluation for JSON attribute extraction.

Unit of evaluation = one "slot" = (product, requested attribute).
For every slot we compare the predicted value with the gold value(s):

  gold has value, pred correct            -> TP
  gold has value, pred wrong value        -> FP + FN   (said something, but wrong)
  gold has value, pred null / missing     -> FN        (missed it)
  gold null,      pred has value          -> FP        (hallucination)
  gold null,      pred null / missing     -> TN        (correctly said "not mentioned")

Precision = TP / (TP + FP)   Recall = TP / (TP + FN)   F1 = harmonic mean
Three ways to decide "correct": exact string, normalized string, token-F1 (partial credit).
"""
import json
import re
from collections import Counter, defaultdict

INVALID = object()      # marker: value exists but is not a string/null, or its key was duplicated


# ---------- 1. parsing the raw model output ----------
def parse_output(raw):
    """Return (dict_or_None, info). Never raises."""
    info = {"parse_error": False, "duplicate_keys": set()}
    text = raw.strip()
    if text.startswith("```"):                       # tolerate ```json ... ``` fences
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)

    def keep_duplicates(pairs):
        seen = Counter(k for k, _ in pairs)
        info["duplicate_keys"] |= {k for k, n in seen.items() if n > 1}
        return dict(pairs)

    try:
        obj = json.loads(text, object_pairs_hook=keep_duplicates)
    except json.JSONDecodeError:
        info["parse_error"] = True
        return None, info
    if not isinstance(obj, dict):
        info["parse_error"] = True
        return None, info
    return obj, info


def predicted_value(obj, info, key):
    """None = model said null or omitted the key; INVALID = unusable value; else the string."""
    if obj is None or key not in obj:
        return None
    if key in info["duplicate_keys"]:
        return INVALID
    v = obj[key]
    if v is None:
        return None
    if isinstance(v, str):
        return v if v.strip() else None
    return INVALID                                   # dict / list / number / bool


# ---------- 2. comparing strings ----------
def normalize(s):
    s = s.lower().replace("-", " ").replace("_", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,;:!?\"'()[]{}")


def token_f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def is_match(pred, golds, mode):
    if mode == "exact":
        return pred in golds
    if mode == "normalized":
        return normalize(pred) in {normalize(g) for g in golds}
    raise ValueError(mode)


# ---------- 3. scoring a whole run ----------
def _prf(c):
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def evaluate(records, raw_outputs):
    """records: test.jsonl records; raw_outputs: {id: raw model string}."""
    modes = ("exact", "normalized")
    counts = {m: Counter() for m in modes}
    by_cat = {m: defaultdict(Counter) for m in modes}
    by_attr = defaultdict(Counter)                    # normalized mode, per (category, attribute)
    fmt = Counter()
    soft_scores = []
    errors = []                                       # per-slot details for error analysis

    for r in records:
        raw = raw_outputs.get(r["id"], "")
        obj, info = parse_output(raw)
        fmt["outputs"] += 1
        fmt["parse_error"] += info["parse_error"]
        if obj is not None:
            requested = set(r["attributes"])
            fmt["extra_keys"] += bool(set(obj) - requested)
            fmt["missing_keys"] += bool(requested - set(obj))
            fmt["duplicate_keys"] += bool(info["duplicate_keys"])
            fmt["perfect_format"] += (set(obj) == requested and not info["duplicate_keys"]
                                      and all(v is None or isinstance(v, str) for v in obj.values()))

        for key in r["attributes"]:
            golds = r["gold_values"][key]             # None or list of strings
            pred = predicted_value(obj, info, key)
            fmt["slots"] += 1
            fmt["invalid_value"] += pred is INVALID
            pred_has_value = pred is not None
            for m in modes:
                if golds is None:
                    outcome = "fp" if pred_has_value else "tn"
                elif not pred_has_value:
                    outcome = "fn"
                elif pred is not INVALID and is_match(pred, golds, m):
                    outcome = "tp"
                else:
                    outcome = "wrong"                 # counts as fp + fn
                for c in (counts[m], by_cat[m][r["category"]]):
                    if outcome == "wrong":
                        c["fp"] += 1; c["fn"] += 1
                    else:
                        c[outcome] += 1
                if m == "normalized":
                    a = by_attr[(r["category"], key)]
                    a["n"] += 1
                    a["correct"] += outcome in ("tp", "tn")
                    if outcome != "tp" and outcome != "tn":
                        errors.append({"id": r["id"], "category": r["category"], "attribute": key,
                                       "gold": golds, "pred": "<invalid>" if pred is INVALID else pred,
                                       "type": {"fp": "hallucination", "fn": "missed",
                                                "wrong": "wrong_value"}[outcome]})
            if golds is not None:                     # partial credit only where a value exists
                soft_scores.append(0.0 if pred is None or pred is INVALID
                                   else max(token_f1(pred, g) for g in golds))

    norm = counts["normalized"]
    null_slots = norm["tn"] + sum(1 for e in errors if e["type"] == "hallucination")
    result = {
        "n_products": fmt["outputs"], "n_slots": fmt["slots"],
        "exact": _prf(counts["exact"]),
        "normalized": _prf(norm),
        "token_f1_on_valued_slots": round(sum(soft_scores) / max(len(soft_scores), 1), 4),
        "null_accuracy": round(norm["tn"] / max(null_slots, 1), 4),
        "hallucination_rate": round(1 - norm["tn"] / max(null_slots, 1), 4),
        "format": {
            "parse_error_rate": round(fmt["parse_error"] / fmt["outputs"], 4),
            "perfect_format_rate": round(fmt["perfect_format"] / fmt["outputs"], 4),
            "extra_keys_rate": round(fmt["extra_keys"] / fmt["outputs"], 4),
            "missing_keys_rate": round(fmt["missing_keys"] / fmt["outputs"], 4),
            "duplicate_keys_rate": round(fmt["duplicate_keys"] / fmt["outputs"], 4),
            "invalid_value_rate": round(fmt["invalid_value"] / fmt["slots"], 4),
        },
        "per_category_normalized": {c: _prf(v) for c, v in sorted(by_cat["normalized"].items())},
        "per_attribute_accuracy": {f"{c} | {k}": round(v["correct"] / v["n"], 4)
                                   for (c, k), v in sorted(by_attr.items())},
        "error_counts": dict(Counter(e["type"] for e in errors)),
    }
    return result, errors
