"""
Outputs (both are inputs for the official MAVE cleaning script):
  data/meta_subset.json            metadata lines of the candidate ASINs only
  data/candidate_labels_stub.jsonl one {"id", "category", "attributes": []} line per candidate
"""
import gzip, json, sys, time

META = "MAVE/All_Amazon_Meta.json.gz"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None   
ASIN_KEY = b'"asin": "'

def open_meta(path):
    # Our download is gzip-compressed twice; handle both single and double gzip.
    with gzip.open(path, "rb") as g:
        double = g.read(2) == b"\x1f\x8b"
    outer = gzip.open(path, "rb")
    return gzip.open(outer, "rb") if double else outer

cands = [json.loads(l) for l in open("data/candidates.jsonl", encoding="utf-8")]
wanted = {c["id"] for c in cands}

with open("data/candidate_labels_stub.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for c in cands:
        f.write(json.dumps({"id": c["id"], "category": c["category"], "attributes": []}) + "\n")

found, n, t0 = set(), 0, time.time()
with open_meta(META) as meta, open("data/meta_subset.json", "wb") as out:
    for line in meta:
        n += 1
        i = line.find(ASIN_KEY)
        if i >= 0:
            start = i + len(ASIN_KEY)
            asin = line[start:line.find(b'"', start)].decode("utf-8", "ignore")
            if asin in wanted:
                out.write(line.rstrip(b"\r\n") + b"\n")   # duplicates are kept; the official script dedupes
                found.add(asin)
        if n % 1_000_000 == 0:
            print(f"  scanned {n:,} lines, found {len(found):,}/{len(wanted):,}  ({time.time() - t0:.0f}s)", flush=True)
        if LIMIT and n >= LIMIT:
            break

print(f"done: scanned {n:,} lines in {time.time() - t0:.0f}s")
print(f"found {len(found):,} of {len(wanted):,} candidate ASINs ({len(found) / len(wanted):.1%}) -> data/meta_subset.json")
