
import json, sys
sys.path.insert(0, "src")
from prompts import build_messages
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EXAMPLE_ID = "B00JUKSRFQ"          

tok = AutoTokenizer.from_pretrained(MODEL)

def n_tokens(text):
    return len(tok(text, add_special_tokens=False)["input_ids"])

def render(messages, add_generation_prompt):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)

records = [json.loads(l) for l in open("data/train.jsonl", encoding="utf-8")]

# ---- 1. What the model actually sees ----
ex = next((r for r in records if r["id"] == EXAMPLE_ID), records[0])
print("=" * 30, "TRAINING string (system + user + assistant)", "=" * 30)
print(render(build_messages(ex, with_answer=True), add_generation_prompt=False))
print("=" * 30, "INFERENCE string (system + user, model continues)", "=" * 30)
print(render(build_messages(ex, with_answer=False), add_generation_prompt=True))

# ---- 2. Token lengths over the training set ----
full, prompt, answer = [], [], []
for r in records:
    p = n_tokens(render(build_messages(r, with_answer=False), add_generation_prompt=True))
    f = n_tokens(render(build_messages(r, with_answer=True), add_generation_prompt=False))
    full.append(f); prompt.append(p); answer.append(f - p)

def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * q))]

lines = ["# Token statistics (train set, Qwen2.5 tokenizer)", "",
         "| | median | 90% | 95% | 99% | max |", "|---|---|---|---|---|---|"]
for name, xs in [("full training example", full), ("prompt only", prompt), ("answer (JSON + end token)", answer)]:
    lines.append(f"| {name} | {pct(xs, .5)} | {pct(xs, .9)} | {pct(xs, .95)} | {pct(xs, .99)} | {max(xs)} |")
lines += ["", "| max_seq_length | examples that would be cut |", "|---|---|"]
for L in (256, 384, 512, 768, 1024):
    cut = sum(x > L for x in full)
    lines.append(f"| {L} | {cut} ({cut / len(full):.1%}) |")
report = "\n".join(lines)
print(report)
open("data/token_stats.md", "w", encoding="utf-8").write(report + "\n")
print("\nwrote data/token_stats.md")
