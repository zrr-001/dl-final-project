"""Prompt template for instruction-style product attribute extraction.

The SAME template is used for the zero-shot baseline, LoRA training and evaluation.
"""
import json

SYSTEM_PROMPT = "You are a product attribute extraction system. Reply with a single JSON object only."

INSTRUCTION = (
    "Return a JSON object whose keys are exactly the attributes above, in the same order.\n"
    "For each attribute, copy the value exactly as it appears in the product text.\n"
    "If the text does not mention the attribute, use null."
)

# Amazon boilerplate lines that never describe product attributes (decision 4).
NOISE_PREFIXES = (
    "ASIN:", "Average Customer Review:", "Date first listed on Amazon:", "Shipping Weight:",
    "Item model number:", "Package Dimensions:", "Domestic Shipping:", "International Shipping:",
    "Product Dimensions:", "Shipping Information:", "Discontinued by manufacturer:",
    "Amazon Best Sellers Rank:",
)
DROP_SOURCES = ("price",)


def clean_paragraphs(paragraphs):
    """Drop boilerplate paragraphs; keep the original order."""
    return [p for p in paragraphs
            if p["source"] not in DROP_SOURCES and not p["text"].startswith(NOISE_PREFIXES)]


def product_text(paragraphs, tokenizer=None, max_text_tokens=None):
    """'[source] text' lines; optionally truncated to max_text_tokens."""
    text = "\n".join(f"[{p['source']}] {p['text']}" for p in clean_paragraphs(paragraphs))
    if tokenizer is not None and max_text_tokens is not None:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > max_text_tokens:
            text = tokenizer.decode(ids[:max_text_tokens])
    return text


def target_json(record):
    """The assistant answer: compact JSON, keys in the same order as record['attributes']."""
    return json.dumps({k: record["target"][k] for k in record["attributes"]}, ensure_ascii=False)


def build_messages(record, with_answer=True, tokenizer=None, max_text_tokens=None):
    """Chat messages for one record. with_answer=True for training, False for inference."""
    user = (
        f"Category: {record['category']}\n"
        f"Attributes: {', '.join(record['attributes'])}\n\n"
        f"Product text:\n{product_text(record['paragraphs'], tokenizer, max_text_tokens)}\n\n"
        f"{INSTRUCTION}"
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]
    if with_answer:
        messages.append({"role": "assistant", "content": target_json(record)})
    return messages
