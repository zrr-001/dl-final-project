# Product Attribute Extraction with LoRA

## What this project is about

Product pages on Amazon describe things like sleeve style, neckline, or watch movement somewhere in the title, bullet points, or description. I want a model that reads that text and pulls those values out in a structured form.

I'm fine-tuning Qwen2.5-1.5B-Instruct with LoRA for this. The model gets a prompt with the product category, the attributes I want, and the product text. It has to answer with a JSON object. Each value should be copied from the text, and if the text doesn't mention an attribute, the answer should be null.

For example, given this shirt:

```
Category: Shirts & Tops
Attributes: Neckline, Shoulder Style

Product text:
[title] BCBGMAXAZRIA Women's Lyza Print Blocked Asymmetrical V-Neck
[description] Excite your everyday style with this stunning print-blocked top.
[feature] 100% Polyester
[feature] V-neckline.
[feature] Sleeveless.
...
```

the model should answer:

```
{"Neckline": "V-Neck", "Shoulder Style": null}
```

(The actual prompt also has a system message and a few lines of instructions. See `src/prompts.py`.)

The main question is how much LoRA fine-tuning helps compared to the same base model with no fine-tuning.

## Team

Ruoru Zhou, GitHub: zrr-001

## Data

- MAVE dataset (Google Research): https://github.com/google-research-datasets/MAVE
- MAVE paper: https://arxiv.org/abs/2112.08663
- Amazon Review Data 2018, product metadata: https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/
- Base model, Qwen2.5-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

MAVE only ships the labels: which attribute values appear in which product, plus their character positions. The product text comes from the Amazon 2018 metadata, which is about 12 GB, so I didn't put any raw data in this repo. The scripts in `scripts/` rebuild my dataset from the original files.

## What I've done so far

**Building the dataset.** MAVE has positive labels (the value is in the text) and negative labels (the attribute is confirmed missing). I merged the two for each product, and the negatives became my null answers. I kept 6 categories: shirts, dresses, shoes, watches, coats, and headphones. Within those I kept attributes with at least 1000 positive and 500 negative examples. That gives 33 attributes in total, listed in `data/schema.json`.

I sampled the products so each category has about the same number. I also capped how often a single attribute can show up, because otherwise "Type" in shoes would take over. About 30% of the answers are null.

To get the product text I used MAVE's own cleaning script, so the label positions still line up. I checked that every answer in the training set appears in the text. The final split is 9996 train, 1002 validation, and 1002 test products.

**Prompt and length.** The prompt template lives in `src/prompts.py`, and every notebook uses the same one. I strip Amazon boilerplate like ASIN, shipping info, and review counts, which makes the text 16% shorter without losing any answers. 99% of examples fit in 940 tokens, so I use a max length of 1024.

**Evaluation.** `src/metrics.py` scores every (product, attribute) pair. A correct value counts as a hit. A wrong value counts as both a false positive and a miss. Making up a value when the answer is null counts as a hallucination. I report precision, recall, and F1, both with exact string matching and after lowercasing and stripping punctuation. I also check whether the output is valid JSON and has exactly the keys I asked for.

**Training.** I trained a LoRA adapter with rank 16 on all attention and MLP layers. That's about 18M trainable parameters, around 1.2% of the model. Training ran for 2 epochs on a Colab T4 and took about 105 minutes. The loss is only computed on the answer tokens, not on the prompt.

## Results so far

Test set: 1002 products, 1735 attribute slots.

| | Base model, no fine-tuning | LoRA (r=16) |
|---|---|---|
| F1, exact match | 25.9% | 96.4% |
| F1, normalized | 29.1% | 96.5% |
| Correctly says null | 51.5% | 95.9% |
| Hallucinated a value | 48.5% | 4.1% |
| Output has exactly the right format | 88.6% | 100% |

The base model mostly understood that it should output JSON. But it often picked the wrong kind of value, for example "72 blue LED lights" for a watch's Display where the label is "Digital". It also made up values about half the time when the answer should have been null. After fine-tuning, most of those problems went away.

## Files

```
scripts/    data pipeline (01-06), token stats (07), scoring (08)
src/        prompts.py (prompt template), metrics.py (evaluation)
notebooks/  01 dataset overview with charts 
            02 zero-shot baseline, 03 LoRA training, 04 test-set evaluation (run on Colab)
data/       schema and dataset statistics (the big .jsonl files are not committed)
results/    model outputs and scores
```

To rebuild the data, clone the MAVE repo (the labels use Git LFS) and put `All_Amazon_Meta.json.gz` inside it. Then run scripts 01 through 05, then MAVE's `clean_amazon_product_metadata_main.py` on `data/meta_subset.json`, then script 06. The notebooks expect the project folder at `MyDrive/dl-final-project/` on Google Drive.

## Still to do

- Look more closely at the remaining errors
- Final report and presentation
