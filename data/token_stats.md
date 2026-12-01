# Token statistics (train set, Qwen2.5 tokenizer)

| | median | 90% | 95% | 99% | max |
|---|---|---|---|---|---|
| full training example | 257 | 589 | 715 | 940 | 2454 |
| prompt only | 243 | 574 | 696 | 927 | 2439 |
| answer (JSON + end token) | 15 | 24 | 27 | 35 | 63 |

| max_seq_length | examples that would be cut |
|---|---|
| 256 | 5031 (50.3%) |
| 384 | 2504 (25.1%) |
| 512 | 1425 (14.3%) |
| 768 | 354 (3.5%) |
| 1024 | 60 (0.6%) |
