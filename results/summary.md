Hardware: NVIDIA GeForce RTX 4060 Laptop GPU · torch 2.14.1+cu126 · 5 timed runs per passage after a warm-up

| System | Meaning kept (cos sim) ↑ | Sentences entailed (NLI) ↑ | BLEU vs source ↓ | ROUGE-L vs source ↓ | Length ratio | Meets 80% length | Median latency (s) | Output tok/s | Peak GPU (MB) |
|---|---|---|---|---|---|---|---|---|---|
| CPG (T5-base) | 0.960 | 0.93 | 23.0 | 0.454 | 1.02 | 5/5 | 1.84 | 810 | 880 |
| LLM (Qwen2.5-1.5B-Instruct) | 0.948 | 0.93 | 40.2 | 0.666 | 0.96 | 5/5 | 7.71 | 45 | 3087 |
| LLM (Qwen2.5-3B-Instruct) | 0.963 | 0.96 | 30.0 | 0.579 | 1.02 | 5/5 | 33.46 | 11 | 6050 |

Per passage (meaning kept / NLI entailed / BLEU vs source / length ratio / median s):

| System | cover-letter | photosynthesis | remote-work-policy | printing-press | release-notes |
|---|---|---|---|---|---|
| CPG (T5-base) | 0.92 / 0.84 / 30 / 0.98 / 2.5 | 0.95 / 1.00 / 21 / 1.01 / 1.8 | 0.97 / 0.94 / 30 / 1.00 / 1.7 | 0.98 / 0.93 / 14 / 1.05 / 2.0 | 0.98 / 0.94 / 20 / 1.07 / 1.8 |
| LLM (Qwen2.5-1.5B-Instruct) | 0.99 / 0.94 / 80 / 1.00 / 9.0 | 0.96 / 1.00 / 39 / 0.82 / 6.5 | 0.92 / 1.00 / 33 / 0.92 / 6.9 | 0.99 / 0.93 / 32 / 0.99 / 7.7 | 0.89 / 0.76 / 17 / 1.06 / 8.6 |
| LLM (Qwen2.5-3B-Instruct) | 0.99 / 0.88 / 42 / 0.94 / 33.4 | 0.94 / 1.00 / 24 / 0.93 / 30.0 | 0.97 / 1.00 / 31 / 1.05 / 32.6 | 0.99 / 0.93 / 34 / 1.01 / 33.5 | 0.93 / 1.00 / 19 / 1.18 / 36.6 |
