# Custom Paraphrase Generator

Rewrites a 200–400 word passage in new words while keeping its meaning, facts, structure and at
least 80% of its length. The pipeline is built around a 220M-parameter T5 paraphraser and is
benchmarked against instruction-tuned LLMs (Qwen2.5 1.5B and 3B) on quality, latency and GPU memory.

## Problem

Given a passage of 200–400 words (a cover letter, a policy, an explainer, release notes), produce a
paraphrase that:

- keeps the meaning and every fact;
- changes the wording, not just a few synonyms;
- keeps the structure: paragraphs, headings, numbered and bulleted items, `Label:` prefixes;
- is at least 80% as long as the input;
- runs fast enough to be interactive on a single consumer GPU.

## Approach

```
passage ──► split into blocks (paragraphs, list items, headings, labels) ──► sentences
        ──► T5 paraphraser, batched, diverse beam search: 4 candidates per sentence
        ──► pick per sentence: meaning kept (MiniLM cos ≥ 0.80) and length ≥ 80%,
            then the candidate that reuses the fewest source words
        ──► reassemble blocks with their original markers ──► paraphrase
```

- **Structure-aware chunking** ([cpg/chunking.py](cpg/chunking.py)): T5 paraphrases one sentence at a
  time, so list markers (`1.`, `-`, `•`), `Label:` prefixes and short headings are split off, kept
  as they are, and put back after paraphrasing.
- **Diverse beam search** ([cpg/generators.py](cpg/generators.py)): four beam groups with a diversity
  penalty give genuinely different candidates instead of four near-copies.
- **Candidate selection**: a candidate must keep the meaning (embedding similarity to its source
  sentence) and the length; among those that pass, the one with the least word overlap wins. This
  is what pushes the output away from copying.
- **All sentences in one batch**: one `generate` call per 16 sentences keeps a 300-word passage
  around two seconds on a laptop GPU.

The LLM baselines get one prompt with the whole passage and the same requirements, and decode greedily.

## Evaluation

A paraphrase has to be judged on several axes at once; a single overlap score rewards copying the input.

| Metric | What it measures | Better |
|---|---|---|
| Meaning kept | cosine similarity of `all-mpnet-base-v2` embeddings, source vs output | higher |
| Sentences entailed (NLI) | share of output sentences that `nli-deberta-v3-base` finds entailed by two consecutive source sentences; catches changed facts that embeddings miss | higher |
| BLEU / ROUGE-L vs source | how much wording was copied from the input (overlap, not quality) | lower, as long as meaning is kept |
| Length ratio | output words / input words; the requirement is ≥ 0.80 | ≥ 0.80 |
| Latency | median of 5 timed runs per passage after a warm-up, CUDA-synchronised | lower |
| Peak GPU memory | `torch.cuda.max_memory_allocated` during generation | lower |

The evaluation models are different from the selection model (MiniLM), and they are only loaded
after every generator has been unloaded, so they never affect the latency or memory numbers.

Test set ([data/passages.json](data/passages.json)): five passages of 268–330 words in different
registers: a cover letter, a science explainer, an HR policy with numbered rules, a history
passage, and software release notes with headings and bullets.

## Results

RTX 4060 Laptop GPU (8 GB), fp16, 5 passages, median of 5 timed runs per passage after a warm-up:

| System | Meaning kept ↑ | Sentences entailed (NLI) ↑ | BLEU vs source ↓ | ROUGE-L vs source ↓ | Length ratio | Meets 80% length | Median latency | Peak GPU memory |
|---|---|---|---|---|---|---|---|---|
| **CPG (T5-base, 220M)** | 0.960 | 0.93 | **23.0** | **0.454** | 1.02 | 5/5 | **1.8 s** | **0.9 GB** |
| Qwen2.5-1.5B-Instruct | 0.948 | 0.93 | 40.2 | 0.666 | 0.96 | 5/5 | 7.7 s | 3.1 GB |
| Qwen2.5-3B-Instruct | **0.963** | **0.96** | 30.0 | 0.579 | 1.02 | 5/5 | 33.5 s | 6.1 GB |

What the numbers say:

- **The CPG rewords the most while keeping meaning on par with the 3B LLM.** It has the lowest
  overlap with the source (BLEU 23 vs 30–40) at 0.96 meaning similarity, and is 4× faster than the
  1.5B model and 18× faster than the 3B model, in a seventh of the memory.
- **The 3B LLM is the most faithful.** 96% of its sentences are entailed by the source, vs 93% for
  the CPG and the 1.5B model. Sentence-by-sentence paraphrasing occasionally changes a detail.
- **The 1.5B LLM copies the most.** On the cover letter it reproduced most of the source
  (BLEU 80), and on the photosynthesis passage it dropped the last paragraph (length 0.82).
- **The 3B model does not fit comfortably on an 8 GB GPU.** In fp16 the weights take about 6 GB,
  and with the KV cache the run spills into shared system memory, which explains its 11 tokens/s.
  A 4-bit build or a larger GPU would make it much faster; the CPG needs neither.

Per-passage numbers are in [results/summary.md](results/summary.md).

Full per-run numbers are in [results/results.json](results/results.json) and the outputs for one
passage are in [results/samples.md](results/samples.md).

## Limitations

- Sentence-level paraphrasing cannot reorder ideas across sentences, so the rewrite stays close to
  the source's sentence order.
- The T5 model sometimes changes a fact while keeping the topic. In testing it turned "oxygen is
  released as a by-product" into "oxygen is released as a secondary energy source". Embedding
  similarity does not catch this. The NLI check catches many such changes, but not all, so
  NLI-flagged sentences should be reviewed, or regenerated with the next candidate.
- Five passages make for a small test set, so treat the quality differences as indicative.

## Run it

```bash
# Python 3.10+, with PyTorch installed for your GPU: https://pytorch.org/get-started/locally/
pip install -r requirements.txt

python -m cpg passage.txt --scores          # paraphrase one passage
python -m cpg.benchmark --runs 5            # full benchmark -> results/
pytest
```

## Repository layout

```
cpg/chunking.py      structure-aware splitting and reassembly
cpg/generators.py    T5 pipeline and LLM baseline, with timing and GPU-memory measurement
cpg/metrics.py       meaning, NLI faithfulness, overlap and length metrics
cpg/benchmark.py     benchmark runner that writes results/
data/passages.json   test passages
notebooks/           the original 2024 exploration notebook
tests/               unit tests for chunking and metrics
```

## History

This started as a notebook in December 2024 (kept in [notebooks/](notebooks/)). That version
compared T5 with `microsoft/phi-1_5`. Phi-1.5 is a base model, not an instruction-tuned one, so it
did not follow the paraphrasing prompt. It was also timed in a single run, and it scored BLEU and
ROUGE against the source as if they measured quality. The current version replaces all three: an
instruction-tuned baseline, repeated runs, and metrics that separate meaning from rewording.
