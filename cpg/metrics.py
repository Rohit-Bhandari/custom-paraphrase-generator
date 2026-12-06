"""Quality metrics for paraphrases.

A good paraphrase keeps the meaning but changes the wording, so it is scored on
three separate axes instead of one overlap score:

- meaning preservation: cosine similarity of sentence embeddings (higher is better);
- rewording: BLEU and ROUGE-L against the *source* measure how much wording was
  copied, so lower means more rewording (reported as overlap, not as quality);
- faithfulness: share of output sentences that an NLI model judges to be entailed by
  the source, which catches changed facts that embedding similarity misses;
- length: output words / input words, with the task's 80% minimum.

Scoring BLEU/ROUGE against the source alone rewards copying the input, which is why
they are not used as a quality score here.
"""

from __future__ import annotations

from functools import lru_cache

import sacrebleu
from rouge_score import rouge_scorer

from .chunking import clean_passage, word_count

EVAL_EMBEDDER = "sentence-transformers/all-mpnet-base-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EVAL_EMBEDDER)


def semantic_similarity(source: str, candidate: str) -> float:
    emb = _embedder().encode([source, candidate], convert_to_tensor=True, normalize_embeddings=True)
    return float(emb[0] @ emb[1])


@lru_cache(maxsize=1)
def _nli():
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(NLI_MODEL)
    labels = {v.lower(): k for k, v in model.model.config.id2label.items()}
    return model, labels["entailment"]


def _windows(text: str, size: int = 2) -> list[str]:
    """Premises for the NLI check: every run of `size` consecutive source sentences.

    Two-sentence premises worked best in testing: single sentences miss facts that a
    paraphrase merges from neighbouring sentences, and long windows make the NLI model
    reject faithful sentences.
    """
    from nltk import sent_tokenize

    sents = [s for line in text.splitlines() for s in sent_tokenize(line) if s.strip()]
    if len(sents) <= size:
        return [" ".join(sents)] if sents else [text]
    return [" ".join(sents[i : i + size]) for i in range(len(sents) - size + 1)]


def entailment_rate(source: str, candidate: str, threshold: float = 0.5) -> tuple[float, list[str]]:
    """Share of candidate sentences entailed by some pair of consecutive source sentences.

    Returns the rate and the sentences that were not entailed (likely changed facts).
    """
    from nltk import sent_tokenize

    sentences = [s for s in sent_tokenize(candidate) if len(s.split()) >= 3]
    if not sentences:
        return 1.0, []
    model, ent = _nli()
    windows = _windows(source)
    pairs = [(w, s) for s in sentences for w in windows]
    probs = model.predict(pairs, apply_softmax=True, batch_size=32, show_progress_bar=False)
    best = probs[:, ent].reshape(len(sentences), len(windows)).max(axis=1)
    flagged = [s for s, p in zip(sentences, best) if p < threshold]
    return 1 - len(flagged) / len(sentences), flagged


def bleu_vs_source(source: str, candidate: str) -> float:
    """BLEU (0-100) of the candidate with the source as the only reference."""
    return float(sacrebleu.sentence_bleu(candidate, [source]).score)


_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l_vs_source(source: str, candidate: str) -> float:
    return float(_ROUGE.score(source, candidate)["rougeL"].fmeasure)


def length_ratio(source: str, candidate: str) -> float:
    return word_count(candidate) / max(word_count(source), 1)


def score(source: str, candidate: str, min_length_ratio: float = 0.8) -> dict:
    source = clean_passage(source)
    ratio = length_ratio(source, candidate)
    entailed, flagged = entailment_rate(source, candidate)
    return {
        "semantic_similarity": semantic_similarity(source, candidate),
        "entailment_rate": entailed,
        "not_entailed": flagged,
        "bleu_vs_source": bleu_vs_source(source, candidate),
        "rougeL_vs_source": rouge_l_vs_source(source, candidate),
        "length_ratio": ratio,
        "meets_length_requirement": ratio >= min_length_ratio,
        "input_words": word_count(source),
        "output_words": word_count(candidate),
    }
