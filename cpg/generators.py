"""Paraphrase generators: a small seq2seq model (the CPG) and an instruction-tuned LLM baseline."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from .chunking import Block, clean_passage, join_blocks, split_passage, word_count


@dataclass
class Generation:
    text: str
    seconds: float
    output_tokens: int
    peak_gpu_mb: float | None


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_mb() -> float | None:
    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None


class T5ParaphraseGenerator:
    """Custom Paraphrase Generator built on a T5-base model fine-tuned for paraphrasing.

    The passage is split into blocks so list markers, labels and headings survive
    (see :mod:`cpg.chunking`). All sentences are paraphrased in batches with diverse
    beam search, which returns several candidates per sentence. A candidate is kept
    only if it preserves meaning (embedding similarity to the source sentence) and
    is at least ``min_length_ratio`` of the source length; among those, the one that
    reuses the fewest source words is chosen.
    """

    name = "CPG (T5-base)"

    def __init__(
        self,
        model_name: str = "humarin/chatgpt_paraphraser_on_T5_base",
        selector_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        num_candidates: int = 4,
        min_similarity: float = 0.80,
        min_length_ratio: float = 0.80,
        batch_size: int = 16,
        dtype: torch.dtype | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.device = _device()
        dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        self.selector = SentenceTransformer(selector_model, device=self.device)
        self.k = num_candidates
        self.min_similarity = min_similarity
        self.min_length_ratio = min_length_ratio
        self.batch_size = batch_size
        self.model_name = model_name

    @torch.inference_mode()
    def _candidates(self, sentences: list[str]) -> tuple[list[list[str]], int]:
        out: list[list[str]] = []
        generated_tokens = 0
        for i in range(0, len(sentences), self.batch_size):
            batch = sentences[i : i + self.batch_size]
            enc = self.tokenizer(
                [f"paraphrase: {s}" for s in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(self.device)
            gen = self.model.generate(
                **enc,
                num_beams=self.k,
                num_beam_groups=self.k,
                num_return_sequences=self.k,
                diversity_penalty=3.0,
                repetition_penalty=10.0,
                no_repeat_ngram_size=2,
                max_new_tokens=128,
            )
            generated_tokens += int((gen != self.tokenizer.pad_token_id).sum())
            decoded = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
            out.extend(decoded[j * self.k : (j + 1) * self.k] for j in range(len(batch)))
        return out, generated_tokens

    def _select(self, source: str, candidates: list[str]) -> str:
        src_words = set(w.lower() for w in source.split())
        emb = self.selector.encode([source] + candidates, convert_to_tensor=True, normalize_embeddings=True)
        sims = (emb[1:] @ emb[0]).tolist()
        best, best_key = source, None
        for cand, sim in zip(candidates, sims):
            ratio = word_count(cand) / max(word_count(source), 1)
            ok = sim >= self.min_similarity and ratio >= self.min_length_ratio
            overlap = len(src_words & set(w.lower() for w in cand.split())) / max(len(src_words), 1)
            # Prefer candidates that pass both checks, then less word reuse, then higher similarity.
            key = (ok, -overlap, sim)
            if best_key is None or key > best_key:
                best, best_key = cand, key
        return best

    def paraphrase(self, passage: str) -> Generation:
        blocks: list[Block] = split_passage(passage)
        flat = [s for b in blocks for s in b.sentences]
        _reset_peak()
        _sync()
        start = time.perf_counter()
        cands, tokens = self._candidates(flat)
        chosen = [self._select(s, c) for s, c in zip(flat, cands)]
        _sync()
        seconds = time.perf_counter() - start
        it = iter(chosen)
        per_block = [[next(it) for _ in b.sentences] for b in blocks]
        return Generation(join_blocks(blocks, per_block), seconds, tokens, _peak_mb())


PROMPT = (
    "Paraphrase the passage below. Rewrite every sentence in your own words while keeping "
    "the meaning, all facts and the structure (headings, numbered items and labels). "
    "Do not add or remove information. The paraphrase must be at least as long as 80% "
    "of the original. Reply with the paraphrased passage only.\n\nPassage:\n{passage}"
)


class LLMParaphraseGenerator:
    """Baseline: an instruction-tuned causal LLM that paraphrases the whole passage in one call."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", dtype: torch.dtype | None = None):
        self.device = _device()
        dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        self.model_name = model_name
        self.name = f"LLM ({model_name.split('/')[-1]})"

    @torch.inference_mode()
    def paraphrase(self, passage: str) -> Generation:
        passage = clean_passage(passage)
        messages = [{"role": "user", "content": PROMPT.format(passage=passage)}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        n_in = len(self.tokenizer(passage).input_ids)
        _reset_peak()
        _sync()
        start = time.perf_counter()
        gen = self.model.generate(
            **enc,
            max_new_tokens=int(n_in * 1.6) + 32,
            do_sample=False,
            repetition_penalty=1.05,
        )
        _sync()
        seconds = time.perf_counter() - start
        new = gen[0, enc.input_ids.shape[1] :]
        text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        return Generation(text, seconds, int(new.numel()), _peak_mb())
