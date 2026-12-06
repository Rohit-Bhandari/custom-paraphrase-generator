"""Custom Paraphrase Generator: structure-aware paraphrasing with a small seq2seq model."""

from .generators import LLMParaphraseGenerator, T5ParaphraseGenerator

__all__ = ["T5ParaphraseGenerator", "LLMParaphraseGenerator"]
