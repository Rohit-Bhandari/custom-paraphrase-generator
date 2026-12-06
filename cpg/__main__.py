"""Paraphrase a passage from a file or stdin.

    python -m cpg passage.txt
    echo "Some text to rewrite." | python -m cpg
"""

import argparse
import sys

import nltk

from .generators import T5ParaphraseGenerator
from .metrics import score


def main() -> None:
    ap = argparse.ArgumentParser(description="Paraphrase a 200-400 word passage.")
    ap.add_argument("file", nargs="?", help="text file (default: stdin)")
    ap.add_argument("--scores", action="store_true", help="also print quality scores")
    args = ap.parse_args()
    nltk.download("punkt_tab", quiet=True)
    text = open(args.file, encoding="utf-8").read() if args.file else sys.stdin.read()
    result = T5ParaphraseGenerator().paraphrase(text)
    print(result.text)
    if args.scores:
        print(f"\n{score(text, result.text)} ({result.seconds:.2f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
