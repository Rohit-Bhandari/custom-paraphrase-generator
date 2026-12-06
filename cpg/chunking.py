"""Structure-aware splitting of a passage into units that can be paraphrased safely.

Paraphrasing a passage sentence by sentence breaks formatting: list numbers ("1."),
headings ("Purpose") and labels ("Header:") get treated as sentences and come back
as nonsense such as 'What is the purpose of "4"?'. Here the passage is split into
blocks first, and every block keeps its fixed parts (list marker, label, heading)
verbatim, so only the prose is sent to the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from nltk.tokenize import sent_tokenize

_LIST_MARKER = re.compile(r"^(\s*(?:\d+[.)]|[-*•])\s+)")
# A short label before a colon, e.g. "Header: ..." or "Body: ...".
_LABEL = re.compile(r"^([A-Z][\w'\- ]{0,30}:\s+)(?=\S)")


@dataclass
class Block:
    """One line of the passage.

    ``prefix`` (list marker and/or label) is reproduced exactly; ``sentences`` are the
    pieces of prose to paraphrase. A heading has a prefix-like ``text`` and no sentences.
    """

    prefix: str = ""
    sentences: list[str] = field(default_factory=list)
    is_heading: bool = False
    text: str = ""


def _is_heading(line: str) -> bool:
    words = line.split()
    return 0 < len(words) <= 6 and not re.search(r"[.!?:;,]$", line) and not _LIST_MARKER.match(line)


def clean_passage(text: str) -> str:
    """Strip surrounding whitespace and a pair of enclosing square brackets."""
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    return text


def split_passage(text: str) -> list[Block]:
    """Split a passage into blocks, one per non-empty line."""
    blocks: list[Block] = []
    for raw in clean_passage(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        if _is_heading(line):
            blocks.append(Block(is_heading=True, text=line))
            continue
        prefix = ""
        m = _LIST_MARKER.match(line)
        if m:
            prefix += m.group(1).strip() + " "
            line = line[m.end():]
        m = _LABEL.match(line)
        if m:
            prefix += m.group(1).strip() + " "
            line = line[m.end():]
        blocks.append(Block(prefix=prefix, sentences=sent_tokenize(line)))
    return blocks


def join_blocks(blocks: list[Block], paraphrased: list[list[str]]) -> str:
    """Rebuild the passage from blocks and their paraphrased sentences, one line per block."""
    lines = []
    for block, sents in zip(blocks, paraphrased):
        if block.is_heading:
            lines.append(block.text)
        else:
            lines.append((block.prefix + " ".join(s.strip() for s in sents)).strip())
    return "\n".join(lines)


def word_count(text: str) -> int:
    return len(text.split())
