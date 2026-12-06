import nltk
import pytest

from cpg.chunking import clean_passage, join_blocks, split_passage

nltk.download("punkt_tab", quiet=True)

PASSAGE = """[ Purpose
A cover letter introduces you. It adds context to your resume.
Content
1. Header: Includes your contact information.
2. Salutation: A greeting to the hiring manager.
- Keep it short. Be specific. ]"""


def test_clean_passage_strips_brackets():
    assert clean_passage("  [ hello ]  ") == "hello"
    assert clean_passage("[only left") == "[only left"


def test_headings_list_markers_and_labels_are_kept_out_of_the_prose():
    blocks = split_passage(PASSAGE)
    assert [b.is_heading for b in blocks] == [True, False, True, False, False, False]
    assert blocks[0].text == "Purpose"
    assert blocks[1].sentences == ["A cover letter introduces you.", "It adds context to your resume."]
    assert blocks[3].prefix == "1. Header: "
    assert blocks[3].sentences == ["Includes your contact information."]
    assert blocks[5].prefix == "- "
    assert len(blocks[5].sentences) == 2


def test_join_round_trips_with_identity_paraphrase():
    blocks = split_passage(PASSAGE)
    rebuilt = join_blocks(blocks, [b.sentences for b in blocks])
    assert rebuilt.splitlines() == [line.strip() for line in clean_passage(PASSAGE).splitlines()]


@pytest.mark.parametrize("line", ["Version 3.2 release notes", "What is changing", "Fixes"])
def test_short_lines_without_punctuation_are_headings(line):
    assert split_passage(line)[0].is_heading
