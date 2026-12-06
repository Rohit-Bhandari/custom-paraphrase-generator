from cpg.metrics import bleu_vs_source, length_ratio, rouge_l_vs_source

SRC = "The quick brown fox jumps over the lazy dog near the river bank."


def test_copying_the_source_scores_maximum_overlap():
    assert bleu_vs_source(SRC, SRC) > 99
    assert rouge_l_vs_source(SRC, SRC) > 0.99


def test_rewording_lowers_overlap():
    reworded = "A fast fox with brown fur leaps across a sleepy dog by the riverside."
    assert bleu_vs_source(SRC, reworded) < 20
    assert rouge_l_vs_source(SRC, reworded) < rouge_l_vs_source(SRC, SRC)


def test_length_ratio():
    assert length_ratio("one two three four", "one two three") == 0.75
    assert length_ratio("", "anything") == 1.0


def test_windows_are_consecutive_sentence_pairs():
    from cpg.metrics import _windows

    assert _windows("One here. Two here. Three here.") == ["One here. Two here.", "Two here. Three here."]
    assert _windows("Only one sentence.") == ["Only one sentence."]
