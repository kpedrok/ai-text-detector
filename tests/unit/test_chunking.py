from app.chunking import (
    build_windows,
    sentence_scores_from_windows,
    split_sentences,
)

ESSAY = (
    "The industrial revolution changed everything. Cities grew at an unprecedented "
    "rate, and with them came new social problems. Workers organized into unions. "
    "Mr. Smith, a factory owner, resisted these changes. Eventually, however, reform "
    "arrived. Child labor laws were passed in 1833."
)


def test_split_sentences_offsets_match_source():
    sentences = split_sentences(ESSAY)
    assert len(sentences) == 6
    for s in sentences:
        assert ESSAY[s.start : s.end] == s.text


def test_split_sentences_handles_abbreviations():
    sentences = split_sentences("Mr. Smith arrived. He sat down.")
    assert [s.text for s in sentences] == ["Mr. Smith arrived.", "He sat down."]


def test_few_sentences_yield_single_window():
    sentences = split_sentences("One sentence here. Another one there.")
    windows = build_windows(sentences)
    assert len(windows) == 1
    assert windows[0].sentence_indices == [0, 1]


def test_sliding_windows_cover_all_sentences():
    sentences = split_sentences(ESSAY)
    windows = build_windows(sentences, min_words=1)
    assert len(windows) == len(sentences) - 3 + 1
    covered = {i for w in windows for i in w.sentence_indices}
    assert covered == set(range(len(sentences)))


def test_short_windows_extend_to_min_words():
    sentences = split_sentences("Yes. No. Maybe. So. Then. Now. Here. There.")
    windows = build_windows(sentences, min_words=5)
    # 3-sentence windows of one-word sentences must extend.
    assert all(len(w.sentence_indices) > 3 for w in windows[:-1])


def test_sentence_scores_average_covering_windows():
    sentences = split_sentences(ESSAY)
    windows = build_windows(sentences, min_words=1)
    scores = [1.0] + [0.0] * (len(windows) - 1)
    sentence_scores = sentence_scores_from_windows(len(sentences), windows, scores)
    assert len(sentence_scores) == len(sentences)
    # Sentence 0 appears only in window 0 (score 1.0).
    assert sentence_scores[0] == 1.0
    # Last sentence never appears in window 0.
    assert sentence_scores[-1] == 0.0
