import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.chunking import Chunk, chunk_text, split_sentences


def test_empty_text_yields_no_chunks():
    assert chunk_text("", 512, 64) == []
    assert chunk_text("   \n  ", 512, 64) == []


def test_short_text_is_one_chunk():
    chunks = chunk_text("One sentence. Another one.", 512, 64)
    assert len(chunks) == 1
    assert chunks[0] == Chunk("One sentence. Another one.", 0, 0)


def test_splits_on_sentence_boundaries():
    text = "First sentence here. Second sentence here. Third sentence here."
    chunks = chunk_text(text, chunk_size=45, overlap=0)
    assert len(chunks) > 1
    for c in chunks:
        assert c.text.endswith(".")


def test_chunks_respect_size_limit():
    text = "Word soup sentence. " * 100
    for c in chunk_text(text, chunk_size=80, overlap=20):
        assert len(c.text) <= 80


def test_overlap_repeats_trailing_sentence():
    text = "Alpha alpha alpha. Bravo bravo bravo. Charlie charlie charlie."
    chunks = chunk_text(text, chunk_size=40, overlap=25)
    assert len(chunks) >= 2
    assert chunks[1].text.startswith(chunks[0].text.split(". ")[-1].split(".")[0][:5])


def test_indices_are_sequential():
    chunks = chunk_text("A sentence. " * 50, chunk_size=60, overlap=0)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_char_start_is_monotonic():
    chunks = chunk_text("A different sentence each time. " * 30, 100, 20)
    starts = [c.char_start for c in chunks]
    assert starts == sorted(starts)
    assert starts[0] == 0


def test_oversized_sentence_falls_back_to_slicing():
    monster = "x" * 300
    chunks = chunk_text(monster, chunk_size=100, overlap=0)
    assert len(chunks) == 3
    assert all(len(c.text) == 100 for c in chunks)


def test_split_sentences_strips_and_filters():
    assert split_sentences("Hi there!  Bye now.  ", 100) == ["Hi there!", "Bye now."]
