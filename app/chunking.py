"""Sentence-aware text chunking.

Kept free of ML dependencies so it can be unit-tested without
downloading an embedding model.
"""

import re
from dataclasses import dataclass

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int
    char_start: int


def split_sentences(text: str, max_len: int) -> list[str]:
    """Split on sentence boundaries; hard-slice any sentence longer than max_len."""
    sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
    result: list[str] = []
    for s in sentences:
        while len(s) > max_len:
            result.append(s[:max_len])
            s = s[max_len:]
        if s:
            result.append(s)
    return result


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[Chunk]:
    """Pack sentences into chunks of at most chunk_size characters.

    Consecutive chunks share roughly `overlap` characters of trailing
    sentences so that meaning spanning a boundary survives retrieval.
    """
    text = text.strip()
    if not text:
        return []

    sentences = split_sentences(text, chunk_size)

    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0
    char_cursor = 0
    chunk_start = 0

    for sentence in sentences:
        if current and current_len + len(sentence) + 1 > chunk_size:
            chunks.append(Chunk(" ".join(current), len(chunks), chunk_start))
            kept: list[str] = []
            kept_len = 0
            for s in reversed(current):
                if kept_len + len(s) > overlap:
                    break
                kept.insert(0, s)
                kept_len += len(s) + 1
            current = kept
            current_len = kept_len
            chunk_start = char_cursor - kept_len
        if not current:
            chunk_start = char_cursor
        current.append(sentence)
        current_len += len(sentence) + 1
        char_cursor += len(sentence) + 1

    if current:
        chunks.append(Chunk(" ".join(current), len(chunks), chunk_start))

    return chunks
