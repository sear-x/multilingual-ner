"""Tag raw text: split it into words, run the model, return entities with character offsets."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch

from mner.modeling import load_tokenizer_and_model, predict_words
from mner.spans import tags_to_spans

# Scripts written without spaces between words: each character becomes its own
# "word", matching how WikiAnn tokenises Chinese and Japanese.
_CJK_RANGES = ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS"


def split_words(text: str) -> list[tuple[str, int, int]]:
    """Language-agnostic word split that keeps (word, start, end) character offsets.

    Splits on whitespace, detaches punctuation and symbols, and splits CJK
    characters individually. Combining marks (Devanagari vowel signs, Arabic
    diacritics) stay attached to their word, which a naive ``\\w+`` regex gets wrong.
    """
    words: list[tuple[str, int, int]] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif _is_punct(ch) or _is_cjk(ch):
            words.append((ch, i, i + 1))
            i += 1
        else:
            j = i + 1
            while j < n and not (text[j].isspace() or _is_punct(text[j]) or _is_cjk(text[j])):
                j += 1
            # Keep in-word apostrophes and hyphens: "O'Brien", "Jean-Luc".
            while j + 1 < n and text[j] in "-'’" and not (text[j + 1].isspace() or _is_punct(text[j + 1])):
                j += 1
                while j < n and not (text[j].isspace() or _is_punct(text[j]) or _is_cjk(text[j])):
                    j += 1
            words.append((text[i:j], i, j))
            i = j
    return words


@dataclass
class Entity:
    text: str
    type: str
    start: int  # character offsets into the input text
    end: int


class Tagger:
    def __init__(self, model_dir: str | Path, device: str | None = None, max_length: int = 256):
        self.tokenizer, self.model = load_tokenizer_and_model(str(model_dir))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_length = max_length

    def tag_words(self, words: list[str]) -> list[str]:
        if not words:
            return []
        return predict_words(self.model, self.tokenizer, [words], 1, self.max_length)[0]

    def __call__(self, text: str) -> list[Entity]:
        pieces = split_words(text)
        tags = self.tag_words([w for w, _, _ in pieces])
        entities = []
        for span in tags_to_spans(tags):
            start, end = pieces[span.start][1], pieces[span.end - 1][2]
            entities.append(Entity(text[start:end], span.type, start, end))
        return entities
