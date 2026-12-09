"""Corpus loaders. Every loader returns a list of :class:`mner.data.types.Sentence`."""

from mner.data.registry import load_corpus, parse_spec
from mner.data.types import Sentence

__all__ = ["Sentence", "load_corpus", "parse_spec"]
