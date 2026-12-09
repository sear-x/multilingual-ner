"""Convert IOB2 tag sequences into entity spans."""

from __future__ import annotations

from typing import NamedTuple

from mner.labels import repair_iob2


class Span(NamedTuple):
    type: str
    start: int  # first word index
    end: int  # one past the last word index


def tags_to_spans(tags: list[str]) -> list[Span]:
    spans: list[Span] = []
    start = etype = None
    for i, tag in enumerate(repair_iob2(tags) + ["O"]):
        if etype is not None and not (tag.startswith("I-") and tag[2:] == etype):
            spans.append(Span(etype, start, i))
            start = etype = None
        if tag.startswith("B-"):
            start, etype = i, tag[2:]
    return spans
