from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Sentence:
    """One pre-tokenised sentence with word-level IOB2 tags."""

    tokens: list[str]
    tags: list[str]
    lang: str
    corpus: str
    sent_id: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.tokens) != len(self.tags):
            raise ValueError(
                f"{self.corpus}/{self.sent_id}: {len(self.tokens)} tokens but {len(self.tags)} tags"
            )
