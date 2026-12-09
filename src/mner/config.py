"""Experiment configuration: one YAML file per experiment under ``configs/``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class RunConfig:
    name: str
    model: str
    train: list[str]
    dev: list[str]
    test: list[str]
    # Cap on sentences taken from each training corpus (None = all of them).
    train_limit: int | None = None
    dev_limit: int | None = None
    test_limit: int | None = None
    epochs: float = 5
    learning_rate: float = 2e-5
    batch_size: int = 16
    grad_accum: int = 1
    eval_batch_size: int = 64
    max_length: int = 256
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    # "auto" uses bf16 on GPUs that support it, else fp16 on CUDA, else fp32.
    precision: str = "auto"
    seed: int = 42
    # Which subword of a word carries its label: "first", or "skip_marker" to skip a bare
    # SentencePiece "▁" token (see mner.align).
    label_subword: str = "first"
    notes: str = ""
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> RunConfig:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"{path}: unknown config keys {sorted(unknown)}")
        for key in ("train", "dev", "test"):
            if isinstance(raw.get(key), str):
                raw[key] = [raw[key]]
        return cls(**raw)

    @property
    def run_id(self) -> str:
        return f"{self.name}__seed{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)
