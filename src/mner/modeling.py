"""Model loading, the PyTorch dataset, and batched word-level prediction."""

from __future__ import annotations

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from mner.align import Encoded, encode_sentence, encode_words
from mner.data.types import Sentence
from mner.labels import ID2LABEL, LABEL2ID, LABELS

# Saved in the model's config.json so prediction reads labels from the subword they were trained on.
LABEL_SUBWORD_ATTR = "mner_label_subword"


def load_tokenizer_and_model(name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError(f"{name_or_path}: a fast tokenizer is required for word alignment")
    model = AutoModelForTokenClassification.from_pretrained(
        name_or_path, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )
    return tokenizer, model


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, sentences: list[Sentence], tokenizer, max_length: int, label_subword: str = "first"):
        self.items: list[Encoded] = [
            encode_sentence(s, tokenizer, max_length, label_subword) for s in sentences
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        e = self.items[i]
        return {"input_ids": e.input_ids, "attention_mask": e.attention_mask, "labels": e.labels}

    @property
    def n_truncated_words(self) -> int:
        return sum(e.n_truncated_words for e in self.items)


def label_subword_of(model) -> str:
    """Which subword carries each word's label (``first`` for models saved before the option)."""
    return getattr(model.config, LABEL_SUBWORD_ATTR, "first")


def device_for(model) -> torch.device:
    return next(model.parameters()).device


@torch.inference_mode()
def predict_words(
    model, tokenizer, sentences: list[list[str]], batch_size: int = 64, max_length: int = 256
) -> list[list[str]]:
    """Predict one IOB2 tag per input word, for every sentence."""
    model.eval()
    device = device_for(model)
    mode = label_subword_of(model)
    encoded = [encode_words(words, None, tokenizer, max_length, mode) for words in sentences]
    # Batch similar lengths together: far less padding, same results.
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i].input_ids))
    results: list[list[str] | None] = [None] * len(encoded)

    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = tokenizer.pad(
            {
                "input_ids": [encoded[i].input_ids for i in idx],
                "attention_mask": [encoded[i].attention_mask for i in idx],
            },
            return_tensors="pt",
        ).to(device)
        pred_ids = model(**batch).logits.argmax(-1).cpu().tolist()
        for row, i in enumerate(idx):
            results[i] = [ID2LABEL[pred_ids[row][pos]] if pos >= 0 else "O" for pos in encoded[i].label_pos]
    return results  # type: ignore[return-value]
