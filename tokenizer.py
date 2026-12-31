"""A tiny character-level tokenizer for the Insu.AI learning model.

This is intentionally simple. It is useful for a first experiment, but it is
not an efficient tokenizer for a serious multilingual language model.
"""
from __future__ import annotations

import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, vocab: list[str]):
        if not vocab or len(vocab) != len(set(vocab)):
            raise ValueError("Vocabulary must be non-empty and contain unique characters.")
        self.vocab = vocab
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for i, ch in enumerate(vocab)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Training text is empty.")
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError(
                "Input contains characters not present in the training vocabulary. "
                "Add more representative text and retrain the tokenizer."
            )
        return [self.stoi[ch] for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.itos[int(i)] for i in token_ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"type": "character", "vocab": self.vocab}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "character":
            raise ValueError("Unsupported tokenizer type.")
        return cls(data["vocab"])
