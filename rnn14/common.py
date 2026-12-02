"""Shared helpers: seeding, paths, vocabularies and JSON I/O."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

PAD, UNK, SOS, EOS = "<pad>", "<unk>", "<sos>", "<eos>"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def load_json(path: Path):
    return json.loads(Path(path).read_text())


class Vocab:
    """Token <-> index mapping. Index 0 is always padding and 1 is the unknown-word token, so words never
    seen in training are mapped to <unk> instead of being silently dropped (the Keras Tokenizer default)."""

    def __init__(self, tokens: Iterable[str] = (), specials: Iterable[str] = (PAD, UNK)) -> None:
        self.itos: list[str] = list(specials)
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        for t in tokens:
            self.add(t)

    def add(self, token: str) -> int:
        if token not in self.stoi:
            self.stoi[token] = len(self.itos)
            self.itos.append(token)
        return self.stoi[token]

    def encode(self, tokens: Iterable[str]) -> list[int]:
        unk = self.stoi.get(UNK, 0)
        return [self.stoi.get(t, unk) for t in tokens]

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.itos[i] for i in ids]

    def __len__(self) -> int:
        return len(self.itos)


def pad_batch(seqs: list[list[int]], pad_value: int = 0, length: int | None = None) -> torch.Tensor:
    """Post-padding like Keras ``pad_sequences(padding='post')``."""
    length = length or max(len(s) for s in seqs)
    out = torch.full((len(seqs), length), pad_value, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = s[:length]
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out
