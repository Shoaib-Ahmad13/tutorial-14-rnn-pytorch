"""Task (14_B) — one-to-many RNN for baby-name generation (character level).

ONE input  : the gender (boy / girl), embedded and used as the RNN's initial hidden state.
MANY outputs: the name, one character at a time. Each generated character is fed back as the next input until the
              end token is produced:  gender → h0 → 'a' → 'l' → 'i' → 'y' → 'a' → <end>

Data: first names from the US Census 1990 (public domain; 1,219 boy and 4,275 girl names), shipped with the
``names`` Python package and copied to ``data/baby_names.csv``.
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

from rnn14.common import DATA_DIR, set_seed

ALPHABET = list("abcdefghijklmnopqrstuvwxyz")
PAD_I, SOS_I, EOS_I = 0, 1, 2
ITOS = ["<pad>", "<s>", "</s>"] + ALPHABET
STOI = {c: i for i, c in enumerate(ITOS)}
GENDERS = ["boy", "girl"]
NAMES_CSV = DATA_DIR / "baby_names.csv"


def export_census_names(path: Path = NAMES_CSV) -> Path:
    """Copy the census name lists from the ``names`` package into a CSV (name, gender, frequency %)."""
    import os

    import names as names_pkg

    folder = os.path.dirname(names_pkg.__file__)
    rows = []
    for gender, file in [("boy", "dist.male.first"), ("girl", "dist.female.first")]:
        for line in open(os.path.join(folder, file)):
            parts = line.split()
            if parts:
                rows.append((parts[0].capitalize(), gender, float(parts[1])))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "gender", "frequency_percent"])
        w.writerows(rows)
    return path


def load_names(path: Path = NAMES_CSV) -> list[tuple[str, int]]:
    if not path.exists():
        export_census_names(path)
    with open(path) as f:
        return [(r["name"].lower(), GENDERS.index(r["gender"])) for r in csv.DictReader(f)
                if r["name"].isalpha()]


def split_names(data, val_fraction: float = 0.1, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(data), generator=g).tolist()
    n_val = int(len(data) * val_fraction)
    return [data[i] for i in perm[n_val:]], [data[i] for i in perm[:n_val]]


def encode_names(data) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inputs <s> c1 ... cn, targets c1 ... cn </s>, plus gender ids."""
    L = max(len(n) for n, _ in data) + 1
    inp = torch.zeros(len(data), L, dtype=torch.long)
    tgt = torch.zeros(len(data), L, dtype=torch.long)
    for i, (name, _) in enumerate(data):
        ids = [STOI[c] for c in name]
        inp[i, : len(ids) + 1] = torch.tensor([SOS_I] + ids)
        tgt[i, : len(ids) + 1] = torch.tensor(ids + [EOS_I])
    gender = torch.tensor([g for _, g in data])
    return inp, tgt, gender


class NameGenerator(nn.Module):
    def __init__(self, units: int = 128, embed_dim: int = 32, cell: str = "rnn") -> None:
        super().__init__()
        self.cell = cell
        self.char_emb = nn.Embedding(len(ITOS), embed_dim, padding_idx=PAD_I)
        self.gender_to_h0 = nn.Embedding(len(GENDERS), units)  # the "one" input -> initial hidden state
        rnn_cls = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn_cls(embed_dim, units, batch_first=True)
        self.out = nn.Linear(units, len(ITOS))

    def initial_state(self, gender: torch.Tensor):
        h0 = torch.tanh(self.gender_to_h0(gender)).unsqueeze(0)
        return (h0, torch.zeros_like(h0)) if self.cell == "lstm" else h0

    def forward(self, inp: torch.Tensor, gender: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.char_emb(inp), self.initial_state(gender))
        return self.out(h)

    @torch.no_grad()
    def generate(self, gender: str, n: int = 10, temperature: float = 0.8, max_len: int = 12,
                 generator: torch.Generator | None = None) -> list[str]:
        """Sample ``n`` names. Lower temperature = safer, more common-looking names; higher = more creative."""
        self.eval()
        g = torch.full((n,), GENDERS.index(gender))
        state = self.initial_state(g)
        tok = torch.full((n, 1), SOS_I)
        chars = [[] for _ in range(n)]
        done = torch.zeros(n, dtype=torch.bool)
        for _ in range(max_len):
            h, state = self.rnn(self.char_emb(tok), state)
            logits = self.out(h[:, -1]) / temperature
            logits[:, PAD_I] = logits[:, SOS_I] = -1e9
            tok = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
            for i in range(n):
                if not done[i]:
                    if tok[i, 0] == EOS_I:
                        done[i] = True
                    else:
                        chars[i].append(ITOS[tok[i, 0]])
            if done.all():
                break
        return ["".join(c).capitalize() for c in chars]


@dataclass
class NameConfig:
    units: int = 128
    embed_dim: int = 32
    cell: str = "rnn"
    epochs: int = 30
    batch_size: int = 64
    lr: float = 3e-3
    clip: float = 1.0
    early_stopping_patience: int | None = 5  # stop when val loss stalls; best weights are restored
    seed: int = 42


@dataclass
class NameHistory:
    loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)
    best_epoch: int | None = None


def train_name_generator(train, val, cfg: NameConfig, verbose: bool = False):
    set_seed(cfg.seed)
    inp, tgt, gen_ids = encode_names(train)
    vinp, vtgt, vgen = encode_names(val)
    model = NameGenerator(cfg.units, cfg.embed_dim, cfg.cell)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_I)
    g = torch.Generator().manual_seed(cfg.seed)
    hist = NameHistory()
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(inp), generator=g)
        tot, count = 0.0, 0
        for i in range(0, len(inp), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            logits = model(inp[idx], gen_ids[idx])
            loss = loss_fn(logits.reshape(-1, len(ITOS)), tgt[idx].reshape(-1))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            n = int((tgt[idx] != PAD_I).sum())
            tot += loss.item() * n; count += n
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(vinp, vgen).reshape(-1, len(ITOS)), vtgt.reshape(-1)).item()
        hist.loss.append(tot / count); hist.val_loss.append(vl)
        hist.epoch_time.append(time.perf_counter() - t0)
        if verbose and epoch % 5 == 0:
            print(f"Epoch {epoch}/{cfg.epochs} - loss: {hist.loss[-1]:.4f} - val_loss: {vl:.4f}")
        if cfg.early_stopping_patience:
            if vl < best:
                best, wait, hist.best_epoch = vl, 0, epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= cfg.early_stopping_patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


def config_dict(cfg: NameConfig) -> dict:
    return asdict(cfg)
