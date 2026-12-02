"""Tutorial 14_A — Named Entity Recognition with a simple RNN (many-to-many, one label per word).

Pipeline: sentence -> lower-case words -> word ids (unknown words -> <unk>) -> Embedding -> RNN -> Dropout
-> Linear per time step (Keras ``TimeDistributed(Dense(..., softmax))``) -> one of PERSON / LOCATION / ORGANIZATION / O.

Fixes compared with the handout's Keras code (see README):
* every word has exactly one label (the handout gives 7 labels for the 6 words of sentence 1, and labels "View"
  of "Mountain View" as O);
* padded positions get the label index -100 and are **ignored by the loss and the metrics** (the handout pads labels
  with 0, which LabelEncoder assigns to LOCATION, so the model is trained to predict LOCATION on padding);
* unknown words map to <unk> instead of being dropped, so predictions stay aligned with the words.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

from rnn14.common import PAD, UNK, Vocab, pad_batch, set_seed

TAGS = ["O", "PERSON", "LOCATION", "ORGANIZATION"]
IGNORE = -100

# ---------------------------------------------------------------- data
HANDOUT_SENTENCES = ["Barack Obama was born in Hawaii", "Google is based in Mountain View"]
HANDOUT_LABELS = [  # corrected: one label per word
    ["PERSON", "PERSON", "O", "O", "O", "LOCATION"],
    ["ORGANIZATION", "O", "O", "O", "LOCATION", "LOCATION"],
]

PERSONS = ["Barack Obama", "Imran Khan", "Allama Iqbal", "Malala Yousafzai", "Babar Azam", "Elon Musk", "Bill Gates",
           "Sundar Pichai", "Fatima Jinnah", "Abdul Sattar Edhi", "Arfa Karim", "Shoaib Akhtar", "Mahira Khan",
           "Ali Zafar", "Ayesha Omar", "Wasim Akram", "Angela Merkel", "Satya Nadella", "Taylor Swift", "Lionel Messi",
           "Shahid Afridi", "Atif Aslam", "Hina Rabbani", "Abdus Salam", "Mark Zuckerberg", "Jack Ma",
           "Sana Mir", "Javed Iqbal", "Nusrat Fateh", "Ahmed Ali"]
LOCATIONS = ["Hawaii", "Mountain View", "Lahore", "Karachi", "Islamabad", "Peshawar", "Quetta", "Multan", "London",
             "Paris", "Dubai", "New York", "Tokyo", "Faisalabad", "Rawalpindi", "Swat", "Gilgit", "Hunza", "Murree",
             "Sialkot", "Berlin", "Toronto", "Istanbul", "Beijing", "Riyadh", "Sydney", "Chicago", "Hyderabad",
             "Skardu", "Gwadar"]
ORGANIZATIONS = ["Google", "Microsoft", "NUST", "PIA", "Apple", "Amazon", "LUMS", "Unilever", "Tesla", "Meta",
                 "United Nations", "World Bank", "Habib Bank", "Pakistan Cricket Board", "Engro", "Jazz", "Netflix",
                 "Samsung", "COMSATS", "FAST University", "Careem", "Daraz", "Telenor", "Nestle", "UNICEF", "Toyota",
                 "Systems Limited", "Edhi Foundation", "Punjab University", "WAPDA"]

TRAIN_TEMPLATES = [
    "{PER} was born in {LOC}", "{ORG} is based in {LOC}", "{PER} works at {ORG}", "{PER} visited {LOC} last year",
    "{PER} and {PER} met in {LOC}", "{ORG} opened a new office in {LOC}", "{PER} is the chief executive of {ORG}",
    "{PER} studied at {ORG}", "{PER} moved from {LOC} to {LOC}", "{ORG} hired {PER} in {LOC}",
    "{PER} gave a speech in {LOC}", "students from {ORG} visited {LOC}", "{PER} lives in {LOC}",
    "{PER} joined {ORG} in march", "the head office of {ORG} is in {LOC}", "{PER} travelled to {LOC} with {PER}",
    "{ORG} signed a deal with {ORG}", "{PER} met the team of {ORG}", "yesterday {PER} arrived in {LOC}",
    "{PER} said that {ORG} will grow", "the weather in {LOC} is pleasant today", "{ORG} announced profits in {LOC}",
    "{PER} called {PER} from {LOC}", "many people from {LOC} work for {ORG}",
]
TEST_TEMPLATES = [  # sentence structures never seen in training
    "{PER} went to {LOC}", "{PER} founded {ORG}", "last week {PER} left {LOC}", "{ORG} has a branch in {LOC}",
    "{PER} is a famous person from {LOC}", "we met {PER} at {ORG}",
]


def tokenize(text: str) -> list[str]:
    """Lower-case and split into words, dropping punctuation (like Keras ``Tokenizer(lower=True)``)."""
    return re.findall(r"[a-z0-9']+", text.lower())


def _fill(template: str, pools: dict[str, list[str]], rng: random.Random) -> tuple[list[str], list[str]]:
    words, tags = [], []
    for part in re.split(r"(\{PER\}|\{LOC\}|\{ORG\})", template):
        if part in ("{PER}", "{LOC}", "{ORG}"):
            kind = {"{PER}": "PERSON", "{LOC}": "LOCATION", "{ORG}": "ORGANIZATION"}[part]
            ent = tokenize(rng.choice(pools[kind]))
            words += ent
            tags += [kind] * len(ent)
        else:
            w = tokenize(part)
            words += w
            tags += ["O"] * len(w)
    return words, tags


@dataclass
class NERDataset:
    train: list[tuple[list[str], list[str]]]
    test_new_sentences: list[tuple[list[str], list[str]]]  # new templates, known entities
    test_unseen_entities: list[tuple[list[str], list[str]]]  # known templates, entities never seen in training


def build_own_dataset(n_train: int = 400, n_test: int = 80, seed: int = 0) -> NERDataset:
    """Template-generated NER dataset. One third of every entity list is held out for the unseen-entity test."""
    rng = random.Random(seed)
    seen, unseen = {}, {}
    for kind, pool in [("PERSON", PERSONS), ("LOCATION", LOCATIONS), ("ORGANIZATION", ORGANIZATIONS)]:
        pool = pool[:]
        keep = [p for p in pool if p in ("Barack Obama", "Hawaii", "Mountain View", "Google")]  # handout entities
        rest = [p for p in pool if p not in keep]
        rng.shuffle(rest)
        k = len(pool) // 3
        unseen[kind] = rest[:k]
        seen[kind] = keep + rest[k:]
    train = [(tokenize(s), t) for s, t in zip(HANDOUT_SENTENCES, HANDOUT_LABELS)]
    train += [_fill(rng.choice(TRAIN_TEMPLATES), seen, rng) for _ in range(n_train - len(train))]
    test_new = [_fill(rng.choice(TEST_TEMPLATES), seen, rng) for _ in range(n_test)]
    test_unseen = [_fill(rng.choice(TRAIN_TEMPLATES + TEST_TEMPLATES), unseen, rng) for _ in range(n_test)]
    return NERDataset(train, test_new, test_unseen)


def handout_dataset() -> list[tuple[list[str], list[str]]]:
    return [(tokenize(s), t) for s, t in zip(HANDOUT_SENTENCES, HANDOUT_LABELS)]


def build_vocab(sentences) -> Vocab:
    return Vocab(w for words, _ in sentences for w in words)


def encode(sentences, vocab: Vocab, max_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    X = pad_batch([vocab.encode(w) for w, _ in sentences], 0, max_len)
    y = pad_batch([[TAGS.index(t) for t in tags] for _, tags in sentences], IGNORE, X.shape[1])
    return X, y


# ---------------------------------------------------------------- model
CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


class NERTagger(nn.Module):
    """Embedding(vocab, 50) -> RNN(units, return_sequences=True) -> Dropout(0.1) -> Linear(units, n_tags) per word."""

    def __init__(self, vocab_size: int, embed_dim: int = 50, units: int = 50, dropout: float = 0.1,
                 cell: str = "rnn", bidirectional: bool = False, n_tags: int = len(TAGS)) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = CELLS[cell](embed_dim, units, batch_first=True, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(units * (2 if bidirectional else 1), n_tags)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (batch, time) -> (batch, time, n_tags) logits
        h, _ = self.rnn(self.embedding(x))
        return self.out(self.dropout(h))


# ---------------------------------------------------------------- training / evaluation
@dataclass
class NERConfig:
    units: int = 50
    embed_dim: int = 50
    epochs: int = 3
    batch_size: int = 2
    lr: float = 1e-3
    dropout: float = 0.1
    cell: str = "rnn"
    bidirectional: bool = False
    word_dropout: float = 0.0  # probability of replacing a training word by <unk> (teaches the model unknown words)
    seed: int = 42


@dataclass
class NERHistory:
    loss: list[float] = field(default_factory=list)
    accuracy: list[float] = field(default_factory=list)  # token accuracy on real (non-padding) words
    epoch_time: list[float] = field(default_factory=list)


def train_tagger(train_sents, vocab: Vocab, cfg: NERConfig, verbose: bool = False) -> tuple[NERTagger, NERHistory]:
    set_seed(cfg.seed)
    X, y = encode(train_sents, vocab)
    model = NERTagger(len(vocab), cfg.embed_dim, cfg.units, cfg.dropout, cfg.cell, cfg.bidirectional)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)  # padding does not count
    gen = torch.Generator().manual_seed(cfg.seed)
    hist = NERHistory()
    for epoch in range(cfg.epochs):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(X), generator=gen)
        tot, correct, count = 0.0, 0, 0
        for i in range(0, len(X), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            xb = X[idx]
            if cfg.word_dropout:
                drop = (torch.rand(xb.shape, generator=gen) < cfg.word_dropout) & (xb != 0)
                xb = xb.masked_fill(drop, vocab.stoi[UNK])
            logits = model(xb)
            loss = loss_fn(logits.reshape(-1, len(TAGS)), y[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            mask = y[idx] != IGNORE
            n = int(mask.sum())
            tot += loss.item() * n; count += n
            correct += int((logits.argmax(-1)[mask] == y[idx][mask]).sum())
        hist.loss.append(tot / count); hist.accuracy.append(correct / count)
        hist.epoch_time.append(time.perf_counter() - t0)
        if verbose:
            print(f"Epoch {epoch + 1}/{cfg.epochs} - loss: {hist.loss[-1]:.4f} - accuracy: {hist.accuracy[-1]:.4f}")
    return model, hist


@torch.no_grad()
def predict_tags(model: NERTagger, vocab: Vocab, sentences: list[list[str]]) -> list[list[str]]:
    model.eval()
    X = pad_batch([vocab.encode(w) for w in sentences])
    pred = model(X).argmax(-1)
    return [[TAGS[int(p)] for p in pred[i, : len(w)]] for i, w in enumerate(sentences)]


def evaluate_tagger(model, vocab, sents) -> dict:
    """Token accuracy, accuracy on entity words, and per-class precision / recall / F1 (entity classes only)."""
    pred = predict_tags(model, vocab, [w for w, _ in sents])
    gold = [t for _, tags in sents for t in tags]
    flat = [t for p in pred for t in p]
    gold_a, pred_a = np.array(gold), np.array(flat)
    res = {"token_accuracy": float((gold_a == pred_a).mean()),
           "entity_word_accuracy": float((gold_a == pred_a)[gold_a != "O"].mean())}
    f1s = []
    for tag in TAGS[1:]:
        tp = int(((pred_a == tag) & (gold_a == tag)).sum())
        p = tp / max(int((pred_a == tag).sum()), 1)
        r = tp / max(int((gold_a == tag).sum()), 1)
        f = 2 * p * r / (p + r) if p + r else 0.0
        res[tag] = {"precision": p, "recall": r, "f1": f}
        f1s.append(f)
    res["macro_f1"] = float(np.mean(f1s))
    cm = np.zeros((len(TAGS), len(TAGS)), dtype=int)
    for g, p in zip(gold, flat):
        cm[TAGS.index(g), TAGS.index(p)] += 1
    res["confusion_matrix"] = cm.tolist()
    return res


def config_dict(cfg: NERConfig) -> dict:
    return asdict(cfg)


__all__ = ["TAGS", "PAD", "UNK", "HANDOUT_SENTENCES", "HANDOUT_LABELS", "tokenize", "build_own_dataset",
           "handout_dataset", "build_vocab", "encode", "NERTagger", "NERConfig", "train_tagger", "predict_tags",
           "evaluate_tagger"]
