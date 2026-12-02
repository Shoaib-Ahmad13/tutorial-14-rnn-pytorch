"""Tutorial 14_B — English → Urdu translation with an RNN encoder-decoder (sequence-to-sequence).

Encoder: Embedding(128) → RNN(256) reads the English sentence; its final hidden state summarises the sentence.
Decoder: Embedding(128) → RNN(256) starts from that state and produces the Urdu sentence word by word,
         Linear(vocab) + softmax chooses the next word.

Teacher forcing (training)        decoder input  = <sos> w1 w2 ... wn
                                  decoder target =  w1   w2 ... wn <eos>
Inference (greedy decoding)       start with <sos>, feed back the predicted word, stop at <eos> or max length.

Fixes compared with the handout's Keras code (see README):
* the handout feeds the *full* Urdu sentence to the decoder and asks it to output the sentence shifted one step to the
  **right** (target[t] = input[t-1]); the decoder only has to copy the previous input word, so it never learns to
  translate. Here the target is shifted to the left with explicit <sos>/<eos> tokens, as in standard teacher forcing;
* the handout translates with a single forward pass using an all-zeros decoder input; a decoder that was trained with
  real words as input cannot produce a sentence that way. Here the decoder generates one word at a time;
* padding is ignored by the loss, and punctuation is split from words (``Tokenizer(filters='')`` keeps "you?" as one token).
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from rnn14.common import EOS, PAD, SOS, UNK, Vocab, pad_batch, set_seed


def tokenize_en(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+|[.,!?]", text.lower())


def tokenize_ur(text: str) -> list[str]:
    return re.findall(r"[^\s۔؟،!.,?]+|[۔؟،!.,?]", text)


def build_vocabs(pairs) -> tuple[Vocab, Vocab]:
    src = Vocab((t for e, _ in pairs for t in tokenize_en(e)), specials=(PAD, UNK))
    tgt = Vocab((t for _, u in pairs for t in tokenize_ur(u)), specials=(PAD, UNK, SOS, EOS))
    return src, tgt


def encode_pairs(pairs, src: Vocab, tgt: Vocab, mode: str = "teacher_forcing"):
    """Return (encoder input, decoder input, decoder target) tensors.

    ``mode="teacher_forcing"`` (correct)   dec_in = <sos> y,   target = y <eos>
    ``mode="handout"`` (for comparison)    dec_in = y,         target = [0] + y[:-1]   (shifted right, as in the handout)
    """
    X = pad_batch([src.encode(tokenize_en(e)) for e, _ in pairs])
    ys = [tgt.encode(tokenize_ur(u)) for _, u in pairs]
    sos, eos = tgt.stoi[SOS], tgt.stoi[EOS]
    if mode == "teacher_forcing":
        dec_in = pad_batch([[sos] + y for y in ys])
        target = pad_batch([y + [eos] for y in ys], length=dec_in.shape[1])
    elif mode == "handout":
        dec_in = pad_batch(ys)
        target = torch.zeros_like(dec_in)
        target[:, 1:] = dec_in[:, :-1]
    else:
        raise ValueError(mode)
    return X, dec_in, target


CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, embed_dim: int = 128, units: int = 256,
                 cell: str = "rnn", dropout: float = 0.0) -> None:
        super().__init__()
        self.cell = cell
        self.src_emb = nn.Embedding(src_vocab, embed_dim, padding_idx=0)
        self.tgt_emb = nn.Embedding(tgt_vocab, embed_dim, padding_idx=0)
        self.encoder = CELLS[cell](embed_dim, units, batch_first=True)
        self.decoder = CELLS[cell](embed_dim, units, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(units, tgt_vocab)

    def encode(self, src: torch.Tensor):
        lengths = (src != 0).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.dropout(self.src_emb(src)), lengths, batch_first=True,
                                                   enforce_sorted=False)
        _, state = self.encoder(packed)  # final state of the last *real* word (padding skipped)
        return state

    def decode_step(self, tokens: torch.Tensor, state):
        h, state = self.decoder(self.dropout(self.tgt_emb(tokens)), state)
        return self.out(self.dropout(h)), state

    def forward(self, src: torch.Tensor, dec_in: torch.Tensor) -> torch.Tensor:
        logits, _ = self.decode_step(dec_in, self.encode(src))
        return logits

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, sos: int, eos: int, max_len: int = 20) -> list[list[int]]:
        self.eval()
        state = self.encode(src)
        tok = torch.full((src.shape[0], 1), sos, dtype=torch.long)
        out, done = [], torch.zeros(src.shape[0], dtype=torch.bool)
        for _ in range(max_len):
            logits, state = self.decode_step(tok, state)
            tok = logits.argmax(-1)
            out.append(tok.squeeze(1))
            done |= tok.squeeze(1) == eos
            if done.all():
                break
        seqs = torch.stack(out, 1).tolist()
        return [s[: s.index(eos)] if eos in s else s for s in seqs]


@dataclass
class Seq2SeqConfig:
    units: int = 256
    embed_dim: int = 128
    cell: str = "rnn"
    epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-3
    dropout: float = 0.0
    clip: float = 1.0  # gradient clipping (keeps the simple RNN stable)
    seed: int = 42


@dataclass
class Seq2SeqHistory:
    loss: list[float] = field(default_factory=list)
    accuracy: list[float] = field(default_factory=list)  # next-word accuracy on non-padding positions (teacher forcing)
    test_bleu: list[float] = field(default_factory=list)
    test_exact: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)


def train_seq2seq(train_pairs, src: Vocab, tgt: Vocab, cfg: Seq2SeqConfig, test_pairs=None, eval_every: int = 10,
                  mode: str = "teacher_forcing", verbose: bool = False):
    set_seed(cfg.seed)
    X, dec_in, target = encode_pairs(train_pairs, src, tgt, mode)
    model = Seq2Seq(len(src), len(tgt), cfg.embed_dim, cfg.units, cfg.cell, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    gen = torch.Generator().manual_seed(cfg.seed)
    hist = Seq2SeqHistory()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(X), generator=gen)
        tot, correct, count = 0.0, 0, 0
        for i in range(0, len(X), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            logits = model(X[idx], dec_in[idx])
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), target[idx].reshape(-1))
            opt.zero_grad(); loss.backward()
            if cfg.clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            mask = target[idx] != 0
            n = int(mask.sum())
            tot += loss.item() * n; count += n
            correct += int((logits.argmax(-1)[mask] == target[idx][mask]).sum())
        hist.loss.append(tot / count); hist.accuracy.append(correct / count)
        hist.epoch_time.append(time.perf_counter() - t0)
        if test_pairs and (epoch % eval_every == 0 or epoch == cfg.epochs):
            m = evaluate_translation(model, src, tgt, test_pairs)
            hist.test_bleu.append(m["bleu"]); hist.test_exact.append(m["exact_match"])
        if verbose and (epoch % max(cfg.epochs // 10, 1) == 0):
            print(f"Epoch {epoch}/{cfg.epochs} - loss: {hist.loss[-1]:.4f} - accuracy: {hist.accuracy[-1]:.4f}")
    return model, hist


def translate(model: Seq2Seq, src: Vocab, tgt: Vocab, sentences: list[str], max_len: int = 20) -> list[str]:
    X = pad_batch([src.encode(tokenize_en(s)) or [src.stoi[UNK]] for s in sentences])
    ids = model.greedy_decode(X, tgt.stoi[SOS], tgt.stoi[EOS], max_len)
    return [detokenize_ur(tgt.decode(s)) for s in ids]


def detokenize_ur(tokens: list[str]) -> str:
    return re.sub(r"\s+([۔؟،!.,?])", r"\1", " ".join(tokens))


def bleu(references: list[list[str]], hypotheses: list[list[str]], max_n: int = 4) -> float:
    """Corpus BLEU-4 with add-one smoothing for n > 1 (short sentences), 0-1 scale."""
    log_p = 0.0
    for n in range(1, max_n + 1):
        match = total = 0
        for ref, hyp in zip(references, hypotheses):
            r = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
            h = Counter(tuple(hyp[i : i + n]) for i in range(len(hyp) - n + 1))
            match += sum(min(c, r[g]) for g, c in h.items())
            total += max(len(hyp) - n + 1, 0)
        p = (match + (n > 1)) / (total + (n > 1)) if total + (n > 1) else 0.0
        if p == 0:
            return 0.0
        log_p += math.log(p) / max_n
    ref_len = sum(len(r) for r in references)
    hyp_len = sum(len(h) for h in hypotheses)
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    return bp * math.exp(log_p)


def evaluate_translation(model, src: Vocab, tgt: Vocab, pairs) -> dict:
    hyps = translate(model, src, tgt, [e for e, _ in pairs])
    ref_t = [tokenize_ur(u) for _, u in pairs]
    hyp_t = [tokenize_ur(h) for h in hyps]
    exact = sum(r == h for r, h in zip(ref_t, hyp_t)) / len(pairs)
    tok_acc = sum(sum(a == b for a, b in zip(r, h)) for r, h in zip(ref_t, hyp_t)) / sum(len(r) for r in ref_t)
    return {"bleu": bleu(ref_t, hyp_t), "exact_match": exact, "word_accuracy": tok_acc, "translations": hyps}


def config_dict(cfg: Seq2SeqConfig) -> dict:
    return asdict(cfg)
