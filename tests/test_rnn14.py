"""Sanity tests. Run with:  pytest -q"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rnn14.common import UNK, Vocab, pad_batch  # noqa: E402
from rnn14.ner import (HANDOUT_LABELS, HANDOUT_SENTENCES, IGNORE, TAGS, NERConfig, NERTagger,  # noqa: E402
                       build_own_dataset, build_vocab, encode, handout_dataset, predict_tags, tokenize, train_tagger)
from rnn14.names import EOS_I, SOS_I, NameConfig, NameGenerator, encode_names, train_name_generator  # noqa: E402
from rnn14.translation import (Seq2Seq, Seq2SeqConfig, bleu, build_vocabs, encode_pairs, tokenize_en,  # noqa: E402
                               tokenize_ur, train_seq2seq, translate)
from rnn14.translation_data import HANDOUT_PAIRS, NOUNS, TEMPLATES, build_dataset  # noqa: E402


# ---------------- Part A
def test_handout_labels_have_one_label_per_word():
    for s, labels in zip(HANDOUT_SENTENCES, HANDOUT_LABELS):
        assert len(tokenize(s)) == len(labels)


def test_unknown_words_are_kept_and_aligned():
    vocab = build_vocab(handout_dataset())
    words = tokenize("Barack Obama went to Hawaii")
    ids = vocab.encode(words)
    assert len(ids) == len(words) and ids.count(vocab.stoi[UNK]) == 2


def test_padding_labels_are_ignored():
    X, y = encode(handout_dataset() + [(["a"], ["O"])], Vocab(["a"]))
    assert (y[2, 1:] == IGNORE).all() and X[2, 1:].eq(0).all()


def test_own_ner_dataset_is_consistent_and_entities_held_out():
    d = build_own_dataset()
    for words, tags in d.train + d.test_new_sentences + d.test_unseen_entities:
        assert len(words) == len(tags) and set(tags) <= set(TAGS)
    train_words = {w for ws, _ in d.train for w in ws}
    unseen = [w for ws, ts in d.test_unseen_entities for w, t in zip(ws, ts) if t == "PERSON"]
    assert sum(w not in train_words for w in unseen) > len(unseen) / 2


def test_tagger_learns_handout_sentences():
    data = handout_dataset()
    vocab = build_vocab(data)
    model, hist = train_tagger(data, vocab, NERConfig(epochs=60, batch_size=2, seed=0))
    assert predict_tags(model, vocab, [w for w, _ in data]) == [t for _, t in data]
    assert NERTagger(10, bidirectional=True)(torch.ones(2, 5, dtype=torch.long)).shape == (2, 5, len(TAGS))


# ---------------- Part B: translation
def test_urdu_templates_use_gender_agreement():
    for en, ur_m, ur_f in TEMPLATES:
        assert "{n}" in en and "{n}" in ur_m and "{n}" in ur_f
    assert {g for _, g in NOUNS.values()} == {"m", "f"}
    train, test = build_dataset()
    assert not set(test) & set(train)


def test_tokenizers_split_punctuation():
    assert tokenize_en("Hello, how are you?") == ["hello", ",", "how", "are", "you", "?"]
    assert tokenize_ur("ہیلو، آپ کیسے ہیں؟") == ["ہیلو", "،", "آپ", "کیسے", "ہیں", "؟"]


def test_teacher_forcing_shift():
    src, tgt = build_vocabs(HANDOUT_PAIRS)
    X, dec_in, target = encode_pairs(HANDOUT_PAIRS[:1], src, tgt)
    assert dec_in[0, 0] == tgt.stoi["<sos>"]
    n = len(tokenize_ur(HANDOUT_PAIRS[0][1]))  # 6 Urdu tokens
    assert torch.equal(dec_in[0, 1 : n + 1], target[0, :n])  # target is the decoder input shifted LEFT
    assert target[0, n] == tgt.stoi["<eos>"]


def test_seq2seq_memorises_handout_pairs():
    src, tgt = build_vocabs(HANDOUT_PAIRS)
    model, _ = train_seq2seq(HANDOUT_PAIRS, src, tgt, Seq2SeqConfig(epochs=100, cell="gru", seed=0))
    assert translate(model, src, tgt, [e for e, _ in HANDOUT_PAIRS]) == [u for _, u in HANDOUT_PAIRS]
    assert isinstance(Seq2Seq(5, 6, cell="lstm").greedy_decode(torch.ones(2, 3, dtype=torch.long), 2, 3), list)


def test_bleu():
    ref = [["a", "b", "c", "d"]]
    assert abs(bleu(ref, ref) - 1.0) < 1e-9
    assert bleu(ref, [["x", "y", "z", "w"]]) == 0.0


# ---------------- Part B: baby names
def test_name_encoding_and_generation():
    data = [("ali", 0), ("sara", 1), ("zain", 0), ("hina", 1)] * 20
    inp, tgt, g = encode_names(data[:2])
    assert inp[0, 0] == SOS_I and tgt[0, 3] == EOS_I and torch.equal(inp[0, 1:4], tgt[0, :3])
    model, hist = train_name_generator(data, data[:8], NameConfig(epochs=3, early_stopping_patience=None))
    names = model.generate("girl", n=5, generator=torch.Generator().manual_seed(0))
    assert len(names) == 5 and all(n.isalpha() or n == "" for n in names)
    assert isinstance(NameGenerator(cell="lstm").generate("boy", 2), list)
    assert pad_batch([[1], [1, 2]]).shape == (2, 2)
