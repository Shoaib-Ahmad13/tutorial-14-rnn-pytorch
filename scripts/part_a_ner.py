"""Tutorial 14_A — RNN for Named Entity Recognition: handout example, own dataset, and the tasks
(changing units, epochs and learning rate), plus two extra improvements (word dropout, bidirectional RNN).

Usage:
    python scripts/part_a_ner.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from rnn14.common import FIGURES_DIR, RESULTS_DIR, save_json  # noqa: E402
from rnn14.ner import (TAGS, NERConfig, build_own_dataset, build_vocab, evaluate_tagger, handout_dataset,  # noqa: E402
                       predict_tags, tokenize, train_tagger)
from rnn14.plots import plot_confusion, plot_curves, plot_sweep, plot_tagged_sentences  # noqa: E402

OUT = RESULTS_DIR / "part_a"
SEEDS = [0, 1, 2]
BASE = dict(units=50, embed_dim=50, epochs=10, batch_size=16, lr=1e-3, dropout=0.1)  # baseline for own dataset
TEST_SETS = {"test_new_sentences": "New sentences (known entities)",
             "test_unseen_entities": "Unseen entities (names never seen in training)"}
MY_SENTENCES = ["Babar Azam was born in Lahore", "Imran Khan visited Karachi with Wasim Akram",
                "Google opened a new office in Islamabad", "Malala Yousafzai studied at LUMS",
                "Barack Obama went to Hawaii", "Zainab Abbas works at Microsoft in Dubai",
                "Hamza Tariq travelled to Skardu last year"]


def run(train_sents, vocab, data, **overrides):
    """Train with 3 seeds; return mean/std of macro-F1 and token accuracy on both test sets, plus seed-0 model."""
    scores = {k: {"macro_f1": [], "token_accuracy": [], "entity_word_accuracy": []} for k in TEST_SETS}
    first = None
    for seed in SEEDS:
        cfg = NERConfig(**{**BASE, **overrides, "seed": seed})
        model, hist = train_tagger(train_sents, vocab, cfg)
        first = first or (model, hist, cfg)
        for k in TEST_SETS:
            r = evaluate_tagger(model, vocab, getattr(data, k))
            for m in scores[k]:
                scores[k][m].append(r[m])
    summary = {k: {m: [float(np.mean(v)), float(np.std(v))] for m, v in d.items()} for k, d in scores.items()}
    return summary, first


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    # ---------------- 1. Handout example (2 sentences, 3 epochs, batch 2) with the bugs fixed
    hd = handout_dataset()
    vocab_h = build_vocab(hd)
    test_words = tokenize("Barack Obama went to Hawaii")
    handout = {}
    for epochs in (3, 50):
        model, hist = train_tagger(hd, vocab_h, NERConfig(epochs=epochs, batch_size=2, seed=42))
        handout[epochs] = {"loss": hist.loss, "accuracy": hist.accuracy,
                           "prediction": list(zip(test_words, predict_tags(model, vocab_h, [test_words])[0]))}
        print(f"Handout model, {epochs} epochs:", handout[epochs]["prediction"])
    results["handout"] = handout

    # ---------------- 2. Own dataset
    data = build_own_dataset()
    vocab = build_vocab(data.train)
    results["dataset"] = {"train_sentences": len(data.train), "test_new_sentences": len(data.test_new_sentences),
                          "test_unseen_entities": len(data.test_unseen_entities), "vocab_size": len(vocab),
                          "examples": [" ".join(w) for w, _ in data.train[:6]]}
    with open(ROOT / "data" / "ner_dataset.tsv", "w") as f:  # CoNLL-style file: word<TAB>tag, blank line between sentences
        for name in ["train", "test_new_sentences", "test_unseen_entities"]:
            f.write(f"# {name}\n")
            for words, tags in getattr(data, name):
                f.writelines(f"{w}\t{t}\n" for w, t in zip(words, tags))
                f.write("\n")

    base_summary, (model, hist, _) = run(data.train, vocab, data)
    results["baseline"] = {"config": BASE, "scores": base_summary}
    r_unseen = evaluate_tagger(model, vocab, data.test_unseen_entities)
    results["baseline"]["per_class_unseen_seed0"] = {t: r_unseen[t] for t in TAGS[1:]}
    plot_confusion(r_unseen["confusion_matrix"], title="Baseline RNN — unseen-entity test set",
                   path=FIGURES_DIR / "a_baseline_confusion_unseen.png")
    print("Baseline:", {k: v["macro_f1"] for k, v in base_summary.items()})

    my_words = [tokenize(s) for s in MY_SENTENCES]
    results["baseline"]["my_sentences"] = [list(zip(w, t)) for w, t in zip(my_words, predict_tags(model, vocab, my_words))]
    plot_tagged_sentences(my_words, predict_tags(model, vocab, my_words), "Baseline RNN — own test sentences",
                          path=FIGURES_DIR / "a_baseline_my_sentences.png")

    # ---------------- 3. Tasks: units, epochs, learning rate
    sweeps = {
        "units": ([4, 8, 16, 32, 50, 128, 256], False),
        "epochs": ([1, 2, 3, 5, 10, 20, 40], False),
        "lr": ([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1], True),
    }
    labels = {"units": "Number of RNN units", "epochs": "Number of epochs", "lr": "Learning rate"}
    results["sweeps"] = {}
    for param, (values, log_x) in sweeps.items():
        rows, curves = [], {}
        for v in values:
            s, (_, h, _) = run(data.train, vocab, data, **{param: v})
            rows.append({"value": v, "scores": s})
            if param != "epochs":
                curves[f"{param}={v:g}"] = {"loss": h.loss, "accuracy": h.accuracy}
            print(f"{param}={v}: " + ", ".join(f"{k}: {s[k]['macro_f1'][0]:.3f}" for k in TEST_SETS))
        results["sweeps"][param] = rows
        plot_sweep(values, {TEST_SETS[k]: ([r["scores"][k]["macro_f1"][0] for r in rows],
                                           [r["scores"][k]["macro_f1"][1] for r in rows]) for k in TEST_SETS},
                   labels[param], "Entity macro-F1 (mean ± std, 3 seeds)", f"Effect of {labels[param].lower()}",
                   log_x, FIGURES_DIR / f"a_sweep_{param}.png")
        if curves:
            plot_curves(curves, title=f"Training curves — {labels[param].lower()}", path=FIGURES_DIR / f"a_curves_{param}.png",
                        log_y_loss=True)

    # ---------------- 4. Extra: improving generalisation to unseen words
    variants = {
        "Baseline (SimpleRNN)": {},
        "+ word dropout 0.1": {"word_dropout": 0.1},
        "Bidirectional RNN": {"bidirectional": True},
        "Bidirectional RNN + word dropout": {"bidirectional": True, "word_dropout": 0.1},
        "Bidirectional LSTM + word dropout": {"bidirectional": True, "word_dropout": 0.1, "cell": "lstm"},
    }
    results["improvements"] = {}
    best_model = None
    for name, kw in variants.items():
        s, (m, _, _) = run(data.train, vocab, data, **kw)
        results["improvements"][name] = {"overrides": kw, "scores": s}
        if name == "Bidirectional RNN + word dropout":
            best_model = m
        print(name, {k: round(s[k]["macro_f1"][0], 3) for k in TEST_SETS})
    preds = predict_tags(best_model, vocab, my_words)
    results["improvements"]["my_sentences_best"] = [list(zip(w, t)) for w, t in zip(my_words, preds)]
    plot_tagged_sentences(my_words, preds, "Bidirectional RNN + word dropout — own test sentences",
                          path=FIGURES_DIR / "a_best_my_sentences.png")
    ex = data.test_unseen_entities[:8]
    plot_tagged_sentences([w for w, _ in ex], predict_tags(best_model, vocab, [w for w, _ in ex]),
                          "Unseen-entity test sentences (red border = wrong)", gold=[t for _, t in ex],
                          path=FIGURES_DIR / "a_best_unseen_examples.png")

    save_json(results, OUT / "results.json")
    print(f"\nSaved results to {OUT} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
