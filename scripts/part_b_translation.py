"""Tutorial 14_B — English → Urdu translation with an RNN encoder-decoder: handout example (bug fixed and buggy
version for comparison), own dataset, and the tasks (units, epochs, learning rate; plus SimpleRNN vs GRU vs LSTM).

Usage:
    python scripts/part_b_translation.py
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rnn14.common import FIGURES_DIR, RESULTS_DIR, pad_batch, save_json  # noqa: E402
from rnn14.plots import plot_curves, plot_sweep  # noqa: E402
from rnn14.translation import (Seq2SeqConfig, build_vocabs, evaluate_translation, tokenize_en,  # noqa: E402
                               train_seq2seq, translate)
from rnn14.translation_data import CONVERSATION, HANDOUT_PAIRS, build_dataset  # noqa: E402

OUT = RESULTS_DIR / "part_b"
SEEDS = [0, 1, 2]
BASE = dict(units=256, embed_dim=128, cell="rnn", epochs=100, batch_size=32, lr=1e-3)
MY_SENTENCES = ["This is my bicycle.", "I need a new watch.", "Where is the laptop?", "The house is very big.",
                "I love programming.", "What is your name?", "I am learning Urdu.", "Where is the mirror?"]


def run(train, test, src, tgt, **overrides):
    scores = {"bleu": [], "exact_match": [], "word_accuracy": []}
    first = None
    for seed in SEEDS:
        cfg = Seq2SeqConfig(**{**BASE, **overrides, "seed": seed})
        model, hist = train_seq2seq(train, src, tgt, cfg, test_pairs=test, eval_every=5)
        first = first or (model, hist)
        r = evaluate_translation(model, src, tgt, test)
        for k in scores:
            scores[k].append(r[k])
    return {k: [float(np.mean(v)), float(np.std(v))] for k, v in scores.items()}, first


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    # ---------------- 1. Handout example: 4 sentence pairs, SimpleRNN(256), 100 epochs
    src_h, tgt_h = build_vocabs(HANDOUT_PAIRS)
    queries = [e for e, _ in HANDOUT_PAIRS] + [" I love Programming"]  # last one = the handout's example call
    fixed, hf = train_seq2seq(HANDOUT_PAIRS, src_h, tgt_h, Seq2SeqConfig(epochs=100, seed=42))
    buggy, hb = train_seq2seq(HANDOUT_PAIRS, src_h, tgt_h, Seq2SeqConfig(epochs=100, seed=42), mode="handout")
    # the handout's translate(): one forward pass with an all-zeros decoder input
    X = pad_batch([src_h.encode(tokenize_en(q)) for q in queries], length=10)
    with torch.no_grad():
        buggy.eval()
        out = buggy(X, torch.zeros_like(X)).argmax(-1)
    buggy_tr = [" ".join(t for t in tgt_h.decode(row.tolist()) if t not in ("<pad>",)) for row in out]
    results["handout"] = {
        "fixed": {"train_accuracy": hf.accuracy, "loss": hf.loss,
                  "translations": dict(zip(queries, translate(fixed, src_h, tgt_h, queries)))},
        "handout_version": {"train_accuracy": hb.accuracy, "loss": hb.loss, "translations": dict(zip(queries, buggy_tr))},
    }
    for q in queries:
        print(f"{q!r:28} fixed: {results['handout']['fixed']['translations'][q]:30} | handout version: {results['handout']['handout_version']['translations'][q]}")
    plot_curves({"Fixed (teacher forcing)": {"loss": hf.loss, "accuracy": hf.accuracy},
                 "Handout version (target shifted right)": {"loss": hb.loss, "accuracy": hb.accuracy}},
                title="Handout example — 4 sentence pairs", path=FIGURES_DIR / "b_handout_curves.png", log_y_loss=True)

    # ---------------- 2. Own dataset
    train, test = build_dataset()
    src, tgt = build_vocabs(train)
    with open(ROOT / "data" / "en_ur_pairs.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["split", "english", "urdu"])
        w.writerows([("train", e, u) for e, u in train] + [("test", e, u) for e, u in test])
    results["dataset"] = {"train_pairs": len(train), "test_pairs": len(test), "conversation_pairs": len(CONVERSATION),
                          "english_vocab": len(src), "urdu_vocab": len(tgt)}

    base, (model, hist) = run(train, test, src, tgt)
    r = evaluate_translation(model, src, tgt, test)
    results["baseline"] = {"config": BASE, "scores": base,
                           "test_examples": [{"english": e, "reference": u, "model": h}
                                             for (e, u), h in zip(test, r["translations"])],
                           "my_sentences": dict(zip(MY_SENTENCES, translate(model, src, tgt, MY_SENTENCES))),
                           "train_loss": hist.loss, "train_accuracy": hist.accuracy}
    print("Baseline SimpleRNN:", base)

    # ---------------- 3. Tasks: units, learning rate, epochs (+ cell type)
    sweeps = {"units": ([32, 64, 128, 256, 512], False), "lr": ([1e-4, 3e-4, 1e-3, 3e-3, 1e-2], True)}
    labels = {"units": "Number of RNN units", "lr": "Learning rate"}
    results["sweeps"] = {}
    for param, (values, log_x) in sweeps.items():
        rows, curves = [], {}
        for v in values:
            s, (_, h) = run(train, test, src, tgt, **{param: v})
            rows.append({"value": v, "scores": s})
            curves[f"{param}={v:g}"] = {"loss": h.loss, "accuracy": h.accuracy}
            print(f"{param}={v}: BLEU {s['bleu'][0]:.3f} ± {s['bleu'][1]:.3f}, exact {s['exact_match'][0]:.3f}")
        results["sweeps"][param] = rows
        plot_sweep(values, {"Test BLEU": ([r["scores"]["bleu"][0] for r in rows], [r["scores"]["bleu"][1] for r in rows]),
                            "Test exact match": ([r["scores"]["exact_match"][0] for r in rows],
                                                 [r["scores"]["exact_match"][1] for r in rows])},
                   labels[param], "Score (mean ± std, 3 seeds)", f"SimpleRNN translation — {labels[param].lower()}",
                   log_x, FIGURES_DIR / f"b_sweep_{param}.png")
        plot_curves(curves, title=f"Training curves — {labels[param].lower()}", path=FIGURES_DIR / f"b_curves_{param}.png",
                    log_y_loss=True)

    # epochs: one 200-epoch run per seed, test BLEU measured every 5 epochs
    ep_bleu, ep_exact, ep_loss = [], [], []
    for seed in SEEDS:
        _, h = train_seq2seq(train, src, tgt, Seq2SeqConfig(**{**BASE, "epochs": 200, "seed": seed}), test_pairs=test,
                             eval_every=5)
        ep_bleu.append(h.test_bleu); ep_exact.append(h.test_exact); ep_loss.append(h.loss)
    ep_x = list(range(5, 201, 5))
    results["sweeps"]["epochs"] = {"epochs": ep_x, "bleu_mean": np.mean(ep_bleu, 0).tolist(), "bleu_std": np.std(ep_bleu, 0).tolist(),
                                   "exact_mean": np.mean(ep_exact, 0).tolist(), "train_loss_mean": np.mean(ep_loss, 0).tolist()}
    pick = [9, 19, 39]  # epochs 50, 100, 200
    print("Epochs 50/100/200 BLEU:", [round(results["sweeps"]["epochs"]["bleu_mean"][i], 3) for i in pick])
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(8, 4.3))
    m, s = np.mean(ep_bleu, 0), np.std(ep_bleu, 0)
    ax1.plot(ep_x, m, label="Test BLEU", color="tab:blue"); ax1.fill_between(ep_x, m - s, m + s, alpha=0.2)
    me = np.mean(ep_exact, 0); ax1.plot(ep_x, me, label="Test exact match", color="tab:green")
    ax1.set(xlabel="Epoch", ylabel="Test score (mean of 3 seeds)", title="SimpleRNN translation — effect of the number of epochs")
    ax2 = ax1.twinx(); ax2.plot(range(1, 201), np.mean(ep_loss, 0), color="tab:red", alpha=0.6, label="Training loss")
    ax2.set_yscale("log"); ax2.set_ylabel("Training loss (log)")
    ax1.grid(alpha=0.3); fig.legend(loc="center right", bbox_to_anchor=(0.88, 0.5)); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "b_sweep_epochs.png", dpi=120)

    # cell type
    results["cells"] = {}
    cell_curves = {}
    best = None
    for cell in ["rnn", "gru", "lstm"]:
        s, (m_, h) = run(train, test, src, tgt, cell=cell)
        results["cells"][cell] = s
        cell_curves[cell.upper() if cell != "rnn" else "SimpleRNN"] = {"loss": h.loss, "accuracy": h.accuracy}
        if cell == "gru":
            best = m_
        print(f"{cell}: BLEU {s['bleu'][0]:.3f} ± {s['bleu'][1]:.3f}, exact {s['exact_match'][0]:.3f}")
    plot_curves(cell_curves, title="SimpleRNN vs GRU vs LSTM (256 units)", path=FIGURES_DIR / "b_cells_curves.png", log_y_loss=True)
    rg = evaluate_translation(best, src, tgt, test)
    results["cells"]["gru_test_examples"] = [{"english": e, "reference": u, "model": h}
                                             for (e, u), h in zip(test, rg["translations"])]
    results["cells"]["gru_my_sentences"] = dict(zip(MY_SENTENCES, translate(best, src, tgt, MY_SENTENCES)))

    save_json(results, OUT / "translation_results.json")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
