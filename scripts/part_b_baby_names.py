"""Tutorial 14_B task — one-to-many RNN for baby-name generation.

Usage:
    python scripts/part_b_baby_names.py
"""

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rnn14.common import FIGURES_DIR, RESULTS_DIR, save_json  # noqa: E402
from rnn14.names import (ALPHABET, GENDERS, NameConfig, export_census_names, load_names, split_names,  # noqa: E402
                         train_name_generator)
from rnn14.plots import plot_curves  # noqa: E402

OUT = RESULTS_DIR / "part_b"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    export_census_names()
    data = load_names()
    train, val = split_names(data)
    known = {n for n, _ in data}
    results = {"dataset": {"names": len(data), "boys": sum(g == 0 for _, g in data), "girls": sum(g == 1 for _, g in data),
                           "train": len(train), "val": len(val)}}

    models, curves = {}, {}
    for cell in ["rnn", "gru", "lstm"]:
        model, hist = train_name_generator(train, val, NameConfig(cell=cell, epochs=40))
        models[cell] = model
        label = "SimpleRNN" if cell == "rnn" else cell.upper()
        curves[f"{label} train"] = {"loss": hist.loss}
        curves[f"{label} validation"] = {"loss": hist.val_loss}
        results.setdefault("models", {})[cell] = {"best_epoch": hist.best_epoch, "epochs_run": len(hist.loss),
                                                  "best_val_loss": min(hist.val_loss), "train_loss": hist.loss,
                                                  "val_loss": hist.val_loss}
        print(f"{label}: best val loss {min(hist.val_loss):.3f} at epoch {hist.best_epoch} ({len(hist.loss)} run)")
    plot_curves(curves, keys=("loss",), title="Baby-name generator — training vs validation loss (early stopping)",
                path=FIGURES_DIR / "b_names_curves.png")

    # Generate with the SimpleRNN (the tutorial's model) at several temperatures
    model = models["rnn"]
    gen = torch.Generator().manual_seed(7)
    samples = {}
    for temp in (0.5, 0.8, 1.2):
        for gender in GENDERS:
            names = model.generate(gender, n=500, temperature=temp, generator=gen)
            lower = [n.lower() for n in names]
            samples[f"{gender}_T{temp}"] = {
                "examples": names[:15],
                "novel_fraction": float(np.mean([n not in known for n in lower])),
                "unique_fraction": len(set(lower)) / len(lower),
                "mean_length": float(np.mean([len(n) for n in lower])),
            }
            print(f"{gender:4} T={temp}: novel {samples[f'{gender}_T{temp}']['novel_fraction']:.0%}, "
                  f"unique {samples[f'{gender}_T{temp}']['unique_fraction']:.0%} -> {', '.join(names[:10])}")
    results["samples_simplernn"] = samples

    # Gender consistency: of the generated names that are real names, how many have the requested gender?
    gender_of = {}
    for n, g in data:
        gender_of.setdefault(n, set()).add(g)
    results["gender_consistency"] = {}
    for cell, m in models.items():
        gen = torch.Generator().manual_seed(3)
        row = {}
        for gi, gender in enumerate(GENDERS):
            lower = [n.lower() for n in m.generate(gender, n=1000, temperature=0.8, generator=gen)]
            hits = [gender_of[n] for n in lower if n in gender_of and len(gender_of[n]) == 1]
            row[gender] = sum(gi in h for h in hits) / max(len(hits), 1)
        results["gender_consistency"][cell] = row
        print(f"{cell}: generated real names with the requested gender: {row}")
    gen = torch.Generator().manual_seed(7)
    results["samples_gru"] = {g: models["gru"].generate(g, n=15, temperature=0.8, generator=gen) for g in GENDERS}

    # Compare statistics of real vs generated names (T = 0.8)
    gen = torch.Generator().manual_seed(11)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    for gi, gender in enumerate(GENDERS):
        real = [n for n, g in data if g == gi]
        fake = [n.lower() for n in model.generate(gender, n=len(real), temperature=0.8, generator=gen)]
        rc, fc = Counter(n[0] for n in real), Counter(n[0] for n in fake if n)
        x = np.arange(26)
        if gi == 0:
            axes[0].bar(x - 0.2, [rc[c] / len(real) for c in ALPHABET], 0.4, label="real boy names")
            axes[0].bar(x + 0.2, [fc[c] / len(fake) for c in ALPHABET], 0.4, label="generated boy names")
            axes[0].set_xticks(x, ALPHABET); axes[0].set_title("First letter — boys"); axes[0].legend()
        else:
            axes[1].bar(x - 0.2, [rc[c] / len(real) for c in ALPHABET], 0.4, label="real girl names")
            axes[1].bar(x + 0.2, [fc[c] / len(fake) for c in ALPHABET], 0.4, label="generated girl names")
            axes[1].set_xticks(x, ALPHABET); axes[1].set_title("First letter — girls"); axes[1].legend()
        bins = np.arange(1.5, 13.5)
        axes[2].hist([len(n) for n in real], bins, alpha=0.5, density=True, label=f"real {gender}")
        axes[2].hist([len(n) for n in fake], bins, alpha=0.5, density=True, histtype="step", linewidth=2,
                     label=f"generated {gender}")
        lc = Counter(n[-1] for n in fake if n)
        results.setdefault("last_letter_a", {})[gender] = {"real": sum(n.endswith("a") for n in real) / len(real),
                                                            "generated": lc["a"] / len(fake)}
    axes[2].set(title="Name length", xlabel="characters"); axes[2].legend(fontsize=8)
    fig.suptitle("Real vs generated names (SimpleRNN, temperature 0.8)", fontsize=13)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "b_names_statistics.png", dpi=120)
    print("Names ending in 'a':", results["last_letter_a"])
    save_json(results, OUT / "baby_names_results.json")


if __name__ == "__main__":
    main()
