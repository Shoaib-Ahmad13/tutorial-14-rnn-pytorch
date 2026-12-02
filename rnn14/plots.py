"""Plot helpers shared by both parts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rnn14.ner import TAGS

TAG_COLORS = {"O": "#dddddd", "PERSON": "#8ecae6", "LOCATION": "#95d5b2", "ORGANIZATION": "#ffb703"}


def _save(fig, path: Path | None):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def plot_curves(curves: dict[str, dict[str, list[float]]], keys=("loss", "accuracy"), title: str = "",
                path: Path | None = None, log_y_loss: bool = False):
    """``curves`` maps a label to a dict of metric lists (e.g. {'loss': [...], 'accuracy': [...]})."""
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 4.2))
    for ax, k in zip(np.atleast_1d(axes), keys):
        for label, c in curves.items():
            if k in c and c[k]:
                ax.plot(np.arange(1, len(c[k]) + 1), c[k], label=label)
        ax.set(title=k.replace("_", " ").capitalize(), xlabel="Epoch", ylabel=k.replace("_", " "))
        if log_y_loss and "loss" in k:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    if title:
        fig.suptitle(title, fontsize=13)
    return _save(fig, path)


def plot_sweep(values, series: dict[str, tuple[list[float], list[float]]], xlabel: str, ylabel: str, title: str,
               log_x: bool = False, path: Path | None = None):
    """Mean ± std over seeds for each series (e.g. one line per test set)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for label, (mean, std) in series.items():
        mean, std = np.asarray(mean), np.asarray(std)
        ax.plot(values, mean, marker="o", label=label)
        ax.fill_between(values, mean - std, mean + std, alpha=0.2)
    if log_x:
        ax.set_xscale("log")
    ax.set_xticks(values)
    ax.set_xticklabels([f"{v:g}" for v in values])
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, path)


def plot_tagged_sentences(sentences: list[list[str]], tags: list[list[str]], title: str = "",
                          gold: list[list[str]] | None = None, path: Path | None = None):
    """Each word drawn as a coloured box (colour = predicted entity type); red border = wrong prediction."""
    fig, ax = plt.subplots(figsize=(12, 0.62 * len(sentences) + 0.9))
    ax.set_xlim(0, 100); ax.set_ylim(len(sentences), -0.6); ax.axis("off")
    for i, (words, t) in enumerate(zip(sentences, tags)):
        x = 0.5
        for j, (w, tag) in enumerate(zip(words, t)):
            wrong = gold is not None and gold[i][j] != tag
            width = 1.25 * len(w) + 2.2
            ax.add_patch(plt.Rectangle((x, i - 0.32), width, 0.64, facecolor=TAG_COLORS[tag],
                                       edgecolor="red" if wrong else "white", linewidth=2 if wrong else 1))
            ax.text(x + width / 2, i, w, ha="center", va="center", fontsize=10)
            x += width + 0.6
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in TAG_COLORS.values()]
    ax.legend(handles, TAG_COLORS.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=9)
    if title:
        ax.set_title(title, fontsize=13)
    return _save(fig, path)


def plot_confusion(cm, labels=TAGS, title: str = "", path: Path | None = None):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xlabel="Predicted", ylabel="True", title=title)
    ax.set_xticklabels(labels, rotation=30, ha="right"); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    return _save(fig, path)
