"""Draw the README figures. Run:  python -m scripts.figures   (after scripts.evaluate)"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mofgap.paths import ROOT
from scripts.train import RUNS

OUT = ROOT / "reports" / "figures"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 11,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False,
    "savefig.dpi": 180, "savefig.bbox": "tight",
})


def learning_curve(runs):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhline(runs["constant"], color=MUTED, lw=1.5, ls=(0, (4, 2.7)))
    ax.text(180, runs["constant"] - 0.02, "always guessing the median", color=MUTED,
            fontsize=8.5, va="top")
    for key, name, color, dy in (("rf", "Random forest (composition + density)", ORANGE, 10),
                                 ("gnn", "Graph neural network", BLUE, -17)):
        sizes = sorted(map(int, runs[key]))
        values = [runs[key][str(n)] for n in sizes]
        mean = [np.mean(v) for v in values]
        ax.plot(sizes, mean, color=color, lw=2, label=name, zorder=3)
        for n, v, m in zip(sizes, values, mean):
            ax.scatter([n] * len(v), v, s=46, color=color, edgecolor="white", lw=1, zorder=4)
            ax.annotate(f"{m:.2f}", (n, m), (0, dy), textcoords="offset points", ha="center")
    ax.set(xscale="log", ylim=(0, 1), xlim=(160, 21000), xlabel="MOFs used for training",
           ylabel="Mean error on unseen MOFs (eV)",
           title="The lead of deep learning grows with the amount of data")
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.legend(loc="lower left")
    return fig


def parity(metrics):
    d = np.load(RUNS / "ensemble_test.npz")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7), sharey=True, gridspec_kw={"wspace": 0.08})
    lim = (-0.2, 6.6)
    for ax, key, name, color, s in (
            (axes[0], "rf", "Random forest", ORANGE, metrics["random_forest"]),
            (axes[1], "gnn", "Graph neural network (3 models averaged)", BLUE,
             metrics["ensemble"])):
        ax.scatter(d["true"], d[key], s=9, color=color, alpha=0.35, lw=0, zorder=2)
        ax.plot(lim, lim, color=INK, lw=1.2, ls=(0, (4, 2.7)), zorder=3)
        ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="DFT band gap (eV)",
               title=f"{name}\nerror {s['mae']:.2f} eV, R² = {s['r2']:.2f}")
    axes[0].set_ylabel("Predicted band gap (eV)")
    return fig


if __name__ == "__main__":
    m = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    learning_curve(m["mae_by_run"]["random"]).savefig(OUT / "learning_curve.png")
    parity(m).savefig(OUT / "parity.png")
