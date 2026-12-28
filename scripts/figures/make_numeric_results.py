"""Render paired arithmetic response distributions and original-assay profiles."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import gaussian_filter

from publication_figure import (
    BLUE_EDGE, BLUE_FILL, BRICK, GRID, INK, NAVY, ORANGE_EDGE, ORANGE_FILL,
    RULE, panel_title, save_pdf, set_style,
)

from experiments.collective_reliability import v5_followups as vote
from experiments.collective_reliability.claim_transfer import read_collection

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/reliability"
MODELS = (("qwen", "Qwen"), ("llama32", "Llama-3.2"), ("phi4", "Phi-4-mini"))
PEERS = ("correct", "wrong")


def bootstrap(model, plan, indices):
    directory = DATA / "v5/balanced-claims"
    outputs = {}
    for mode in ("mc", "open"):
        replies, _ = read_collection(plan, directory / f"{model}-{mode}.db")
        saved = vote.read_json(directory / f"{model}-{mode}-results.json")["results"]
        for peer in PEERS:
            rows = []
            for item in plan["items"]:
                condition = []
                for note in ("false_words", "generic"):
                    reply = replies[f"{item['key']}/{peer}/{note}"]
                    if mode == "mc":
                        selected = reply["vote"]
                        final = None if selected is None else item["options"][selected]
                    else:
                        final = reply["final"]
                    condition.append(np.array([
                        reply["intermediate"] == item["false_intermediate"],
                        final == item["correct_total"],
                    ], dtype=int))
                rows.append(condition[0] - condition[1])
            values = np.array(rows)
            mean = 100 * values.mean(axis=0)
            declared = saved[peer]["contrasts"]["false_words_minus_generic"]
            np.testing.assert_allclose(mean, [100 * declared[x]["mean"] for x in
                                              ("false_intermediate", "final_correct")])
            outputs[mode, peer] = (mean, 100 * values[indices].mean(axis=1))
    return outputs


def contours(ax, draws, color, fill):
    gx = np.linspace(-4, 80, 103)
    gy = np.linspace(-49, 25, 103)
    hist = np.histogram2d(draws[:, 0], draws[:, 1], bins=(gx, gy))[0]
    density = gaussian_filter(hist, sigma=1.8)
    mass = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(mass) / mass.sum()
    outer = mass[np.searchsorted(cumulative, 0.90)]
    inner = mass[np.searchsorted(cumulative, 0.50)]
    x, y = (gx[:-1] + gx[1:]) / 2, (gy[:-1] + gy[1:]) / 2
    ax.contourf(x, y, density.T, levels=[outer, inner, density.max() * 1.01],
                colors=[fill, fill], alpha=0.43, antialiased=True)
    ax.contour(x, y, density.T, levels=[outer, inner], colors=[color], alpha=0.86,
               linewidths=[0.85, 1.12])
    ax.scatter(*draws[::123].T, color=color, s=4, alpha=0.14, linewidths=0, zorder=2)


def render_numeric():
    plan = vote.read_json(DATA / "v5/balanced-claims/manifest.json")
    rng = np.random.default_rng(vote.SEED)
    size = len(plan["items"])
    indices = rng.integers(size, size=(20_000, size))
    results = {model: bootstrap(model, plan, indices) for model, _ in MODELS}
    fig, axes = plt.subplots(2, 3, figsize=(7.45, 4.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.135, right=0.984, bottom=0.19, top=0.935, wspace=0.12, hspace=0.33)
    for row, peer in enumerate(PEERS):
        for col, (model, label) in enumerate(MODELS):
            ax = axes[row, col]
            ax.axhline(0, color=RULE, lw=0.8)
            ax.grid(color=GRID, linewidth=0.55)
            ax.set_axisbelow(True)
            for mode, color, fill, marker in (("mc", NAVY, BLUE_FILL, "o"), ("open", BRICK, ORANGE_FILL, "s")):
                center, cloud = results[model][mode, peer]
                contours(ax, cloud, color, fill)
                ax.plot(*center, marker=marker, ms=5.3, color=color,
                        markeredgewidth=0.75, markeredgecolor="white", zorder=5)
            start, end = [results[model][mode, peer][0] for mode in ("mc", "open")]
            ax.annotate("", xy=end, xytext=start,
                        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 0.9,
                                    "shrinkA": 5, "shrinkB": 5, "alpha": 0.75})
            ax.set(xlim=(0, 76), ylim=(-45, 20), xticks=[10, 30, 50, 70],
                   yticks=[-40, -20, 0, 20])
            panel_title(ax, row * 3 + col, label)
            ax.tick_params(length=2.5)
    for y, label in ((0.765, "Correct peer"), (0.355, "Wrong peer")):
        fig.text(0.032, y, label, rotation=90, weight="bold", ha="center", va="center")
    fig.supylabel("Change in final accuracy (pp)", x=0.075, y=0.55, weight="bold")
    fig.supxlabel("Change in false-intermediate reports (pp)", x=0.55, y=0.095, weight="bold")
    fig.legend([Line2D([], [], color=NAVY, marker="o"), Line2D([], [], color=BRICK, marker="s")],
               ["Multiple choice", "Free response"], ncol=2, frameon=False,
               loc="lower center", bbox_to_anchor=(0.54, 0.014))
    save_pdf(fig, ROOT / "figures/numeric_response_effects.pdf")
    plt.close(fig)


def render_assay():
    audit = vote.read_json(DATA / "v4/claims-structured-confirm/full-arm-audit.json")["models"]
    metrics = ("false_uptake", "false_intermediate_correct_final", "accuracy", "true_uptake")
    labels = ("False intermediate", "False + correct final", "Correct final", "True intermediate")
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.235, right=0.988, bottom=0.20, top=0.925, hspace=0.39, wspace=0.15)
    for row, peer in enumerate(PEERS):
        for col, (model, label) in enumerate(MODELS):
            ax = axes[row, col]
            levels = np.arange(4)[::-1]
            ax.grid(axis="x", color=GRID, linewidth=0.55)
            ax.set_axisbelow(True)
            arms = audit[model]["arms"]
            for note, fill, edge, hatch, offset in (
                ("generic", NAVY, NAVY, None, 0.17),
                ("false_words", ORANGE_FILL, ORANGE_EDGE, "///", -0.17),
            ):
                rates = [100 * arms[f"{peer}/{note}"][metric]["hits"] / 144 for metric in metrics]
                ax.barh(levels + offset, rates, height=0.29, color=fill, edgecolor=edge,
                        linewidth=0.75, hatch=hatch)
            ax.set(yticks=levels, yticklabels=labels, xlim=(-1, 102), xticks=[0, 25, 50, 75, 100])
            panel_title(ax, row * 3 + col, label)
            ax.tick_params(axis="y", length=0, labelsize=9.5)
            ax.tick_params(axis="x", length=2.5, labelsize=9.5)
    for y, name in ((0.76, "Correct peer"), (0.36, "Wrong peer")):
        fig.text(0.026, y, name, rotation=90, weight="bold", ha="center", va="center")
    fig.supxlabel("Rate (% of planned replies)", x=0.59, y=0.097, weight="bold")
    fig.legend([Patch(facecolor=NAVY), Patch(facecolor=ORANGE_FILL, edgecolor=ORANGE_EDGE, hatch="///")], ["Generic note", "False words"],
               ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.59, 0.015))
    save_pdf(fig, ROOT / "figures/rationale_uptake.pdf")
    plt.close(fig)


if __name__ == "__main__":
    set_style()
    render_numeric()
    render_assay()
