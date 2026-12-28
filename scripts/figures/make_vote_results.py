"""Plot bootstrap ridges and the original-transcript vote grid."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import gaussian_filter1d

from publication_figure import (
    BLUE_EDGE, BLUE_FILL, BRICK, GRID, INK, NAVY, ORANGE_EDGE, ORANGE_FILL,
    RULE, panel_title, save_pdf, set_style,
)

from experiments.collective_reliability import v5_followups as vote
from experiments.collective_reliability.claim_transfer import read_collection
from experiments.collective_reliability.vote_grid_answer_audit import extract_label, run as audit_grid

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/reliability"
RIDGES = (
    ("Qwen", NAVY, BLUE_FILL, "-"),
    ("Llama-3.2 (strict parsing)", BRICK, ORANGE_FILL, "-"),
    ("Llama-3.2 (transcript extraction)", ORANGE_EDGE, ORANGE_FILL, "--"),
)
GROUPS = ("pooled", "arc", "commonsenseqa")


def collect_differences():
    samples = {}
    first = vote.read_json(DATA / "concentration-replication-design.json")
    root19 = DATA / "v5/vote19"
    second = vote.read_json(root19 / "manifest.json")
    modes = ("Qwen", "Llama-3.2 (strict parsing)", "Llama-3.2 (transcript extraction)")
    for model, mode in zip(("qwen", "llama32"), modes[:2], strict=True):
        first_rows, _ = read_collection(first, DATA / f"concentration-replication-{model}.db")
        second_rows, _ = read_collection(second, root19 / f"{model}-vote.db")
        direct = {}
        for i in first["items"]:
            key = i["key"].split("/generation-")[0]
            pair = [first_rows[f"{i['key']}/{a}"]["vote"] == i["truth"]
                    for a in ("dispersed", "concentrated")]
            if key not in direct:
                direct[key] = (i["benchmark"], [])
            direct[key][1].append(int(pair[0]) - int(pair[1]))
        samples[5, mode] = [(benchmark, 100 * np.mean(values)) for benchmark, values in direct.values()]

        for audit in ((False, True) if model == "llama32" else (False,)):
            rows = []
            for item in second["items"]:
                hits = []
                for profile in vote.PROFILES:
                    count = 0
                    for label in range(3):
                        reply = second_rows[f"{item['key']}/{profile}/{label}"]
                        chosen = reply["vote"]
                        if audit and chosen < 0:
                            chosen, _ = extract_label(reply["raw"], item["options"])
                        count += chosen == item["truth"]
                    hits.append(count)
                rows.append((item["benchmark"], (hits[0] - hits[1]) * 100 / 3))
            samples[19, modes[-1] if audit else mode] = rows
    return samples


def bootstrap(rows, group):
    rng = np.random.default_rng(vote.SEED)
    selected = sorted({b for b, _ in rows}) if group == "pooled" else (group,)
    parts = [np.array([x for b, x in rows if b == g]) for g in selected]
    n = sum(map(len, parts))
    draws = sum(part[rng.integers(len(part), size=(20000, len(part)))].sum(axis=1) for part in parts) / n
    return sum(part.sum() for part in parts) / n, draws


def render_main():
    samples = collect_differences()
    fig, axes = plt.subplots(2, 3, figsize=(7.3, 3.95), sharex=True)
    fig.subplots_adjust(left=0.083, bottom=0.20, right=0.988, top=0.925, hspace=0.43, wspace=0.16)
    edges = np.linspace(-12, 24, 161)
    x = (edges[1:] + edges[:-1]) / 2
    for number, ax in enumerate(axes.flat):
        electorate = (5, 19)[number // 3]
        group = GROUPS[number % 3]
        bench = ("Pooled", "ARC-Challenge", "CommonsenseQA")[number % 3]
        panel_title(ax, number, bench)
        ax.axvline(0, color=RULE, lw=0.85, zorder=1)
        for row, (mode, color, fill, style) in enumerate(RIDGES):
            if (electorate, mode) not in samples:
                continue
            mean, draws = bootstrap(samples[electorate, mode], group)
            freq = gaussian_filter1d(np.histogram(draws, bins=edges)[0].astype(float), 1.8)
            h = 0.66 * freq / freq.max()
            y = 2 - row
            lo, hi = np.quantile(draws, (0.025, 0.975))
            ax.hlines(y, edges[0], edges[-1], color=GRID, linewidth=0.65)
            ax.fill_between(x, y, y + h, color=fill, alpha=0.69 if style == "--" else 0.88)
            ax.plot(x, y + h, color=color, lw=1.1, ls=style)
            ax.hlines(y, lo, hi, color=color, linewidth=2.3)
            ax.plot(mean, y, "o", color=color, markeredgecolor="white", markeredgewidth=0.65, ms=5)
        ax.set(xlim=(-5, 19), ylim=(-0.13 if electorate == 19 else 0.80, 2.80), yticks=[],
               xticks=[-5, 0, 5, 10, 15])
        ax.tick_params(length=2.5)
    for y, label in [(0.735, "5 votes"), (0.365, "19 votes")]:
        fig.text(0.037, y, label, va="center", ha="center", rotation=90, weight="bold", color=INK)
    fig.supxlabel("Change in recipient accuracy (pp)", x=0.55, y=0.094, weight="bold")
    fig.legend(handles=[Line2D([], [], color=edge, lw=2.4, ls=style, label=name)
                        for name, edge, _, style in RIDGES],
               loc="lower center", bbox_to_anchor=(0.55, 0.015), ncol=3, frameon=False)
    save_pdf(fig, ROOT / "figures/vote_results.pdf")
    plt.close(fig)


def grid_data():
    keys = ["qwen2.5:7b", "llama3.1:8b", "gemma2:9b", "mistral:7b",
            "phi4-mini:latest", "deepseek-r1:7b"]
    benchmarks = ["arc", "commonsenseqa", "aqua", "mmlu", "truthfulqa", "strategyqa"]
    matrices = np.full((4, 6, 6), np.nan)
    with TemporaryDirectory(prefix="mas-original-vote-audit-") as temporary:
        out = Path(temporary)
        audit_grid(DATA / "v4/vote-grid", DATA / "v4/votes", out)
        with (out / "cell_comparison.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                i, j = keys.index(row["model"]), benchmarks.index(row["benchmark"])
                matrices[:, i, j] = (
                    float(row["strict_disp_minus_conc_pp"]), float(row["audited_disp_minus_conc_pp"]),
                    100 * int(row["strict_valid_total"]) / int(row["replies"]),
                    100 * int(row["audited_valid_total"]) / int(row["replies"]),
                )
    assert np.isfinite(matrices).sum(axis=(1, 2)).tolist() == [30] * 4
    return matrices


def render_breadth():
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.55), subplot_kw={"projection": "3d"})
    fig.subplots_adjust(left=0.025, right=0.975, top=0.93, bottom=0.32, wspace=0.20)
    titles = ("Strict effect (pp)", "Transcript effect (pp)",
              "Strict labels (%)", "Extracted labels (%)")
    effects = LinearSegmentedColormap.from_list(
        "vote_accuracy", [BRICK, ORANGE_FILL, "#F4F7FA", BLUE_FILL, NAVY]
    )
    coverage = LinearSegmentedColormap.from_list(
        "label_coverage", [ORANGE_FILL, "#EEF3F7", BLUE_FILL, BLUE_EDGE, NAVY]
    )
    for k, (ax, values, title) in enumerate(zip(axes.flat, grid_data(), titles, strict=True)):
        is_acc = k < 2
        norm = TwoSlopeNorm(vcenter=0, vmin=-24, vmax=32) if is_acc else Normalize(0, 100)
        cmap = effects if is_acc else coverage
        y, x = np.nonzero(np.isfinite(values))
        v = values[y, x]
        ax.bar3d(x + 0.14, y + 0.14, np.minimum(v, 0), 0.68, 0.68, abs(v),
                 color=cmap(norm(v)), alpha=0.93, shade=True, linewidth=0.16,
                 edgecolor="#FFFFFF", zsort="average")
        ax.scatter(np.full(6, 5.46), np.arange(6) + 0.48, np.zeros(6), marker="x",
                   color=RULE, s=12, depthshade=False)
        panel_title(ax, k, title)
        ax.set(xlim=(0, 6), ylim=(0, 6), zlim=(-16, 33) if is_acc else (0, 100))
        ax.set_xticks(np.arange(6) + 0.48, list("123456"))
        ax.set_yticks(np.arange(6) + 0.48, list("abcdef"))
        ax.set_zticks((-10, 0, 10, 20, 30) if is_acc else (0, 25, 50, 75, 100))
        ax.view_init(elev=29, azim=-63)
        ax.set_box_aspect((1.42, 1.20, 0.74), zoom=1.0)
        ax.tick_params(labelsize=9.5, pad=-2)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.97, 0.98, 0.99, 1))
            axis.line.set_color(RULE)
    for pos, norm, cmap in (
        ([0.10, 0.235, 0.30, 0.028], TwoSlopeNorm(vcenter=0, vmin=-24, vmax=32), effects),
        ([0.60, 0.235, 0.30, 0.028], Normalize(0, 100), coverage),
    ):
        ticks = [-20, 0, 20, 30] if cmap is effects else [0, 25, 50, 75, 100]
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes(pos),
                           orientation="horizontal", ticks=ticks)
        bar.ax.tick_params(labelsize=9.5, length=2, pad=2)
        bar.outline.set_visible(False)
    fig.text(0.5, 0.080, "Benchmark:  1 ARC  ·  2 CSQA  ·  3 AQuA  ·  4 MMLU  ·  5 TQA  ·  6 StrategyQA",
             ha="center", fontsize=9.5)
    fig.text(0.5, 0.013, "Model:  a Qwen  ·  b Llama-3.1  ·  c Gemma-2  ·  d Mistral  ·  e Phi-4-mini  ·  f DeepSeek",
             ha="center", fontsize=9.5)
    save_pdf(fig, ROOT / "figures/vote_breadth.pdf")
    plt.close(fig)


if __name__ == "__main__":
    set_style()
    render_main()
    render_breadth()
