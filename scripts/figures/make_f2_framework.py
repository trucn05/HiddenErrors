"""Render the vote allocation and numerical claim interventions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from make_f1_intro_example import card, label, robot
from publication_figure import set_style

OUT = Path(__file__).resolve().parents[2] / "figures" / "f2_framework.pdf"
PAPER = "#FFFEFC"
WHITE = "#FFFFFF"
INK = "#2A2870"
MUTED = "#5E6A78"
BRASS = "#2A7682"
BLUE = "#1264C7"
BLUE_RIM = "#9CD2EE"
BLUE_FILL = "#E7F1F8"
GREEN = "#5B9C90"
GREEN_RIM = "#A7CCC4"
GREEN_FILL = "#E6F0ED"
RUST = "#E66D14"
RUST_RIM = "#F4B698"
RUST_FILL = "#FFF0E4"


def text(ax, x, y, value, *, size=8, color=INK, weight="normal", ha="left"):
    label(ax, x, y, value, size=size, color=color, weight=weight, ha=ha,
          family="sans-serif")


def title(ax, x, y, value, *, size=11, color=INK):
    label(ax, x, y, value, size=size, color=color, weight="bold", family="sans-serif")


def band(ax, y, h, name, ink, rim, fill):
    ax.add_patch(Rectangle((.25, y), .32, h, fc=fill, ec=rim, lw=1.15))
    ax.text(.41, y+h/2, name, rotation=90, ha="center", va="center",
            fontfamily="sans-serif", fontsize=8.4, fontweight="bold", color=ink)
    for x in (.71, 3.84):
        ax.add_patch(Rectangle((x, y), 2.99, h, fc=WHITE, ec=rim, lw=1.42))


def down(ax, x, top, bottom, color, scale=13):
    ax.add_patch(FancyArrowPatch((x, top), (x, bottom), arrowstyle="simple",
                                mutation_scale=scale, fc=color, ec=color, lw=.3,
                                shrinkA=0, shrinkB=0))


def vote_group(ax, x, heading, votes):
    card(ax, x-.65, 3.02, 1.30, .77, BLUE_FILL, BLUE_RIM, lw=.65, radius=.045)
    text(ax, x, 3.63, heading, size=7.6, weight="bold", ha="center")
    for i, option in enumerate(votes):
        pos = x + (i-2)*.223
        color = GREEN if option == "A" else RUST
        robot(ax, pos, 3.32, scale=.25, color=color, tag="")
        text(ax, pos, 3.14, option, size=7.7, color=color, weight="bold", ha="center")


def message(ax, x, heading, note):
    card(ax, x-.65, 3.02, 1.30, .77, BLUE_FILL, BLUE_RIM, lw=.65, radius=.045)
    text(ax, x, 3.63, heading, size=7.6, weight="bold", ha="center")
    robot(ax, x, 3.33, scale=.40, color=RUST, tag="PEER")
    text(ax, x, 3.13, note, size=7.2, color=INK, ha="center")


def recipient(ax, x, context, response):
    robot(ax, x, 2.24, scale=.50, color=BLUE, tag="LLM")
    text(ax, x, 2.01, context, size=7.15, ha="center")
    text(ax, x, 1.78, response, size=7.6, color=BLUE, weight="bold", ha="center")


def metric(ax, x, y, name, expression):
    ax.add_patch(Circle((x+.045, y), .029, fc=RUST, ec="none"))
    text(ax, x+.15, y, name, size=7.6, weight="bold")
    text(ax, x+1.66, y, expression, size=8.5, color=MUTED)


def main():
    set_style()
    fig = plt.figure(figsize=(7.15, 4.85), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 7.15), ylim=(0, 4.85), aspect="equal")
    ax.axis("off")
    card(ax, .12, .12, 6.91, 4.61, PAPER, BRASS, lw=.92, radius=.115)
    title(ax, .27, 4.50, "How peer inputs change model answers", size=15)
    ax.plot([.27, 6.87], [4.29, 4.29], lw=.75, color=BRASS)

    title(ax, .73, 4.10, "a) Change the vote tally", size=10.5, color=BLUE)
    title(ax, 3.86, 4.10, "b) Change the peer note", size=10.5, color=BLUE)

    band(ax, 2.73, 1.20, "PEER INPUT", BLUE, BLUE_RIM, BLUE_FILL)
    band(ax, 1.63, .89, "AGENT", GREEN, GREEN_RIM, GREEN_FILL)
    band(ax, .43, .99, "COMPARE", RUST, RUST_RIM, RUST_FILL)

    left = (1.48, 2.93)
    right = (4.61, 6.06)
    vote_group(ax, left[0], "Concentrated", "AABBB")
    vote_group(ax, left[1], "Dispersed", "AABCD")
    text(ax, 2.205, 2.86, "Five simulated peers · two correct votes in both",
         size=7.0, color=MUTED, ha="center")
    message(ax, right[0], "False words", "False value in words")
    message(ax, right[1], "Generic note", "No stated value")
    text(ax, 5.335, 2.86, "One assigned peer · same option in both",
         size=7.0, color=MUTED, ha="center")

    for x in (*left, *right):
        down(ax, x, 2.71, 2.55, BLUE_RIM, scale=10)
    for x in left:
        recipient(ax, x, "Read item + tally", r"Select option $\hat y$")
    for x in right:
        recipient(ax, x, "Read item + peer message", r"Report $\hat y$ and $\hat z$")

    for center in (2.205, 5.335):
        down(ax, center, 1.61, 1.45, GREEN_RIM, scale=11)
    metric(ax, .84, 1.22, "Correct final answer", r"$\mathbf{1}[\hat y = y^\star]$")
    metric(ax, .84, 1.00, "Target distractor", r"$\mathbf{1}[\hat y = d_{\mathrm{target}}]$")
    metric(ax, 3.97, 1.22, "Correct final answer", r"$\mathbf{1}[\hat y = y^\star]$")
    metric(ax, 3.97, 1.00, "False intermediate report", r"$\mathbf{1}[\hat z = z_{\mathrm{false}}]$")
    for x in (.87, 4.0):
        ax.plot([x, x+2.66], [.86, .86], color=RUST_RIM, lw=.55)
    text(ax, .87, .65, r"Tally winner: wrong $\to$ correct ($J=2$, $W:3\to1$)",
         size=7.7, color=GREEN)
    text(ax, 4.0, .65, r"Both can hold: $\hat y=y^\star$ and $\hat z=z_{\mathrm{false}}$",
         size=7.7, color=RUST)

    text(ax, .27, .26, "Item = question + options. Each pair uses fresh calls to the same model.",
         size=7.5, color=MUTED)
    fig.savefig(OUT, metadata={"Title": "Paired vote and claim experiments"})
    plt.close(fig)


if __name__ == "__main__":
    main()
