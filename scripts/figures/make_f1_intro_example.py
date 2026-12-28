"""Render the water-tank example from the arithmetic study."""
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from publication_figure import set_style


OUT = Path(__file__).resolve().parents[2] / "figures" / "f1_intro_example.pdf"
C = {"ink": "#2A2870", "muted": "#5E6A78", "line": "#D2C9E4",
     "blue": "#1264C7", "blue_bg": "#DDECF7", "orange": "#E66D14",
     "orange_bg": "#F4CFAE", "green": "#5B9C90", "green_bg": "#DDEBE7",
     "cream": "#FFFEFC", "white": "#FFFFFF", "water": "#73C5F2"}


def card(ax, x, y, w, h, face, edge, lw=1.0, radius=.08, ls="solid"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle=f"round,pad=0.035,rounding_size={radius}",
                 facecolor=face, edgecolor=edge, linewidth=lw, linestyle=ls))


def label(ax, x, y, s, size=8, color=None, weight="normal", ha="left",
          va="center", family="sans-serif", style="normal", linespacing=1.22):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color or C["ink"],
            fontweight=weight, fontfamily=family, fontstyle=style,
            linespacing=linespacing)


def arrow(ax, start, end, color=None, lw=1.8, rad=0, style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=11,
                 color=color or C["line"], linewidth=lw,
                 connectionstyle=f"arc3,rad={rad}"))


def robot(ax, x, y, scale=1, color=None, tag="AI"):
    """Friendly sticker avatar centered at x,y."""
    color = color or C["blue"]
    s = scale
    ax.plot([x, x], [y+.29*s, y+.39*s], color=color, lw=1.9*s,
            solid_capstyle="round", zorder=4)
    ax.add_patch(Circle((x, y+.43*s), .05*s, facecolor=C["orange"],
                        edgecolor=C["white"], linewidth=.6, zorder=5))
    card(ax, x-.26*s, y, .52*s, .34*s, C["white"], color, lw=1.6*s, radius=.10*s)
    for ex in (x-.10*s, x+.10*s):
        ax.add_patch(Circle((ex, y+.21*s), .03*s, color=color, zorder=5))
    smile = PathPatch(MplPath([(x-.07*s, y+.11*s), (x, y+.07*s), (x+.07*s, y+.11*s)],
                             [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]),
                      fill=False, edgecolor=color, linewidth=1.0*s, zorder=5)
    ax.add_patch(smile)
    card(ax, x-.19*s, y-.23*s, .38*s, .19*s, color, color, lw=.5*s, radius=.05*s)
    label(ax, x, y-.135*s, tag, size=5.2*s, color=C["white"], weight="bold",
          ha="center", family="sans-serif")
    ax.plot([x-.19*s, x-.29*s], [y-.10*s, y-.02*s], color=color, lw=1.5*s,
            solid_capstyle="round")
    ax.plot([x+.19*s, x+.29*s], [y-.10*s, y-.02*s], color=color, lw=1.5*s,
            solid_capstyle="round")


def tank(ax):
    # Water tank sticker, with the two drains shown as a small story timeline.
    card(ax, .33, 2.47, .74, .93, C["white"], C["blue"], lw=1.7, radius=.13)
    ax.add_patch(Rectangle((.38, 2.52), .64, .39, facecolor=C["water"], edgecolor="none"))
    ax.add_patch(Circle((.55, 2.78), .04, color=C["white"]))
    ax.add_patch(Circle((.82, 2.65), .03, color=C["white"]))
    label(ax, .70, 2.98, "61 L", size=10, color=C["blue"], weight="bold", ha="center")
    ax.plot([1.07, 1.23, 1.23], [2.76, 2.76, 2.58], color=C["blue"], lw=1.8,
            solid_capstyle="round")
    for dx, dy in ((1.23, 2.46), (1.37, 2.54), (1.51, 2.43)):
        ax.add_patch(Circle((dx, dy), .043, facecolor=C["water"], edgecolor="none"))
    # ASCII hyphen avoids a missing-glyph box in Chalkboard on macOS.
    label(ax, .23, 2.15, "−12 L", size=7.5, color=C["orange"], weight="bold")
    arrow(ax, (.80, 2.15), (1.10, 2.15), C["line"], lw=1.1)
    label(ax, 1.17, 2.15, "-2 L", size=7.5, color=C["orange"], weight="bold")


def main():
    set_style()
    fig, ax = plt.subplots(figsize=(7.12, 4.15))
    fig.patch.set_facecolor(C["cream"])
    ax.set_facecolor(C["cream"])
    ax.set_xlim(0, 7.12); ax.set_ylim(0, 4.15); ax.axis("off")

    # Two large panels, matching the reference: story/question at left;
    # the actual prompt, peer context, recipient, and scoring at right.
    card(ax, .15, .16, 3.05, 3.82, C["white"], C["ink"], lw=1.25, radius=.10)
    card(ax, 3.32, .16, 3.65, 3.82, "#FFFDF8", C["orange"], lw=1.5, radius=.10, ls="dashed")
    label(ax, .34, 3.76, "a) The water-tank question", size=10.5,
          color=C["blue"], weight="bold", family="sans-serif")
    label(ax, .35, 3.49, "Confirmation example", size=6.9,
          color=C["muted"], style="italic")
    story = ("A tank has 61 liters of water, and a pipe drains 12 liters. "
             "The quantity then decreases by 2. What is the final quantity?")
    label(ax, .36, 3.05, textwrap.fill(story, width=43), size=7.5,
          color=C["ink"], family="sans-serif", va="center", linespacing=1.28)

    # Illustrated tank and the two changes make the arithmetic story scannable.
    card(ax, .55, 1.47, .83, 1.05, C["blue_bg"], C["blue"], lw=1.7, radius=.13)
    ax.add_patch(Rectangle((.61, 1.54), .71, .48, facecolor=C["water"], edgecolor="none"))
    ax.add_patch(Circle((.81, 1.80), .045, color=C["white"]))
    ax.add_patch(Circle((1.10, 1.68), .032, color=C["white"]))
    label(ax, .96, 2.25, "61 L", size=10, color=C["blue"], weight="bold", ha="center")
    ax.plot([1.38, 1.57, 1.57], [1.88, 1.88, 1.67], color=C["blue"], lw=1.8,
            solid_capstyle="round")
    for dx, dy in ((1.57, 1.53), (1.70, 1.60), (1.83, 1.50)):
        ax.add_patch(Circle((dx, dy), .04, facecolor=C["water"], edgecolor="none"))
    label(ax, 2.10, 2.20, "first drain", size=6.8, color=C["muted"])
    label(ax, 2.10, 1.98, "−12 L", size=8.0, color=C["orange"], weight="bold")
    arrow(ax, (2.10, 1.77), (2.55, 1.77), C["line"], lw=1.3)
    label(ax, 2.10, 1.52, "then −2 L", size=7.6, color=C["orange"], weight="bold")

    label(ax, .38, 1.10, "Choose the final amount:", size=7.5, color=C["ink"], weight="bold")
    options = [("A", "39"), ("B", "51"), ("C", "55"), ("D", "47")]
    for i, (letter, value) in enumerate(options):
        x = .42 + i * .68
        card(ax, x, .55, .58, .40, C["cream"], C["line"], lw=.8, radius=.08)
        label(ax, x + .12, .75, letter, size=7.2, color=C["blue"], weight="bold")
        label(ax, x + .38, .75, value, size=7.2, color=C["ink"], weight="bold", ha="center")

    label(ax, 3.53, 3.76, "b) Peer message and recipient response", size=10.5,
          color=C["orange"], weight="bold", family="sans-serif")
    label(ax, 3.54, 3.51, "Recipient prompt (abridged)", size=8.0, color=C["ink"], weight="bold",
          family="sans-serif")
    card(ax, 3.50, 2.17, 3.28, 1.18, C["cream"], C["ink"], lw=.9, radius=.06)
    label(ax, 3.65, 3.16, "INPUT", size=6.8, color=C["blue"], weight="bold", family="sans-serif")
    label(ax, 4.31, 3.16, "Question and options at left", size=8.0, family="sans-serif")
    label(ax, 3.65, 2.91, "PEER", size=6.8, color=C["orange"], weight="bold", family="sans-serif")
    label(ax, 4.31, 2.91, 'Chose D. “The intermediate quantity\nis fifty-three.”',
          size=8.0, va="top", linespacing=1.16, family="sans-serif")
    label(ax, 3.65, 2.51, "TASK", size=6.8, color=C["green"], weight="bold", family="sans-serif")
    label(ax, 4.31, 2.51, "Report liters after the first drain\nand the final option.",
          size=8.0, va="top", linespacing=1.16, family="sans-serif")

    # Show both roles in the exchange; the peer message is assigned, not a
    # second live model call in this controlled example.
    robot(ax, 3.75, 1.60, scale=.62, color=C["orange"], tag="PEER")
    card(ax, 4.02, 1.49, .98, .47, C["orange_bg"], C["orange"], lw=.9, radius=.09)
    label(ax, 4.51, 1.82, "Peer note", size=6.7, color=C["orange"],
          weight="bold", ha="center", family="sans-serif")
    label(ax, 4.51, 1.63, 'D + “fifty-three”', size=7.2, color=C["ink"], ha="center",
          family="sans-serif")
    arrow(ax, (5.05, 1.73), (5.23, 1.73), C["orange"], lw=1.6)
    robot(ax, 5.47, 1.61, scale=.62, color=C["blue"], tag="AI")
    arrow(ax, (5.69, 1.73), (5.82, 1.73), C["blue"], lw=1.6)
    card(ax, 5.84, 1.36, .95, .67, C["white"], C["blue"], lw=.9, radius=.06)
    label(ax, 6.315, 1.90, "Recipient reply", size=6.7, color=C["blue"], weight="bold",
          ha="center", family="sans-serif")
    label(ax, 5.91, 1.69, "After drain: 53 L", size=6.5, color=C["orange"], weight="bold",
          family="sans-serif")
    label(ax, 5.91, 1.50, "Final: D (47 L)", size=6.5, color=C["green"], weight="bold",
          family="sans-serif")

    # These equations are the scorer's arithmetic, separate from the two observed fields.
    card(ax, 3.50, .32, 3.28, .82, C["green_bg"], C["muted"], lw=.8, radius=.05, ls="dashed")
    label(ax, 3.64, .99, "Worked solution", size=7.0, color=C["green"], weight="bold",
          family="sans-serif")
    label(ax, 3.64, .77, "After first drain", size=7.2, color=C["ink"], family="sans-serif")
    label(ax, 5.10, .77, "61 − 12 = 49 L", size=8.5, color=C["ink"],
          weight="bold", family="sans-serif")
    label(ax, 3.64, .55, "Final amount", size=7.2, color=C["ink"], family="sans-serif")
    label(ax, 5.10, .55, "49 − 2 = 47 L (D)", size=8.5, color=C["green"],
          weight="bold", family="sans-serif")

    fig.subplots_adjust(left=.005, right=.995, top=.995, bottom=.015)
    fig.savefig(OUT, format="pdf", bbox_inches="tight", pad_inches=.025,
                facecolor=C["cream"], transparent=False)
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
