"""Typography, reference palette and PDF export for manuscript result figures."""
import matplotlib as mpl
from matplotlib import font_manager

NAVY = "#17365D"
BLUE_EDGE = "#44739E"
BLUE_FILL = "#BCD6E8"
BRICK = "#A72B26"
ORANGE_EDGE = "#CB611D"
ORANGE_FILL = "#F6CAA5"
INK = "#101820"
GRID = "#A7B6C3"
RULE = "#566D80"


def set_style():
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        fonts = ["Arial"]
    except ValueError:
        fonts = ["Helvetica", "Liberation Sans", "DejaVu Sans"]
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.85,
        "axes.labelcolor": INK,
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": "black",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "font.family": "sans-serif",
        "font.sans-serif": fonts,
        "font.size": 10,
        "text.color": INK,
        "xtick.color": INK,
        "xtick.labelsize": 9.5,
        "ytick.color": INK,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "hatch.linewidth": 0.7,
        "pdf.fonttype": 42,
        "savefig.dpi": 500,
    })


def panel_title(axis, index, title):
    axis.set_title(f"{chr(ord('a') + index)}) {title}", loc="left", pad=5)


def save_pdf(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.045, metadata={"CreationDate": None})
