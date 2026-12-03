"""One plotting style for every notebook: default matplotlib fonts, bold titles, minimal formatting."""

import matplotlib.pyplot as plt
import numpy as np

from src.params import FIG_DIR, ASSETS_DIR

COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def style():
    plt.rcParams.update({
        "axes.titleweight": "bold",
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.figsize": (7, 4),
    })


def save(fig, name, readme=False):
    """Write results/figures/<name>.png, and assets/<name>.png if the README shows it."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    if readme:
        fig.savefig(ASSETS_DIR / f"{name}.png")


def hist(ax, x, bins=100, title=None, xlabel=None, log=False):
    ax.hist(np.asarray(x), bins=bins, color=COLORS[0], alpha=0.8)
    if log:
        ax.set_yscale("log")
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)


def heatmap(ax, mat, labels, title=None, vmin=-1, vmax=1, cmap="RdBu_r"):
    """Square matrix with tick labels and a colorbar."""
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.spines[:].set_visible(False)
    if title:
        ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def bars(ax, labels, values, title=None, xlabel=None, highlight=None, color=None):
    """Horizontal bars; labels in `highlight` are drawn in the second color."""
    c = [COLORS[1] if highlight and lab in highlight else (color or COLORS[0]) for lab in labels]
    ax.barh(range(len(labels)), values, color=c)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
