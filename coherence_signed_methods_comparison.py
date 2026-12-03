"""
Compares the signed adjacency matrix, the influence matrix, signed communicability and the
coherence matrix on three circuits: the toggle switch, the toggle switch scaled 10x
(100% density, no self-activation) and one-way inhibition.

All walk-based measures use the same maximum walk length (WALK_LENGTH).
Circuit diagrams are read from AllUniqueNets (PNG if present, otherwise converted from the SVG
with ImageMagick into a temporary folder, so nothing is written into the data folders).
"""

import os
import subprocess
import tempfile
from math import factorial

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

from cohcalc import parse_topodf, calc_fast_coh_scan

# =====================================================================
# 1. PARAMETERS
# =====================================================================

WALK_LENGTH = 10  # same maximum walk length as the coherence matrix

TOPO_TS = "./AllUniqueNets/Topologies/100_NN_NS.topo"
TOPO_TS_10X = "./ScaledTopos/100_NN_NS_010N_100D_ER_001R.topo"
TOPO_ONE_WAY = "./AllUniqueNets/Topologies/010_N0_NS.topo"
CIRCUIT_PNG_DIR = "./AllUniqueNets/Plots_PNG"
CIRCUIT_SVG_DIR = "./AllUniqueNets/Plots_SVG"
OUTPUT_DIR = "./Coherence_Plots/Fig0"

NORD_COLORS = {
    "dark": "#2e3440",
    "gray": "#3b4252",
    "red": "#bf616a",
    "blue": "#5e81ac",
    "snow": "#eceff4",
}


def set_global_nord_style():
    """Configures Matplotlib global settings for the Nord aesthetic."""
    plt.style.use("default")
    sns.set_context("paper", font_scale=1.4)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Roboto", "Arial", "DejaVu Sans"],
            "text.color": NORD_COLORS["dark"],
            "axes.labelcolor": NORD_COLORS["dark"],
            "axes.titlecolor": NORD_COLORS["dark"],
            "axes.edgecolor": NORD_COLORS["gray"],
            "xtick.color": NORD_COLORS["dark"],
            "ytick.color": NORD_COLORS["dark"],
        }
    )


set_global_nord_style()

CMAP = LinearSegmentedColormap.from_list(
    "nord_div", [NORD_COLORS["red"], NORD_COLORS["snow"], NORD_COLORS["blue"]]
)
CMAP.set_bad(NORD_COLORS["gray"])  # absent edges / undefined coherence

# =====================================================================
# 2. MEASURES
# =====================================================================


def load_adjacency(topo_path):
    """Signed adjacency (rows = source, columns = target) and node names, via cohcalc.parse_topodf."""
    adj, nodes = parse_topodf(topo_path)
    adj = np.asarray(adj, dtype=float)
    order = np.argsort(nodes)  # groups T1_* then T2_* in scaled networks
    return adj[np.ix_(order, order)], [nodes[i] for i in order]


def influence_matrix(adj, max_len=WALK_LENGTH):
    """Influence matrix (Chauhan 2021; Hari 2022): (1/L) sum_l A^l / |A|^l element-wise, with 0/0 set to 0."""
    signed, unsigned = np.eye(len(adj)), np.eye(len(adj))
    total = np.zeros_like(adj)
    for _ in range(max_len):
        signed, unsigned = signed @ adj, unsigned @ np.abs(adj)
        total += np.divide(
            signed, unsigned, out=np.zeros_like(signed), where=unsigned != 0
        )
    return total / max_len


def signed_communicability(adj, max_len=WALK_LENGTH):
    """Signed communicability e^A (Estrada & Hatano 2008), including the zero-length term,
    truncated at the same maximum walk length: sum_{l=0}^{L} A^l / l!."""
    power = np.eye(len(adj))
    total = np.eye(len(adj))
    for length in range(1, max_len + 1):
        power = power @ adj
        total += power / factorial(length)
    return total


def coherence_matrix(adj, max_len=WALK_LENGTH):
    """Coherence matrix from cohcalc (undefined entries are NaN)."""
    return np.asarray(calc_fast_coh_scan(max_len, adj, np.abs(adj)), dtype=float)


def crop_to_drawing(img, pad=0.08):
    """Trims the empty (transparent) canvas around a circuit drawing, keeping a small margin."""
    if img.ndim < 3 or img.shape[2] < 4:
        return img
    rows = np.where(img[:, :, 3].max(axis=1) > 0)[0]
    cols = np.where(img[:, :, 3].max(axis=0) > 0)[0]
    if len(rows) == 0:
        return img
    dr, dc = int(pad * (rows[-1] - rows[0])), int(pad * (cols[-1] - cols[0]))
    return img[
        max(rows[0] - dr, 0) : rows[-1] + dr + 1,
        max(cols[0] - dc, 0) : cols[-1] + dc + 1,
    ]


def load_circuit_image(name):
    """Circuit diagram as an image array: PNG from AllUniqueNets if present, otherwise the SVG
    converted with ImageMagick (as in plot_circuits.py) inside a temporary folder."""
    png_path = os.path.join(CIRCUIT_PNG_DIR, f"{name}.png")
    if os.path.exists(png_path):
        return crop_to_drawing(plt.imread(png_path))
    svg_path = os.path.join(CIRCUIT_SVG_DIR, f"{name}.svg")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_png = os.path.join(tmp, f"{name}.png")
        subprocess.run(
            ["magick", "-density", "300", "-background", "none", svg_path, tmp_png],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return crop_to_drawing(plt.imread(tmp_png))


# =====================================================================
# 3. PLOTTING
# =====================================================================


def draw_matrix(ax, mat, title, labels, vmax):
    """One heatmap with white-boxed value labels (one label per block for scaled networks)."""
    n = len(mat)
    small = n == 2
    sns.heatmap(
        mat,
        ax=ax,
        cmap=CMAP,
        vmin=-vmax,
        vmax=vmax,
        center=0,
        square=True,
        linewidths=1.0 if small else 0.3,
        linecolor=NORD_COLORS["gray"],
        annot=small,
        fmt=".2f",
        cbar_kws={"shrink": 0.8},
        xticklabels=labels,
        yticklabels=labels,
    )
    box = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)
    for txt in ax.texts:
        txt.set_color(NORD_COLORS["dark"])
        txt.set_fontsize(13)
        txt.set_bbox(box)
    ax.tick_params(left=False, bottom=False, labelsize=12)
    if not small:
        half = n // 2
        ax.set_xticks([half / 2, 1.5 * half])
        ax.set_xticklabels([f"A ({half})", f"B ({half})"], rotation=0)
        ax.set_yticks([half / 2, 1.5 * half])
        ax.set_yticklabels([f"A ({half})", f"B ({half})"], rotation=90, va="center")
        for bi, bj in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            block = mat[bi * half : (bi + 1) * half, bj * half : (bj + 1) * half]
            values = block[~np.eye(half, dtype=bool)] if bi == bj else block.ravel()
            if np.isfinite(values).any():
                value = np.nanmean(values)
                text = f"{value:,.0f}" if abs(value) >= 10 else f"{value:.2f}"
                ax.text(
                    (bj + 0.5) * half,
                    (bi + 0.5) * half,
                    text,
                    ha="center",
                    va="center",
                    fontsize=13,
                    color=NORD_COLORS["dark"],
                    bbox=box,
                )
    if title:
        ax.set_title(title, fontsize=14)


def plot_method_comparison(save_dir=OUTPUT_DIR):
    rows = [
        ("1x", TOPO_TS),
        ("10x", TOPO_TS_10X),
        ("", TOPO_ONE_WAY),
    ]
    fig = plt.figure(figsize=(17.5, 10.5))
    gs = GridSpec(
        3, 5, figure=fig, width_ratios=[0.9, 1, 1, 1, 1], wspace=0.35, hspace=0.35
    )

    # circuit diagrams: one for both toggle-switch rows, one for one-way inhibition
    for rows_span, name, label in [
        (slice(0, 2), "100_NN_NS", "Toggle switch"),
        (slice(2, 3), "010_N0_NS", "One-way inhibition"),
    ]:
        ax = fig.add_subplot(gs[rows_span, 0])
        img = load_circuit_image(name)
        ax.imshow(img)
        ax.set_axis_off()
        # label just below the drawing (data coordinates, so it follows the image, not the axes box)
        ax.text(
            img.shape[1] / 2,
            img.shape[0] * 1.12,
            label,
            ha="center",
            va="top",
            fontsize=14,
            color=NORD_COLORS["dark"],
            clip_on=False,
        )

    titles = ["Adjacency", "Influence", "Signed communicability", "Coherence"]
    for r, (row_label, topo) in enumerate(rows):
        adj, nodes = load_adjacency(topo)
        labels = nodes if len(nodes) == 2 else None
        mats = [
            np.where(adj != 0, adj, np.nan),
            influence_matrix(adj),
            signed_communicability(adj),
            coherence_matrix(adj),
        ]
        for c, mat in enumerate(mats):
            ax = fig.add_subplot(gs[r, c + 1])
            vmax = (
                max(1.0, np.nanmax(np.abs(mat))) if c == 2 else 1.0
            )  # communicability is unbounded
            draw_matrix(
                ax, mat, titles[c] if r == 0 else "", labels if labels else "auto", vmax
            )
            if c == 0 and row_label:
                ax.set_ylabel(row_label, fontsize=14, labelpad=10)

    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(
        os.path.join(save_dir, "Method_comparison.png"),
        dpi=300,
        transparent=True,
        bbox_inches="tight",
    )
    fig.savefig(
        os.path.join(save_dir, "Method_comparison.svg"),
        dpi=300,
        transparent=True,
        bbox_inches="tight",
    )
    plt.close(fig)


if __name__ == "__main__":
    plot_method_comparison()
