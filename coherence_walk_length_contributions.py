"""
Contribution of each walk length to the coherence matrix, the influence matrix and signed
communicability, for the inhibitory pair of the toggle switch (1x) and of the toggle switch
scaled 10x (100% density, no self-activation; mean over all inter-team pairs).

Top row: share of the final value (at L = WALK_LENGTH) contributed by each walk length.
Bottom row: |value| of each measure when computed with a maximum walk length L.
"""

import os
from math import factorial

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from cohcalc import parse_topodf

# =====================================================================
# 1. PARAMETERS
# =====================================================================

WALK_LENGTH = 10  # same maximum walk length as the coherence matrix
MAX_L_SCAN = 15  # bottom row extends past WALK_LENGTH to show the cutoff dependence
SHARE_FLOOR = 1e-4  # lower limit (%) of the log share axis in the top row

TOPO_TS = "./AllUniqueNets/Topologies/100_NN_NS.topo"
TOPO_TS_10X = "./ScaledTopos/100_NN_NS_010N_100D_ER_001R.topo"
OUTPUT_DIR = "./Coherence_Plots/Fig0"

NORD_COLORS = {
    "dark": "#2e3440",
    "gray": "#3b4252",
    "blue": "#5e81ac",
    "orange": "#d08770",
}
METHODS = [  # (name, colour, marker)
    ("Coherence", NORD_COLORS["dark"], "o"),
    ("Influence", NORD_COLORS["blue"], "s"),
    ("Signed communicability", NORD_COLORS["orange"], "^"),
]


def set_global_nord_style():
    """Configures Matplotlib global settings for the Nord aesthetic."""
    plt.style.use("default")
    sns.set_context("paper", font_scale=1.6)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Roboto", "Arial", "DejaVu Sans"],
            "text.color": NORD_COLORS["dark"],
            "axes.labelcolor": NORD_COLORS["dark"],
            "axes.titlecolor": NORD_COLORS["dark"],
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": NORD_COLORS["gray"],
            "axes.linewidth": 1.5,
            "xtick.color": NORD_COLORS["dark"],
            "ytick.color": NORD_COLORS["dark"],
            "grid.color": NORD_COLORS["gray"],
            "grid.alpha": 0.3,
            "legend.frameon": False,
        }
    )


set_global_nord_style()

# =====================================================================
# 2. PER-LENGTH TERMS
# =====================================================================


def load_adjacency(topo_path):
    """Signed adjacency (rows = source, columns = target), nodes sorted by name (T1_* then T2_*)."""
    adj, nodes = parse_topodf(topo_path)
    adj = np.asarray(adj, dtype=float)
    order = np.argsort(nodes)
    return adj[np.ix_(order, order)]


def walk_counts(adj, block, max_len):
    """Mean net signed walks X^(l) and total walks Y^(l) over the pairs in `block`, for l = 1..max_len."""
    signed, unsigned = np.eye(len(adj)), np.eye(len(adj))
    x, y = [], []
    for _ in range(max_len):
        signed, unsigned = signed @ adj, unsigned @ np.abs(adj)
        x.append(signed[block].mean())
        y.append(unsigned[block].mean())
    return np.array(x), np.array(y)


def per_length_terms(x, y, L):
    """Term contributed by each length l = 1..L to each measure at maximum walk length L.
    The terms of each measure sum to its value at L. All pairs in a block are equivalent here,
    so the block means of X and Y give the same ratios as the per-pair values."""
    x, y = x[:L], y[:L]
    lengths = np.arange(1, L + 1)
    inv_fact = np.array([1 / factorial(l) for l in lengths])
    ratio = np.divide(x, y, out=np.zeros_like(x), where=y != 0)
    exists = y > 0
    coh_w = inv_fact * exists / (inv_fact * exists).sum()
    return {
        "Coherence": coh_w * ratio,
        "Influence": ratio / L,  # 0/0 set to 0, every length weighted 1/L
        "Signed communicability": x
        * inv_fact,  # zero-length (identity) term is 0 off the diagonal
    }


# =====================================================================
# 3. PLOTTING
# =====================================================================


def frame(ax):
    """Full dark frame around each panel, as in the other analysis plots."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(NORD_COLORS["dark"])


def plot_walk_length_contributions(save_dir=OUTPUT_DIR):
    cases = [
        ("Toggle switch (1x)", TOPO_TS, (slice(0, 1), slice(1, 2))),
        ("Toggle switch (10x)", TOPO_TS_10X, (slice(0, 10), slice(10, 20))),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharey="row")
    width = 0.27

    for c, (title, topo, block) in enumerate(cases):
        adj = load_adjacency(topo)
        x, y = walk_counts(adj, block, MAX_L_SCAN)

        # top: share of the final value per walk length
        ax = axes[0, c]
        terms = per_length_terms(x, y, WALK_LENGTH)
        lengths = np.arange(1, WALK_LENGTH + 1)
        for k, (name, color, _) in enumerate(METHODS):
            share = 100 * terms[name] / terms[name].sum()
            # log axis: bars start at the lower limit; zero shares (no walks) are not drawn
            height = np.clip(
                share - SHARE_FLOOR, 0, None
            )  # bar top sits exactly at the share
            ax.bar(
                lengths + (k - 1) * width,
                height,
                width=width,
                color=color,
                label=name,
                edgecolor="white",
                linewidth=0.5,
                bottom=SHARE_FLOOR,
            )
        ax.set_xticks(lengths)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Walk length")
        if c == 0:
            ax.set_ylabel("Share of final value (%)")
        ax.set_yscale("log")
        ax.set_ylim(SHARE_FLOOR, 100)
        frame(ax)

        # bottom: |value| when computed with maximum walk length L
        ax = axes[1, c]
        scan = np.arange(1, MAX_L_SCAN + 1)
        for name, color, marker in METHODS:
            values = [abs(per_length_terms(x, y, L)[name].sum()) for L in scan]
            ax.plot(
                scan,
                values,
                color=color,
                marker=marker,
                markersize=6,
                linewidth=2,
                label=name,
            )
        ax.axvline(WALK_LENGTH, color=NORD_COLORS["gray"], linestyle=":", linewidth=1.2)
        ax.set_yscale("log")
        ax.set_xticks(scan[::2])
        ax.set_xlabel("Maximum walk length (L)")
        if c == 0:
            ax.set_ylabel("|Value|")
        frame(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))

    os.makedirs(save_dir, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(
            os.path.join(save_dir, f"WalkLength_contributions.{ext}"),
            dpi=300,
            transparent=True,
            bbox_inches="tight",
        )
    plt.close(fig)


if __name__ == "__main__":
    plot_walk_length_contributions()
