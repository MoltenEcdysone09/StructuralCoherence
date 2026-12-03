import os
import gzip
import json
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from pathlib import Path
import networkx as nx

# =====================================================================
# 1. STYLE & DESIGN PARAMETERS (Nord Theme)
# =====================================================================

NORD_COLORS = {
    "dark": "#2e3440",
    "gray": "#3b4252",
    "red": "#bf616a",
    "blue": "#5e81ac",
    "green": "#a3be8c",
    "yellow": "#ebcb8b",
    "purple": "#b48ead",
    "orange": "#d08770",
    "cyan": "#8fbcbb",
    "light_blue": "#88c0d0",
}

NORD_PALETTE = [
    NORD_COLORS["red"],
    NORD_COLORS["blue"],
    NORD_COLORS["green"],
    NORD_COLORS["yellow"],
    NORD_COLORS["purple"],
    NORD_COLORS["light_blue"],
]


def set_global_nord_style():
    """Configures Matplotlib global settings for the Nord aesthetic."""
    plt.style.use("default")

    # Let Seaborn dynamically scale all fonts, lines, and markers for a larger canvas.
    # 'talk' is usually perfect for presentations. Use 'poster' if it's still too small.
    sns.set_context("paper", font_scale=1.6)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Roboto", "Arial", "DejaVu Sans"],
            # You can remove the hardcoded font.size and labelsize here,
            # as sns.set_context handles the hierarchy automatically.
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
# 2. DATA PREPROCESSING MODULE
# =====================================================================


def convert_trn_to_topo(trn_path, output_dir, output_filename="ecoli_trn.topo"):
    """Converts a TRN CSV file into a Source-Target-Type Topology file."""
    df = pd.read_csv(trn_path)
    subset = df[["regulator_name", "target_name", "effect"]].copy()
    subset = subset.dropna(subset=["regulator_name", "target_name"])

    effect_map = {"activation": 1, "repression": -1}
    subset["Type"] = subset["effect"].str.lower().map(effect_map)
    subset = subset.dropna(subset=["Type"])
    subset["Type"] = subset["Type"].astype(int)

    topo_df = subset.rename(
        columns={"regulator_name": "Source", "target_name": "Target"}
    )[["Source", "Target", "Type"]]

    output_path = os.path.join(output_dir, output_filename)
    topo_df.to_csv(output_path, sep=" ", index=False)
    return topo_df


def load_and_preprocess_data(data_dir, cmat_parquet_path):
    """
    Loads raw matrices and executes expression filter pipelines.
    Returns structured data frames and the filtered active module list.
    """
    # Load expression expression datasets
    M = pd.read_csv(os.path.join(data_dir, "M.csv"), index_col=0)
    # iModulon-specific gene weight thresholds published with PRECISE-1K
    # (same decomposition as M.csv and A.csv)
    with gzip.open(
        os.path.join(
            data_dir,
            "SBRG-precise1k-71e1157",
            "data",
            "precise1k",
            "precise1k.json.gz",
        ),
        "rt",
    ) as fh:
        p1k_thresholds = json.load(fh)["thresholds"]
    if isinstance(p1k_thresholds, str):
        p1k_thresholds = json.loads(p1k_thresholds)
    thresholds = pd.DataFrame({"threshold": pd.Series(p1k_thresholds, dtype=float)})
    thresholds.index.name = "imodulon_name"
    trn = pd.read_csv(os.path.join(data_dir, "e_coli_modulome_trn.csv"))
    metadata = pd.read_csv(os.path.join(data_dir, "metadata.csv"), index_col=0)
    imodulon_table = pd.read_csv(
        os.path.join(data_dir, "imodulon_table.csv"), index_col=0
    )
    A = pd.read_csv(os.path.join(data_dir, "A.csv"), index_col=0)

    # Map baseline gene identifiers
    gene_map = (
        trn[["target_id", "target_name"]]
        .drop_duplicates("target_id")
        .set_index("target_id")["target_name"]
        .to_dict()
    )

    # Generate network topography formats
    convert_trn_to_topo(os.path.join(data_dir, "e_coli_modulome_trn.csv"), data_dir)

    # Load experimental interaction matrix layout
    cmat = pd.read_parquet(cmat_parquet_path)

    # Execute step-wise sample constraints filtering
    wt_mask = metadata["Strain"].str.contains("MG1655", case=False, na=False)
    is_evolved = metadata["Evolved Sample"].astype(str).str.lower() == "true"
    selected_samples = metadata[wt_mask & ~is_evolved].index
    selected_samples = [s for s in selected_samples if s in A.columns]
    print(f"Selected Samples: {len(selected_samples)} (WT/Non-Evolved)")

    # Execute functional module layout filtering
    if "enrichment_category" in imodulon_table.columns:
        non_genomic = imodulon_table[
            imodulon_table["enrichment_category"] != "Genomic"
        ].index
        candidate_modules = [m for m in non_genomic if m in M.columns]
    else:
        candidate_modules = M.columns.tolist()

    candidate_modules = [m for m in candidate_modules if m in A.index]

    # Calculate variance boundaries across valid experimental dimensions
    A_subset = A.loc[candidate_modules, selected_samples]
    active_modules = A_subset[A_subset.std(axis=1) > 0.1].index.tolist()
    print(f"Active Modules: {len(active_modules)} (Filtered from {len(M.columns)})")

    return M, cmat, thresholds, gene_map, active_modules


# =====================================================================
# 3. CORE COHERENCE ANALYSIS MODULE
# =====================================================================


def get_imodulon_genes(imodulon_name, M, thresholds, gene_map):
    """Retrieves significant weight distributions for a specified target iModulon."""
    if imodulon_name not in M.columns:
        return f"Error: '{imodulon_name}' not found in M matrix columns."

    weights = M[imodulon_name]
    thresh = (
        thresholds.loc[imodulon_name, "threshold"]
        if imodulon_name in thresholds.index
        else 0.05
    )
    significant_genes = weights[weights.abs() > thresh].to_frame(name="Weight")

    significant_genes["Gene_Name"] = [
        gene_map.get(str(g), str(g)) for g in significant_genes.index
    ]
    return significant_genes.sort_values(by="Weight", ascending=False)


def analyze_module_coherence(target_mod, M, cmat, thresholds, gene_map, verbose=False):
    """Performs pair-wise comparison and classification tests against interaction targets."""
    if verbose:
        print(f"Processing: {target_mod}...", end=" ")

    if target_mod not in M.columns:
        if verbose:
            print("Error: Not in M matrix.")
        return None

    thresh = (
        thresholds.loc[target_mod, "threshold"]
        if target_mod in thresholds.index
        else 0.05
    )
    weights = M[target_mod]
    df_genes = weights[weights.abs() > thresh].to_frame(name="Weight")

    df_genes["Gene_Name"] = [gene_map.get(str(g), str(g)) for g in df_genes.index]
    b_numbers = df_genes.index.to_series()
    df_genes["Gene_Name"] = df_genes["Gene_Name"].fillna(b_numbers)

    module_gene_list = df_genes["Gene_Name"].unique()
    valid_genes = [g for g in module_gene_list if g in cmat.index and g in cmat.columns]

    if len(valid_genes) < 2:
        if verbose:
            print("Skipped (Not enough genes).")
        return None

    module_cmat = cmat.loc[valid_genes, valid_genes]
    pairs_df = module_cmat.stack().reset_index()
    pairs_df.columns = ["Gene_A", "Gene_B", "CohVal"]

    # Explicitly purge unmeasured array spacing to guarantee correct sparse coordinates
    pairs_df = pairs_df.dropna(subset=["CohVal"])
    pairs_df = pairs_df[pairs_df["Gene_A"] != pairs_df["Gene_B"]].copy()

    if pairs_df.empty:
        if verbose:
            print("Skipped (No interactions found).")
        return None

    pairs_df["Gene_A"] = pairs_df["Gene_A"].astype(str)
    pairs_df["Gene_B"] = pairs_df["Gene_B"].astype(str)

    weight_dict = df_genes.set_index("Gene_Name")["Weight"].to_dict()
    pairs_df["Weight_A"] = pairs_df["Gene_A"].map(weight_dict)
    pairs_df["Weight_B"] = pairs_df["Gene_B"].map(weight_dict)
    pairs_df["Weight_Product"] = pairs_df["Weight_A"] * pairs_df["Weight_B"]

    if pairs_df["Weight_Product"].std() == 0 or pairs_df["CohVal"].std() == 0:
        rho, p_val = 0, 1.0
    else:
        rho, p_val = stats.spearmanr(pairs_df["Weight_Product"], pairs_df["CohVal"])

    pairs_df["Predicted_Pos"] = pairs_df["Weight_Product"] > 0
    pairs_df["Actual_Pos"] = pairs_df["CohVal"] > 0

    report_dict = classification_report(
        pairs_df["Actual_Pos"],
        pairs_df["Predicted_Pos"],
        output_dict=True,
        zero_division=0,
    )

    if verbose:
        print(f"Done. (Pairs: {len(pairs_df)})")

    return {
        "Module": target_mod,
        "Gene_Count": len(df_genes),
        "Valid_Genes_In_Cmat": len(valid_genes),
        "Interacting_Pairs": len(pairs_df),
        "Spearman_Rho": rho,
        "P_Value": p_val,
        "Precision": report_dict.get("True", {}).get("precision", 0),
        "Recall": report_dict.get("True", {}).get("recall", 0),
        "F1_Score": report_dict.get("True", {}).get("f1-score", 0),
    }


def analyze_module_coherence_undirected(
    target_mod, M, cmat, thresholds, gene_map, verbose=False
):
    """
    Analyzes Module vs Interaction Network using an upper triangular matrix strategy.

    Directly compares C_ij and C_ji for each distinct pair of genes to categorize
    them as cooperative (True) or antagonistic (False):
    - Both directions are NaN: Removed from comparison.
    - One direction is NaN, the other is negative: Antagonistic.
    - One direction is NaN, the other is positive: Cooperative.
    - Both directions positive: Cooperative.
    - Signs mismatch, or both directions negative (mutual repression): Antagonistic.

    The coherence-derived sign is the prediction; the sign of the iModulon
    weight product is the empirical reference.
    """
    if verbose:
        print(f"Processing: {target_mod}...", end=" ")

    if target_mod not in M.columns:
        if verbose:
            print("Error: Not in M matrix.")
        return None

    thresh = (
        thresholds.loc[target_mod, "threshold"]
        if target_mod in thresholds.index
        else 0.05
    )
    weights = M[target_mod]
    df_genes = weights[weights.abs() > thresh].to_frame(name="Weight")

    df_genes["Gene_Name"] = [gene_map.get(str(g), str(g)) for g in df_genes.index]
    b_numbers = df_genes.index.to_series()
    df_genes["Gene_Name"] = df_genes["Gene_Name"].fillna(b_numbers)

    module_gene_list = df_genes["Gene_Name"].unique()
    valid_genes = [g for g in module_gene_list if g in cmat.index and g in cmat.columns]

    if len(valid_genes) < 2:
        if verbose:
            print("Skipped (Not enough genes).")
        return None

    # 1. Subset the square 2D matrix slice for valid genes
    module_cmat = cmat.loc[valid_genes, valid_genes]
    mat_values = module_cmat.to_numpy(dtype=float)
    n = len(valid_genes)

    # 2. Get coordinates for the upper triangular matrix (k=1 excludes the diagonal)
    row_idx, col_idx = np.triu_indices(n, k=1)

    # 3. Pull C_ij and C_ji simultaneously using vectorized lookups
    v1 = mat_values[row_idx, col_idx]  # Forward direction: Gene_1 -> Gene_2
    v2 = mat_values[col_idx, row_idx]  # Reverse direction: Gene_2 -> Gene_1

    # 4. Construct the pair framework directly from the vector arrays
    undirected_df = pd.DataFrame(
        {
            "Gene_1": [valid_genes[r] for r in row_idx],
            "Gene_2": [valid_genes[c] for c in col_idx],
            "v1": v1,
            "v2": v2,
        }
    )

    # Strategy Rule: If both directional links are unmeasured (NaN), drop the pair
    undirected_df = undirected_df.dropna(subset=["v1", "v2"], how="all").copy()

    if undirected_df.empty:
        if verbose:
            print("Skipped (No valid undirected pairs after NaN filtering).")
        return None

    # Strategy Rule: Determine the predicted sign from coherence
    def determine_coherence_sign(row):
        val1, val2 = row["v1"], row["v2"]
        if np.isnan(val1):
            return val2 > 0  # Cooperative if positive, antagonistic if negative
        if np.isnan(val2):
            return val1 > 0  # Cooperative if positive, antagonistic if negative

        # Both positive -> Cooperative (True)
        # Signs mismatch or both negative (mutual repression) -> Antagonistic (False)
        return (val1 > 0) and (val2 > 0)

    undirected_df["Predicted_Pos"] = undirected_df.apply(
        determine_coherence_sign, axis=1
    )

    # Map module weights to the gene pairs
    weight_dict = df_genes.set_index("Gene_Name")["Weight"].to_dict()
    undirected_df["Weight_1"] = undirected_df["Gene_1"].map(weight_dict)
    undirected_df["Weight_2"] = undirected_df["Gene_2"].map(weight_dict)
    undirected_df["Weight_Product"] = (
        undirected_df["Weight_1"] * undirected_df["Weight_2"]
    )

    # Empirical reference sign from the iModulon weight product
    undirected_df["Actual_Pos"] = undirected_df["Weight_Product"] > 0

    # Create composite representative values for rank correlation
    undirected_df["CohVal_Rep"] = undirected_df["v1"].fillna(undirected_df["v2"])
    both_measured = undirected_df["v1"].notna() & undirected_df["v2"].notna()
    undirected_df.loc[both_measured, "CohVal_Rep"] = (
        undirected_df["v1"] + undirected_df["v2"]
    ) / 2

    # Calculate statistics
    if (
        undirected_df["Weight_Product"].std() == 0
        or undirected_df["CohVal_Rep"].std() == 0
    ):
        rho, p_val = 0, 1.0
    else:
        rho, p_val = stats.spearmanr(
            undirected_df["Weight_Product"], undirected_df["CohVal_Rep"]
        )

    report_dict = classification_report(
        undirected_df["Actual_Pos"],
        undirected_df["Predicted_Pos"],
        output_dict=True,
        zero_division=0,
    )

    if verbose:
        print(f"Done. (Undirected Pairs: {len(undirected_df)})")

    return {
        "Module": target_mod,
        "Gene_Count": len(df_genes),
        "Valid_Genes_In_Cmat": len(valid_genes),
        "Interacting_Pairs": len(undirected_df),
        "Spearman_Rho": rho,
        "P_Value": p_val,
        "Precision": report_dict.get("True", {}).get("precision", 0),
        "Recall": report_dict.get("True", {}).get("recall", 0),
        "F1_Score": report_dict.get("True", {}).get("f1-score", 0),
    }


def run_precision_recall_analysis(
    active_modules, M, cmat, thresholds, gene_map, verbose=False
):
    """Loops through active modules to execute batch processing metrics generation."""
    print(f"Starting analysis on {len(active_modules)} modules...")
    results_list = []
    for mod in active_modules:
        # res = analyze_module_coherence(
        #     mod, M, cmat, thresholds, gene_map, verbose=verbose
        # )
        res = analyze_module_coherence_undirected(
            mod, M, cmat, thresholds, gene_map, verbose=verbose
        )
        if res:
            results_list.append(res)

    results_df = pd.DataFrame(results_list)
    print(f"\nAnalysis Complete. Successfully analyzed {len(results_df)} modules.")
    return results_df


# =====================================================================
# 3b. DIRECT-LINK COMPARISON: COHERENCE VS ADJACENCY
# =====================================================================


def load_signed_adjacency(topo_path):
    """Reads a .topo file into a signed adjacency DataFrame (source rows, target columns; 1 activation, -1 inhibition)."""
    topo_path = Path(topo_path)
    with topo_path.open("r") as fh:
        first_line = fh.readline()
    delimiter = "," if "," in first_line else r"\s+"
    topo_df = pd.read_csv(topo_path, sep=delimiter).replace({2: -1})
    graph = nx.from_pandas_edgelist(
        topo_df, source="Source", target="Target", edge_attr="Type", create_using=nx.DiGraph
    )
    nodes = list(graph.nodes())
    return pd.DataFrame(
        nx.to_numpy_array(graph, nodelist=nodes, weight="Type"), index=nodes, columns=nodes
    )


def collect_linked_pairs(active_modules, M, cmat, adj, thresholds, gene_map):
    """
    Per-pair table for the undirected iModulon analysis. Gene selection and pair filtering
    follow analyze_module_coherence_undirected. Adds whether the two genes share a direct
    edge (either direction) and the mean sign of those edges.
    """
    rows = []
    for target_mod in active_modules:
        thresh = (
            thresholds.loc[target_mod, "threshold"]
            if target_mod in thresholds.index
            else 0.05
        )
        weights = M[target_mod]
        df_genes = weights[weights.abs() > thresh].to_frame(name="Weight")
        df_genes["Gene_Name"] = [gene_map.get(str(g), str(g)) for g in df_genes.index]
        df_genes["Gene_Name"] = df_genes["Gene_Name"].fillna(df_genes.index.to_series())

        valid_genes = [
            g for g in df_genes["Gene_Name"].unique() if g in cmat.index and g in cmat.columns
        ]
        if len(valid_genes) < 2:
            continue

        mat_values = cmat.loc[valid_genes, valid_genes].to_numpy(dtype=float)
        row_idx, col_idx = np.triu_indices(len(valid_genes), k=1)
        v1, v2 = mat_values[row_idx, col_idx], mat_values[col_idx, row_idx]
        keep = ~(np.isnan(v1) & np.isnan(v2))
        if not keep.any():
            continue
        v1, v2, row_idx, col_idx = v1[keep], v2[keep], row_idx[keep], col_idx[keep]

        edges = adj.reindex(index=valid_genes, columns=valid_genes).fillna(0).to_numpy(dtype=float)
        e1, e2 = edges[row_idx, col_idx], edges[col_idx, row_idx]
        n_edges = (e1 != 0).astype(int) + (e2 != 0).astype(int)

        weight_dict = df_genes.set_index("Gene_Name")["Weight"].to_dict()
        w1 = np.array([weight_dict[valid_genes[r]] for r in row_idx])
        w2 = np.array([weight_dict[valid_genes[c]] for c in col_idx])

        rows.append(
            pd.DataFrame(
                {
                    "Module": target_mod,
                    "CohVal_Rep": np.where(
                        np.isnan(v1), v2, np.where(np.isnan(v2), v1, (v1 + v2) / 2)
                    ),
                    "Edge_Sign": np.where(
                        n_edges > 0, (e1 + e2) / np.maximum(n_edges, 1), np.nan
                    ),
                    "Direct_Edge": n_edges > 0,
                    "Actual_Pos": w1 * w2 > 0,
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def direct_pair_aurocs(pairs_df):
    """AUROC of coherence and of the edge sign on directly linked pairs."""
    if pairs_df.empty:
        return np.nan, np.nan, 0
    direct = pairs_df[pairs_df["Direct_Edge"]]
    if direct["Actual_Pos"].nunique() < 2:
        return np.nan, np.nan, len(direct)
    return (
        roc_auc_score(direct["Actual_Pos"], direct["CohVal_Rep"]),
        roc_auc_score(direct["Actual_Pos"], direct["Edge_Sign"]),
        len(direct),
    )


def paired_bootstrap_aurocs(direct_df, n_boot=5000, seed=1):
    """Resamples the same pairs for both predictors, so the two AUROC distributions are paired."""
    rng = np.random.default_rng(seed)
    y = direct_df["Actual_Pos"].to_numpy()
    coh = direct_df["CohVal_Rep"].to_numpy()
    edge = direct_df["Edge_Sign"].to_numpy()
    boot_coh, boot_edge = [], []
    for _ in range(n_boot):
        k = rng.integers(0, len(y), len(y))
        if y[k].all() or (~y[k]).all():
            continue
        boot_coh.append(roc_auc_score(y[k], coh[k]))
        boot_edge.append(roc_auc_score(y[k], edge[k]))
    return np.array(boot_coh), np.array(boot_edge)


def run_direct_link_comparison(
    active_modules, M, cmat, thresholds, gene_map, wt_topo_path, shuffled_topo_dir, shuffled_cohmat_dir
):
    """WT direct-pair table with paired bootstrap, plus direct pairs and AUROCs for each shuffled network."""
    wt_adj = load_signed_adjacency(wt_topo_path)
    wt_pairs = collect_linked_pairs(active_modules, M, cmat, wt_adj, thresholds, gene_map)
    direct_df = wt_pairs[wt_pairs["Direct_Edge"]].reset_index(drop=True)
    boot_coh, boot_edge = paired_bootstrap_aurocs(direct_df)

    shuffled, shuffled_direct = [], []
    for coh_path in sorted(Path(shuffled_cohmat_dir).glob("*/*_CohMat.parquet")):
        rand_name = coh_path.name.replace("_CohMat.parquet", "")
        topo_path = Path(shuffled_topo_dir) / f"{rand_name}.topo"
        if not topo_path.exists():
            continue
        rand_pairs = collect_linked_pairs(
            active_modules, M, pd.read_parquet(coh_path), load_signed_adjacency(topo_path),
            thresholds, gene_map,
        )
        auc_coh, auc_edge, n_direct = direct_pair_aurocs(rand_pairs)
        if not rand_pairs.empty:
            shuffled_direct.append(rand_pairs[rand_pairs["Direct_Edge"]])
        shuffled.append(
            {"Network": rand_name, "AUROC_Coherence": auc_coh, "AUROC_Adjacency": auc_edge, "Direct_Pairs": n_direct}
        )
    return direct_df, boot_coh, boot_edge, pd.DataFrame(shuffled), shuffled_direct


# =====================================================================
# 4. VISUALIZATION AND REPORTING MODULE
# =====================================================================


def plot_coverage_regression_F(plot_df, save_dir):
    """Generates the Network Coverage scaling regression layout plot."""
    plt.figure(figsize=(6, 6))
    r, p = stats.spearmanr(plot_df["Gene_Count"], plot_df["Valid_Genes_In_Cmat"])

    sns.regplot(
        data=plot_df,
        x="Gene_Count",
        y="Valid_Genes_In_Cmat",
        color=NORD_COLORS["green"],
        scatter_kws={"s": 120},
        line_kws={"color": NORD_COLORS["red"], "alpha": 0.9},
    )

    max_val = (
        min(plot_df["Gene_Count"].max(), plot_df["Valid_Genes_In_Cmat"].max()) + 30
    )
    plt.plot(
        [0, max_val],
        [0, max_val],
        ls="--",
        c=NORD_COLORS["dark"],
        linewidth=2.5,
        alpha=0.7,
        label="Perfect Coverage",
    )

    stats_text = f"Spearman ρ = {r:.2f}\np-value = {p:.2e}"
    plt.text(
        0.80,
        0.08,
        stats_text,
        transform=plt.gca().transAxes,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round", fc="white", alpha=0.9, edgecolor=NORD_COLORS["gray"]
        ),
        # fontsize=10,
        color=NORD_COLORS["dark"],
    )

    plt.xlabel("Genes in Module")
    plt.ylabel("Genes from Coherence Matrix")
    # plt.title("Network Coverage")
    plt.legend(loc="upper left", frameon=False)
    plt.tight_layout()
    plt.savefig(
        os.path.join(save_dir, "corr_cohvsmodulon.png"), dpi=300, transparent=True
    )
    plt.savefig(
        os.path.join(save_dir, "corr_cohvsmodulon.svg"), dpi=300, transparent=True
    )
    plt.close()


def plot_performance_quadrants_F(plot_df, save_dir):
    """Generates the discrete performance classification quadrant overview scatter plot."""
    plt.figure(figsize=(6, 5))
    nord_f1_cmap = LinearSegmentedColormap.from_list(
        "nord_f1_seq",
        [NORD_COLORS["blue"], NORD_COLORS["green"]],
    )

    sns.scatterplot(
        data=plot_df,
        x="Precision",
        y="Recall",
        size="F1_Score",
        hue="F1_Score",
        sizes=(20, 200),
        palette=nord_f1_cmap,
        color=NORD_COLORS["blue"],
        edgecolor=NORD_COLORS["dark"],
        linewidth=1.2,
        alpha=0.9,
        legend=False,
    )

    plt.axhline(0.5, color=NORD_COLORS["gray"], linestyle="--", linewidth=1.5)
    plt.axvline(0.5, color=NORD_COLORS["gray"], linestyle="--", linewidth=1.5)

    q1 = len(plot_df[(plot_df["Precision"] > 0.5) & (plot_df["Recall"] > 0.5)])
    q2 = len(plot_df[(plot_df["Precision"] <= 0.5) & (plot_df["Recall"] > 0.5)])
    q3 = len(plot_df[(plot_df["Precision"] <= 0.5) & (plot_df["Recall"] <= 0.5)])
    q4 = len(plot_df[(plot_df["Precision"] > 0.5) & (plot_df["Recall"] <= 0.5)])

    plt.text(
        0.59,
        0.59,
        f"n={q1}",
        ha="center",
        va="center",
        # fontsize=12,
        color=NORD_COLORS["green"],
    )
    plt.text(
        0.59,
        0.41,
        f"n={q4}",
        ha="center",
        va="center",
        # fontsize=12,
        color=NORD_COLORS["blue"],
    )
    plt.text(
        0.41,
        0.41,
        f"n={q3}",
        ha="center",
        va="center",
        # fontsize=12,
        color=NORD_COLORS["red"],
    )
    plt.text(
        0.41,
        0.59,
        f"n={q2}",
        ha="center",
        va="center",
        # fontsize=12,
        color=NORD_COLORS["orange"],
    )

    norm = Normalize(vmin=plot_df["F1_Score"].min(), vmax=plot_df["F1_Score"].max())
    sm = ScalarMappable(cmap=nord_f1_cmap, norm=norm)
    sm.set_array([])

    cbar = plt.colorbar(sm, ax=plt.gca())
    cbar.set_label("F1 Score", labelpad=10)

    plt.xlabel("Precision")
    plt.ylabel("Recall")
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.05, 1.05)
    plt.title("Module Performance Quadrants")
    plt.tight_layout()
    plt.savefig(
        os.path.join(save_dir, "PrecisionvsRecall.png"), dpi=300, transparent=True
    )
    plt.savefig(
        os.path.join(save_dir, "PrecisionvsRecall.svg"), dpi=300, transparent=True
    )
    plt.close()


def plot_volcano_significance_F(plot_df, save_dir):
    """Generates rank correlation volcano plot mapping rho coefficients against significance logs."""
    import numpy as np

    # Create a working copy to avoid SettingWithCopy warnings
    plot_df = plot_df.copy()

    # Define significance thresholds based on your existing axes lines
    p_threshold = -np.log10(0.05)
    rho_threshold = 0.35

    # Categorize points based on correlation direction and significance thresholds
    conditions = [
        (plot_df["-log10(p_value)"] > p_threshold)
        & (plot_df["Spearman_Rho"] > rho_threshold),
        (plot_df["-log10(p_value)"] > p_threshold)
        & (plot_df["Spearman_Rho"] < -rho_threshold),
    ]
    choices = ["Significant Positive", "Significant Negative"]
    plot_df["Significance_Category"] = np.select(
        conditions, choices, default="Not Significant"
    )

    # Map categories to the requested Nord colors
    volcano_palette = {
        "Significant Positive": NORD_COLORS["green"],
        "Significant Negative": NORD_COLORS["red"],
        "Not Significant": NORD_COLORS["gray"],
    }

    plt.figure(figsize=(6, 5))

    sns.scatterplot(
        data=plot_df,
        x="Spearman_Rho",
        y="-log10(p_value)",
        hue="Significance_Category",
        palette=volcano_palette,
        s=120,
        edgecolor=NORD_COLORS["dark"],
        linewidth=1.2,
        alpha=0.8,
        legend=False,
    )

    plt.axhline(
        p_threshold,
        color=NORD_COLORS["gray"],
        linestyle="--",
        alpha=0.8,
        linewidth=1.5,
    )
    plt.axvline(
        rho_threshold,
        color=NORD_COLORS["gray"],
        linestyle="--",
        alpha=0.8,
        linewidth=1.5,
    )
    plt.axvline(
        -rho_threshold,
        color=NORD_COLORS["gray"],
        linestyle="--",
        alpha=0.8,
        linewidth=1.5,
    )

    # Label only the significant iModulons, each beside its point or joined to it by a line
    sig = plot_df[plot_df["Significance_Category"] != "Not Significant"]
    label_kw = dict(fontsize=9, va="center")
    leader = dict(arrowstyle="-", color=NORD_COLORS["gray"], lw=0.8, alpha=0.7, shrinkA=0, shrinkB=5)
    high = sig[(sig["Spearman_Rho"] > 0) & (sig["-log10(p_value)"] >= 3)]
    low = sig[(sig["Spearman_Rho"] > 0) & (sig["-log10(p_value)"] < 3)]
    low_right = low[low["Spearman_Rho"] >= 0.65].sort_values("-log10(p_value)", ascending=False)
    low_left = low[low["Spearman_Rho"] < 0.65].sort_values("-log10(p_value)", ascending=False)
    neg = sig[sig["Spearman_Rho"] < 0]

    for _, row in high.iterrows():  # well separated: label beside the point
        plt.annotate(row["Module"], (row["Spearman_Rho"], row["-log10(p_value)"]), xytext=(10, 0),
                     textcoords="offset points", ha="left", color=NORD_COLORS["dark"], **label_kw)
    for dy, (_, row) in zip([10, -12], low_left.iterrows()):  # left edge of the cluster: above / below
        plt.annotate(row["Module"], (row["Spearman_Rho"], row["-log10(p_value)"]), xytext=(0, dy),
                     textcoords="offset points", ha="center", color=NORD_COLORS["dark"], **label_kw)

    def _segments_cross(p1, p2, p3, p4):
        orient = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return orient(p1, p2, p3) * orient(p1, p2, p4) < 0 and orient(p3, p4, p1) * orient(p3, p4, p2) < 0

    if len(low_right):  # dense right edge: label column with leader lines, kept off the threshold line
        x_col, n = 0.88, len(low_right)
        n_up = n - n // 2
        y_text = list(np.linspace(low_right["-log10(p_value)"].max() + 0.65, p_threshold + 0.55, n_up)) + list(
            np.linspace(p_threshold - 0.4, p_threshold - 1.0, n // 2)
        )
        pts = list(zip(low_right["Spearman_Rho"], low_right["-log10(p_value)"]))
        names = list(low_right["Module"])
        order, changed = list(range(n)), True
        while changed:  # swap neighbouring labels until no leader lines cross
            changed = False
            for i in range(n - 1):
                a, b = order[i], order[i + 1]
                if _segments_cross(pts[a], (x_col, y_text[i]), pts[b], (x_col, y_text[i + 1])):
                    order[i], order[i + 1] = b, a
                    changed = True
        for yt, k in zip(y_text, order):
            plt.annotate(names[k], pts[k], xytext=(x_col, yt), ha="left", color=NORD_COLORS["dark"],
                         arrowprops=leader, **label_kw)
    for _, row in neg.iterrows():  # significant negatives in red, below the point
        plt.annotate(row["Module"], (row["Spearman_Rho"], row["-log10(p_value)"]), xytext=(0, -14),
                     textcoords="offset points", ha="center", color=NORD_COLORS["red"], **label_kw)
    plt.xlim(plot_df["Spearman_Rho"].min() - 0.08, 1.2)

    plt.xlabel(r"Spearman $\rho$")
    plt.ylabel(r"Significance ($-\log_{10}(p\text{-value})$)")
    plt.tight_layout()

    import os

    plt.savefig(
        os.path.join(save_dir, "Volcano_Spearman.png"), dpi=300, transparent=True
    )
    plt.savefig(
        os.path.join(save_dir, "Volcano_Spearman.svg"), dpi=300, transparent=True
    )
    plt.close()


def plot_direct_pairs_coherence_vs_adjacency_F(direct_df, boot_coh, boot_edge, shuffled_df, save_dir):
    """Box plots of direct-pair AUROC: WT (paired bootstrap) and shuffled networks, coherence vs adjacency."""

    def stars(p):
        return "***" if p <= 0.001 else "**" if p <= 0.01 else "*" if p <= 0.05 else "ns"

    diff = boot_coh - boot_edge
    p_wt = max((diff <= 0).mean(), 1 / len(diff))
    sh = shuffled_df[["AUROC_Coherence", "AUROC_Adjacency"]].dropna()
    p_sh = stats.wilcoxon(sh["AUROC_Coherence"], sh["AUROC_Adjacency"]).pvalue

    groups = [
        (0.8, boot_edge, NORD_COLORS["orange"], 0.9),
        (1.2, sh["AUROC_Adjacency"].to_numpy(), NORD_COLORS["orange"], 0.25),
        (1.8, boot_coh, NORD_COLORS["blue"], 0.9),
        (2.2, sh["AUROC_Coherence"].to_numpy(), NORD_COLORS["blue"], 0.25),
    ]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.axhline(0.5, color=NORD_COLORS["gray"], linestyle="--", linewidth=1.5, zorder=0)
    for pos, vals, color, alpha in groups:
        bp = ax.boxplot(
            vals, positions=[pos], widths=0.22, patch_artist=True, showfliers=False,
            medianprops=dict(color=NORD_COLORS["dark"], linewidth=2),
            whiskerprops=dict(color=NORD_COLORS["dark"], linewidth=1.5),
            capprops=dict(color=NORD_COLORS["dark"], linewidth=1.5),
            boxprops=dict(edgecolor=NORD_COLORS["dark"], linewidth=1.5),
        )
        bp["boxes"][0].set_facecolor(matplotlib.colors.to_rgba(color, alpha))
        if alpha < 0.5:  # shuffled networks: one point per network
            ax.scatter(pos + rng.uniform(-0.06, 0.06, len(vals)), vals, s=14,
                       color=NORD_COLORS["gray"], alpha=0.5, linewidth=0, zorder=3)

    # median AUROC above each WT box
    for pos, vals in [(0.8, boot_edge), (1.8, boot_coh)]:
        q1, q3 = np.percentile(vals, [25, 75])
        whisker_top = vals[vals <= q3 + 1.5 * (q3 - q1)].max()
        ax.text(pos, whisker_top + 0.012, f"{np.median(vals):.2f}", ha="center", va="bottom")

    top, bot = 0.95, 0.27
    ax.plot([0.8, 0.8, 1.8, 1.8], [top - 0.015, top, top, top - 0.015], color=NORD_COLORS["dark"], linewidth=1.5)
    ax.text(1.3, top + 0.005, stars(p_wt), ha="center", va="bottom")
    ax.plot([1.2, 1.2, 2.2, 2.2], [bot + 0.015, bot, bot, bot + 0.015], color=NORD_COLORS["dark"], linewidth=1.5)
    ax.text(1.7, bot - 0.008, stars(p_sh), ha="center", va="top")

    ax.set_xticks([1, 2], ["Adjacency\nmatrix", "Coherence\nmatrix"])
    ax.set_xlim(0.5, 2.5)
    ax.set_ylim(0.15, 1.02)
    ax.set_ylabel("AUROC")
    ax.legend(
        handles=[
            Patch(facecolor=matplotlib.colors.to_rgba(NORD_COLORS["gray"], 0.75), edgecolor=NORD_COLORS["dark"], label="WT network"),
            Patch(facecolor=matplotlib.colors.to_rgba(NORD_COLORS["gray"], 0.2), edgecolor=NORD_COLORS["dark"], label=f"Shuffled (n = {len(sh)})"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=11, frameon=True,
        edgecolor=NORD_COLORS["gray"], framealpha=1.0, fancybox=False,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "DirectPairs_Coherence_vs_Adjacency.png"), dpi=300, transparent=True)
    plt.savefig(os.path.join(save_dir, "DirectPairs_Coherence_vs_Adjacency.svg"), dpi=300, transparent=True)
    plt.close()

    print(f"Direct pairs: {len(direct_df)} | WT AUROC coherence {np.median(boot_coh):.3f}, adjacency {np.median(boot_edge):.3f}")
    print(f"Paired bootstrap difference {np.median(diff):.3f} (95% CI {np.percentile(diff, 2.5):.3f} to {np.percentile(diff, 97.5):.3f}), p = {p_wt:.2e}")
    print(f"Shuffled networks: {len(sh)} | median AUROC coherence {sh['AUROC_Coherence'].median():.3f}, adjacency {sh['AUROC_Adjacency'].median():.3f}, Wilcoxon p = {p_sh:.3f}")


def plot_direct_pairs_roc_F(direct_df, shuffled_direct, save_dir):
    """ROC curves on directly linked pairs: WT network (dark) and mean over shuffled networks (light)."""
    fpr_grid = np.linspace(0, 1, 101)

    def mean_shuffled_roc(score_col):
        tprs, aucs = [], []
        for d in shuffled_direct:
            if d["Actual_Pos"].nunique() < 2:
                continue
            fpr, tpr, _ = roc_curve(d["Actual_Pos"], d[score_col])
            tprs.append(np.interp(fpr_grid, fpr, tpr))
            aucs.append(roc_auc_score(d["Actual_Pos"], d[score_col]))
        tpr_mean = np.mean(tprs, axis=0)
        tpr_mean[0] = 0.0
        return tpr_mean, np.median(aucs)

    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=NORD_COLORS["gray"], linestyle="--", linewidth=1.5)
    for score_col, label, color in [
        ("Edge_Sign", "Adjacency", NORD_COLORS["orange"]),
        ("CohVal_Rep", "Coherence", NORD_COLORS["blue"]),
    ]:
        fpr, tpr, _ = roc_curve(direct_df["Actual_Pos"], direct_df[score_col])
        auc_wt = roc_auc_score(direct_df["Actual_Pos"], direct_df[score_col])
        ax.plot(fpr, tpr, color=color, linewidth=2.5, label=f"{label}, WT ({auc_wt:.2f})")
    for score_col, label, color in [
        ("Edge_Sign", "Adjacency", NORD_COLORS["orange"]),
        ("CohVal_Rep", "Coherence", NORD_COLORS["blue"]),
    ]:
        tpr_mean, auc_sh = mean_shuffled_roc(score_col)
        ax.plot(fpr_grid, tpr_mean, color=color, alpha=0.35, linewidth=2.5, label=f"{label}, shuffled ({auc_sh:.2f})")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=10, frameon=True, edgecolor=NORD_COLORS["gray"], framealpha=1.0, fancybox=False)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "DirectPairs_ROC.png"), dpi=300, transparent=True)
    plt.savefig(os.path.join(save_dir, "DirectPairs_ROC.svg"), dpi=300, transparent=True)
    plt.close()


def generate_plots_F(df, save_dir):
    """Unified master interface executing separated subset graphic pipelines."""
    plot_df = df[df["Interacting_Pairs"] >= 5].copy()
    if "-log10(p_value)" not in plot_df.columns:
        plot_df["-log10(p_value)"] = -np.log10(plot_df["P_Value"] + 1e-300)

    plot_coverage_regression_F(plot_df, save_dir)
    plot_performance_quadrants_F(plot_df, save_dir)
    plot_volcano_significance_F(plot_df, save_dir)


def print_summary_reports_F(results_df):
    """Outputs structured metric tables and discrete partition counters to console logs."""
    top_matches = results_df.sort_values(by="F1_Score", ascending=False)
    print("\n--- Top Modules by Consistency (F1 Score) ---")
    print(
        top_matches[["Module", "Interacting_Pairs", "F1_Score", "Spearman_Rho"]].head(
            10
        )
    )

    top_corr = results_df.sort_values(by="Spearman_Rho", ascending=False)
    print("\n--- Top Modules by Correlation (Spearman Rho) ---")
    print(
        top_corr[
            ["Module", "Interacting_Pairs", "F1_Score", "Spearman_Rho", "P_Value"]
        ].head(10)
    )

    robust_df = results_df[results_df["Interacting_Pairs"] >= 5].copy()
    q1_count = len(
        robust_df[(robust_df["Precision"] > 0.5) & (robust_df["Recall"] > 0.5)]
    )
    q2_count = len(
        robust_df[(robust_df["Precision"] <= 0.5) & (robust_df["Recall"] > 0.5)]
    )
    q3_count = len(
        robust_df[(robust_df["Precision"] <= 0.5) & (robust_df["Recall"] <= 0.5)]
    )
    q4_count = len(
        robust_df[(robust_df["Precision"] > 0.5) & (robust_df["Recall"] <= 0.5)]
    )

    print("\n========================================================")
    print("MODULE PERFORMANCE QUADRANT SUMMARY (Min 5 Interacting Pairs)")
    print("========================================================")
    print(f"Total Robust Modules Evaluated: {len(robust_df)}")
    print(f"Q1 (Good Precision, Good Recall)         : {q1_count} modules")
    print(f"Q2 (Imprecise, High Recall)              : {q2_count} modules")
    print(f"Q3 (Low Precision, Low Recall / Mixed)   : {q3_count} modules")
    print(f"Q4 (Precise, Low Recall)                 : {q4_count} modules")
    print("========================================================")


# =====================================================================
# 5. UNIFIED MAIN PROGRAM FLOW
# =====================================================================

if __name__ == "__main__":
    # Define primary directory variables
    target_data_directory = "precise1k-v1.0"
    coherence_matrix_path = "./AbasyCohResults_Targeted/511145_v2022_sRDB22_eStrong_regNetwork_Strong/511145_v2022_sRDB22_eStrong_regNetwork_Strong_CohMat.parquet"

    # Step 1: Execute clean, logical structural separation mapping inputs
    M, cmat, thresholds, gene_map, active_modules = load_and_preprocess_data(
        data_dir=target_data_directory, cmat_parquet_path=coherence_matrix_path
    )

    # Step 2: Run bulk verification calculations pipeline
    results_df = run_precision_recall_analysis(
        active_modules=active_modules,
        M=M,
        cmat=cmat,
        thresholds=thresholds,
        gene_map=gene_map,
        verbose=False,
    )
    res = analyze_module_coherence_undirected(
        "IS1", M, cmat, thresholds, gene_map, verbose=False
    )

    # # Step 3: Emit numerical analytics data layout maps
    # print_summary_reports(results_df)

    combined_plot_dir = Path("./iModulon_Plots/Fig10")
    combined_plot_dir.mkdir(parents=True, exist_ok=True)

    # Step 4: Draw and export decoupled thematic plotting arrays
    generate_plots_F(df=results_df, save_dir=combined_plot_dir)

    # Step 5: Directly linked pairs - coherence vs adjacency, with shuffled networks as baseline
    wt_topo_path = "./AbasyTOPOS_Targeted/511145_v2022_sRDB22_eStrong_regNetwork_Strong.topo"
    shuffled_base = Path(
        "./WTvsShuffledAnalysis_AbasyNets_Targeted/511145_v2022_sRDB22_eStrong_regNetwork_Strong"
    )
    direct_df, boot_coh, boot_edge, shuffled_df, shuffled_direct = run_direct_link_comparison(
        active_modules=active_modules,
        M=M,
        cmat=cmat,
        thresholds=thresholds,
        gene_map=gene_map,
        wt_topo_path=wt_topo_path,
        shuffled_topo_dir=shuffled_base / "Shuffled_Networks",
        shuffled_cohmat_dir=shuffled_base / "Shuffled_CohMats",
    )
    plot_direct_pairs_coherence_vs_adjacency_F(
        direct_df, boot_coh, boot_edge, shuffled_df, combined_plot_dir
    )
    # plot_direct_pairs_roc_F(direct_df, shuffled_direct, combined_plot_dir)
