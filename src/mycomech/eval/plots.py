"""Shared figure style. Categorical colours follow a fixed, validated order
(CVD-safe; three slots sit below 3:1 contrast, so every figure has a legend
and distinct markers, and the report gives the numbers in tables)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

# Fixed colour and marker per model, used in every figure.
MODEL_STYLE = {
    "mycomech": ("#2a78d6", "o", "MycoMech (mechanistic head)"),
    "mycomech_direct": ("#eb6834", "s", "MycoMech, direct head"),
    "early_fusion": ("#1baf7a", "^", "Early-fusion transformer"),
    "gru_process": ("#eda100", "v", "GRU, process only"),
    "mlp": ("#e87ba4", "D", "MLP, concatenated views"),
    "lgbm": ("#008300", "P", "LightGBM, hand-crafted"),
    "lgbm_controls": ("#6250d6", "X", "LightGBM, controls only"),
    "constant": (MUTED, None, "Constant"),
}
VIEW_COLORS = {"proteome": "#2a78d6", "flux": "#eb6834"}
# Proteomics designs of the omics value map (observe_proteome.ASSAYS).
ASSAY_STYLE = {
    "base": (MUTED, "o", "Benchmark: every 72 h, noise 0.25"),
    "low_noise": ("#2a78d6", "s", "Every 72 h, noise 0.10"),
    "daily": ("#eb6834", "^", "Daily, noise 0.25"),
    "daily_low_noise": ("#1baf7a", "v", "Daily, noise 0.10"),
    "lrg1_assay": ("#6250d6", "D", "Every 72 h + LRG1 allele assay"),
}


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "lines.markersize": 5, "legend.fontsize": 8,
        "legend.frameon": False, "font.family": "DejaVu Sans", "text.color": INK,
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
