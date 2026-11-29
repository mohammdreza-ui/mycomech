"""Sparse, delayed proteomics on a panel of real Yeast-GEM genes.

The C-variant signature (LRG1 loss, cell-wall-integrity and cell-wall
synthesis up) is mixed linearly by biomass fraction, so it is faint while f is
small. Low pH also raises cell-wall-integrity proteins (an assumed stress
response), which deliberately confounds the C signal.
"""
import numpy as np

from .. import params as P

# Yeast-GEM v9 genes carry systematic IDs with empty names, so map them here.
CELL_WALL_SYNTH_IDS = {
    "YLR342W": "FKS1", "YGR032W": "GSC2", "YNL192W": "CHS1", "YBR038W": "CHS2", "YBR023C": "CHS3",
    "YKL104C": "GFA1", "YEL058W": "PCM1", "YDL103C": "QRI1", "YKL035W": "UGP1", "YMR105C": "PGM2",
}
CELL_WALL_SYNTH = set(CELL_WALL_SYNTH_IDS.values())
GROWTH_MODULES = {"glycolysis", "tca", "oxphos", "amino_acid", "purine"}
BATCH_GENE_SD = 0.1  # per-batch, per-gene offset (log2)

# Hypothetical measurement designs for the omics value map (scripts/03b_assays.py).
# "base" is the benchmark itself; the others change only how the proteome is
# measured, never the biology. lrg1_assay adds a direct LRG1 allele-fraction channel.
ASSAYS = {
    "base": dict(noise=P.PROTEOME_NOISE.value, every=P.PROTEOME_EVERY.value, lag=P.PROTEOME_LAG.value, allele=False),
    "low_noise": dict(noise=0.10, every=P.PROTEOME_EVERY.value, lag=P.PROTEOME_LAG.value, allele=False),
    "daily": dict(noise=P.PROTEOME_NOISE.value, every=24, lag=24, allele=False),
    "daily_low_noise": dict(noise=0.10, every=24, lag=24, allele=False),
    "lrg1_assay": dict(noise=P.PROTEOME_NOISE.value, every=P.PROTEOME_EVERY.value, lag=P.PROTEOME_LAG.value, allele=True),
}
ALLELE_NAME = "LRG1_allele"


def panel_effects(panel, rng):
    """Fixed (world-level) gene parameters shared by all campaigns."""
    G = len(panel)
    mod = np.array([g["module"] for g in panel])
    names = [g["name"] for g in panel]
    base = rng.normal(20, 2, G)
    dc = rng.normal(0, 0.15, G) * (rng.random(G) < 0.2)
    cw_mods = np.isin(mod, ["amino_sugar_chitin", "glucan_starch_sucrose"])
    named = np.array([n.upper() in CELL_WALL_SYNTH for n in names])
    if not named.any():  # synthetic panel: first 5 genes of each cell-wall module
        for m in ("amino_sugar_chitin", "glucan_starch_sucrose"):
            named[np.where(mod == m)[0][:5]] = True
    dc[cw_mods] = rng.normal(0.2, 0.1, cw_mods.sum())
    dc[named] = rng.normal(0.8, 0.2, named.sum())
    cwi = mod == "cell_wall_integrity"
    dc[cwi] = P.CWI_LOG2FC.value * rng.uniform(0.5, 1.5, cwi.sum())
    lrg1 = np.array([n.upper() == "LRG1" for n in names])
    dc[lrg1] = P.LRG1_LOG2FC.value
    return dict(
        base=base, dc=dc, module=mod,
        k_D=rng.normal(0, 1, G) * np.isin(mod, list(GROWTH_MODULES)),
        k_pH=rng.normal(0, 0.1, G) + 0.3 * cwi,
        k_N=np.where(mod == "nitrogen_glutamate", rng.normal(1.0, 0.3, G) * (rng.random(G) < 0.5), 0.0)
        + np.where(mod == "amino_acid", 0.3, 0.0),
        k_age=rng.normal(0, 0.1, G) * (rng.random(G) < 0.3),
    )


def wild_type_mean(design, eff, t_s):
    """Noise-free wild-type log2 abundance at sampling hours t_s, shape (n, S, G)."""
    D = design["D"][:, None, None]
    pH = design["pH"][:, t_s][..., None]
    ns = design["nsrc"][:, t_s][..., None]
    age = (t_s / 240.0)[None, :, None]
    return (eff["base"] + eff["k_D"] * (D - 0.175) / 0.025 * 0.15
            + eff["k_pH"] * (5.8 - pH) + eff["k_N"] * ns + eff["k_age"] * age)


def observe_proteome(design, sim, eff, rng, harsh=False, assay="base"):
    spec = ASSAYS[assay]
    n, T = design["pH"].shape
    every, lag = spec["every"], spec["lag"]
    t_s = np.arange(0, T - 1, every)
    G = len(eff["base"])
    a_w = wild_type_mean(design, eff, t_s)
    a_c = a_w + eff["dc"]
    f = sim["f"][:, t_s][..., None]
    x = np.log2((1 - f) * 2.0 ** a_w + f * 2.0 ** a_c)

    noise = spec["noise"] * (1.6 if harsh else 1.0)
    batch = np.arange(len(t_s)) // 4
    batch_gene = rng.normal(0, BATCH_GENE_SD, (n, batch.max() + 1, G))[:, batch]
    x = x + rng.normal(0, 0.3, (n, len(t_s), 1)) + batch_gene + rng.normal(0, noise, x.shape)

    q_low = 17.0 + (1.0 if harsh else 0.0)
    miss = rng.random(x.shape) < 1 / (1 + np.exp(-(q_low - x) / 0.7))
    x[miss] = np.nan
    x = x - np.nanmedian(x, axis=2, keepdims=True) + 20.0
    if spec["allele"]:
        x = np.concatenate([x, allele_assay(f, rng, harsh)], axis=2)
    return dict(prot=x.astype(np.float32), t_sample=t_s, t_avail=t_s + lag)


def allele_assay(f, rng, harsh=False):
    """Targeted LRG1 mutant-allele fraction, as log2(measured fraction + LOD); (n, S, 1).
    Multiplicative error plus an additive background at the limit of detection."""
    lod = P.ALLELE_ASSAY_LOD.value * (1.6 if harsh else 1.0)
    a = f * np.exp(rng.normal(0, P.ALLELE_ASSAY_CV.value, f.shape)) + rng.normal(0, lod, f.shape)
    return np.log2(np.clip(a, 0, 1) + lod)
