"""How early can a proteomics assay see the C-variant at all?

An oracle that knows the exact C-variant signature (dc) and the exact
wild-type baseline for each sample's conditions scores every sample with a
matched filter. Nothing is learned, so this bounds what any model can extract
from one sample. Two views:

1. Analytic: the smallest C fraction f at which the matched filter reaches
   z = 2 against measurement noise (per-sample offsets are removed by median
   normalisation, so only gene-level noise remains).
2. Empirical, on simulated samples: AUROC of the oracle score for samples at a
   given f against samples without C, and how many days before violation the
   first alarm arrives (data availability included).
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from .. import params as P
from ..sim.observe_proteome import ALLELE_NAME, ASSAYS, BATCH_GENE_SD, wild_type_mean

F_BINS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
CLEAN_F = 1e-4


def signature_snr(f, dc, sigma):
    """Matched-filter z-score of one sample with C fraction f."""
    shift = np.log2(1 - f + f * 2.0 ** dc)
    return np.sqrt(np.sum((shift / sigma) ** 2))


def analytic_limit(dc, assay="base", z=2.0):
    """Smallest f with signature_snr >= z (proteome only, or the allele channel)."""
    spec = ASSAYS[assay]
    if spec["allele"]:
        return z * P.ALLELE_ASSAY_LOD.value
    sigma = np.hypot(spec["noise"], BATCH_GENE_SD)
    grid = np.logspace(-5, 0, 2001)
    snr = np.array([signature_snr(f, dc, sigma) for f in grid])
    return float(grid[np.argmax(snr >= z)]) if (snr >= z).any() else float("nan")


def oracle_scores(raw, eff, assay="base"):
    """Matched-filter score per sample, shape (n, S)."""
    x = raw["prot"].astype(np.float64)
    if ASSAYS[assay]["allele"]:
        return x[..., -1]                       # the allele channel is already the best statistic
    design = dict(D=raw["design_D"], pH=raw["design_pH"], nsrc=raw["design_nsrc"])
    a_w = wild_type_mean(design, eff, raw["prot_t"])
    a_w = a_w - np.median(a_w, axis=2, keepdims=True) + 20.0
    w = (2.0 ** eff["dc"] - 1) / np.log(2)      # small-f linearisation of the shift
    r = x[..., :len(w)] - a_w
    r = r - np.nanmedian(r, axis=-1, keepdims=True)   # missing-not-at-random shifts the median
    ok = np.isfinite(r)
    return np.where(ok, r, 0.0) @ w / np.sqrt((ok * w ** 2).sum(-1).clip(1e-9))


def empirical(raw, eff, assay="base", fpr=0.01):
    s = oracle_scores(raw, eff, assay)
    f = raw["sim_f"][:, raw["prot_t"]]
    clean = f < CLEAN_F
    auroc = {}
    for lo, hi in zip(F_BINS[:-1], F_BINS[1:]):
        pos = (f >= lo) & (f < hi)
        if pos.sum() >= 10:
            y = np.r_[np.zeros(clean.sum()), np.ones(pos.sum())]
            auroc[f"{lo:g}-{hi:g}"] = float(roc_auc_score(y, np.r_[s[clean], s[pos]]))
    thr = np.quantile(s[clean], 1 - fpr)
    viol = raw["sim_violated"].astype(bool)
    t_av = raw["prot_avail"].astype(float)
    leads = []
    for i in np.where(viol)[0]:
        hit = np.where(s[i] > thr)[0]
        leads.append((raw["sim_t_viol"][i] - t_av[hit[0]]) / 24 if len(hit) else -np.inf)
    leads = np.array(leads)
    return dict(auroc_by_f=auroc, per_sample_fpr=fpr,
                median_lead_days=float(np.median(leads)),
                detected_7d_before=float((leads >= 7).mean()),
                detected_before=float((leads > 0).mean()))


def assay_table(raws, eff):
    """raws: {assay: raw test split}. Returns {assay: analytic + empirical numbers}."""
    out = {}
    for assay, raw in raws.items():
        out[assay] = dict(f_min_z2=analytic_limit(eff["dc"], assay), **empirical(raw, eff, assay),
                          spec={k: v for k, v in ASSAYS[assay].items()})
    return out


__all__ = ["analytic_limit", "oracle_scores", "empirical", "assay_table", "ALLELE_NAME"]
