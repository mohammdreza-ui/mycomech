"""Campaign tensors for the models, with time-of-availability for every token.

Process data become 6-hour patches (140 tokens over 35 days). Images, proteome
module tokens and flux module tokens each carry the hour at which they become
available (proteomics: sampling + 48 h). All normalisation statistics come from
the training campaigns passed to `Normalizer.fit` and nothing else.

Proteome residuals: by default each protein is expressed as observed minus
expected given the known process conditions (pH, N source, D, culture age).
The expectation is a per-protein linear model fitted on training samples from
the first 14 days, a reference ("Phase I") window in which C-variants are still
rare. This removes, for example, the low-pH stress response that mimics the
C-variant signature.

Hidden simulator quantities (f, logit, s) are kept under `latent` and are only
used for interpretability checks, never as model input.
"""
import json
import warnings
from dataclasses import dataclass

import numpy as np

from .. import params as P
from ..gem.tables import MODULES, load_rates
from ..paths import GENE_PANEL, SIM

EVAL_SPLITS = ["test", "ood_process", "ood_measure", "mis_two_lineage", "mis_freq_dep", "mis_periodic"]
PATCH = 6
CUTOFF_DAYS = (7, 14, 21, 28)
PROC_CHANNELS = 8
GEM_RESIDUALS = ["log_OUR_resid", "log_CER_resid", "RQ_obs"]
REF_WINDOW_H = 14 * 24


def cutoff_token(day):
    """Index of the last process token fully observed by `day`."""
    return day * 24 // PATCH - 1


def load_raw(name, quick=False, assay="base"):
    """One split. A non-base assay (scripts/03b_assays.py) replaces the proteome
    and drops the fluxes, which were computed from the base proteome."""
    sim_dir = SIM / ("quick" if quick else "full")
    raw = dict(np.load(sim_dir / f"{name}.npz"))
    raw["panel"] = json.loads((sim_dir / "panel.json").read_text())
    if assay != "base":
        pr = np.load(sim_dir / f"{name}_prot-{assay}.npz")
        raw.update(prot=pr["prot"], prot_t=pr["prot_t"], prot_avail=pr["prot_avail"])
        raw["panel"] = raw["panel"] + [dict(name=str(n), module=str(m)) for n, m in zip(pr["extra_names"], pr["extra_modules"])]
    flux_path = sim_dir / f"{name}_flux.npz"
    if flux_path.exists() and assay == "base":
        fl = np.load(flux_path)
        raw["flux"], raw["flux_names"] = fl["flux"], fl["names"]
    emb_path = sim_dir / f"{name}_imgemb.npz"
    if emb_path.exists():
        raw["img_emb"] = np.load(emb_path)["emb"]
    return raw


def subset(raw, idx):
    n = len(raw["sim_Q"])
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == n else v) for k, v in raw.items()}


def proteome_conditions(raw):
    """Known conditions at each proteomics sample, shape (n, S, 5)."""
    t = raw["prot_t"]
    n, S = len(raw["design_D"]), len(t)
    return np.stack([np.ones((n, S)), P.PH_REF.value - raw["design_pH"][:, t],
                     raw["design_nsrc"][:, t].astype(float),
                     np.repeat((raw["design_D"][:, None] - 0.175) / 0.025, S, axis=1),
                     np.broadcast_to(t / 240.0, (n, S))], axis=-1)


def fit_proteome_reference(raw):
    """Per-protein least squares of abundance on conditions, reference window only.
    Returns (coefficients (5, G), residual sd (G,))."""
    X, Y = proteome_conditions(raw), raw["prot"].astype(np.float64)
    ref = raw["prot_t"] < REF_WINDOW_H
    X, Y = X[:, ref].reshape(-1, X.shape[-1]), Y[:, ref].reshape(-1, Y.shape[-1])
    beta, rsd = np.zeros((X.shape[1], Y.shape[1])), np.ones(Y.shape[1])
    for g in range(Y.shape[1]):
        ok = np.isfinite(Y[:, g])
        if ok.sum() > 2 * X.shape[1]:
            beta[:, g] = np.linalg.lstsq(X[ok], Y[ok, g], rcond=None)[0]
            rsd[g] = np.std(Y[ok, g] - X[ok] @ beta[:, g]) + 1e-3
        else:  # mostly missing protein: centre only
            beta[0, g] = np.nanmean(Y[:, g]) if ok.any() else 0.0
    return beta, rsd


def hourly_channels(raw):
    """8 sensor channels + 3 GEM-informed residual channels, shape (N, T, 11)."""
    proc = raw["process"].astype(np.float64)
    r = load_rates()(raw["design_D"])
    probe, our, cer = proc[..., 0], proc[..., 1], proc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.stack([np.log(our / (probe * r["qO2_w"][:, None])),
                        np.log(cer / (probe * r["qCO2_w"][:, None])),
                        cer / our], axis=-1)
    res[~np.isfinite(res)] = np.nan
    return np.concatenate([proc, res], axis=-1)


@dataclass
class Normalizer:
    ch_mean: np.ndarray
    ch_std: np.ndarray
    gene_mean: np.ndarray
    gene_std: np.ndarray
    flux_mean: np.ndarray
    flux_std: np.ndarray
    img_mean: np.ndarray
    img_std: np.ndarray
    prot_beta: np.ndarray = None     # None: plain z-scores of the raw proteome
    prot_rsd: np.ndarray = None

    @classmethod
    def fit(cls, raw, residual_proteome=True):
        h = hourly_channels(raw)
        ch_mean, ch_std = np.nanmean(h, axis=(0, 1)), np.nanstd(h, axis=(0, 1)) + 1e-6
        g = raw["prot"]
        gene_mean, gene_std = np.nanmean(g, axis=(0, 1)), np.nanstd(g, axis=(0, 1)) + 1e-3
        beta, rsd = fit_proteome_reference(raw) if residual_proteome else (None, None)
        fx = raw.get("flux", np.zeros((1, 1, 1)))
        flux_mean, flux_std = fx.mean(axis=(0, 1)), fx.std(axis=(0, 1))
        flux_std = np.where(flux_std < 1e-4, np.inf, flux_std)  # constant features -> 0
        em = raw.get("img_emb", np.zeros((1, 1, 1)))
        return cls(ch_mean, ch_std, gene_mean, gene_std, flux_mean, flux_std,
                   em.mean(axis=(0, 1)), em.std(axis=(0, 1)) + 1e-6, beta, rsd)

    def proteome(self, raw):
        if self.prot_beta is None:
            return (raw["prot"] - self.gene_mean) / self.gene_std
        return (raw["prot"] - proteome_conditions(raw) @ self.prot_beta) / self.prot_rsd


def _module_index(names_by_module, order):
    width = max(len(v) for v in names_by_module.values())
    idx = -np.ones((len(order), width), int)
    for m, items in names_by_module.items():
        idx[order.index(m), :len(items)] = items
    return idx


def build(raw, norm, gem_residual=True):
    """Model-ready arrays for one split (all float32)."""
    n, T = raw["design_pH"].shape
    K = T // PATCH

    # --- process patches -------------------------------------------------
    h = (hourly_channels(raw) - norm.ch_mean) / norm.ch_std
    if not gem_residual:
        h = h[..., :PROC_CHANNELS]
    hp = h.reshape(n, K, PATCH, -1)
    miss = np.isnan(hp).mean(axis=2)
    with warnings.catch_warnings():               # all-missing patches -> 0
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nan_to_num(np.nanmean(hp, axis=2))
    ctrl_h = np.stack([raw["design_pH"] - P.PH_REF.value, raw["design_nsrc"].astype(float),
                       raw["design_osc"].astype(float),
                       np.repeat((raw["design_D"][:, None] - 0.175) / 0.025, T, axis=1)], axis=-1)
    ctrl = ctrl_h.reshape(n, K, PATCH, 4).mean(axis=2)
    proc_t = (np.arange(K) + 1) * PATCH  # hour at which each patch is complete

    # --- proteome module tokens -----------------------------------------
    panel = raw["panel"]
    by_mod = {m: [i for i, g in enumerate(panel) if g["module"] == m] for m in MODULES}
    pidx = _module_index(by_mod, MODULES)
    z = norm.proteome(raw)
    pm = np.isnan(z)
    z = np.nan_to_num(z)
    pad = pidx < 0
    pv = np.where(pad, 0.0, z[..., np.maximum(pidx, 0)])          # (n, S, M, W)
    pmiss = np.where(pad, 1.0, pm[..., np.maximum(pidx, 0)])
    prot_tok = np.concatenate([pv, pmiss], axis=-1)
    prot_flat = np.concatenate([z, pm.astype(float)], axis=-1)       # (n, S, 2G)

    # --- flux module tokens (+1 global token for predicted rates) --------
    out = dict(proc=np.concatenate([mean, miss], -1), ctrl=ctrl, ctrl_hourly=ctrl_h,
               proc_t=proc_t, prot_tok=prot_tok, prot_flat=prot_flat,
               omics_t=raw["prot_avail"].astype(float))
    if "flux" in raw:
        names = [str(s) for s in raw["flux_names"]]
        rx_mod = {r["reaction"]: r["module"] for r in json.loads(GENE_PANEL.read_text())["flux_reactions"]}
        fmods = MODULES[:-1] + ["global"]
        by_fmod = {m: [j for j, s in enumerate(names) if rx_mod.get(s, "global") == m] for m in fmods}
        fidx = _module_index(by_fmod, fmods)
        fz = (raw["flux"] - norm.flux_mean) / norm.flux_std
        out["flux_tok"] = np.where(fidx < 0, 0.0, fz[..., np.maximum(fidx, 0)])
        out["flux_flat"] = fz
    if "img_emb" in raw:
        out["img"] = (raw["img_emb"] - norm.img_mean) / norm.img_std
        out["img_t"] = raw["image_t"].astype(float)

    out = {k: v.astype(np.float32) for k, v in out.items()}
    out["labels"] = dict(violated=raw["sim_violated"].astype(np.float32),
                         t_viol=np.nan_to_num(raw["sim_t_viol"], nan=np.inf).astype(np.float32),
                         Q=raw["sim_Q"].astype(np.float32))
    out["latent"] = dict(f=raw["sim_f"], ell=raw["sim_ell"], s=raw["sim_s"], s_ctrl=raw["sim_s_ctrl"])
    return out


def training_order(n_pool=400, seed=0):
    """Fixed permutation of the training pool; subsets are prefixes, so
    the 24-campaign set is inside the 48-campaign set, and so on."""
    return np.random.default_rng(seed).permutation(n_pool)


IMAGE_ANNOTATION_CAMPAIGNS = 48  # campaigns whose images carry object-count labels


def experiment_arrays(n_train, quick=False, gem_residual=True, splits=EVAL_SPLITS,
                      residual_proteome=True, assay="base"):
    """Train subset (first n_train of the fixed order), val and evaluation splits,
    all normalised with statistics of the train subset only."""
    raw_tr = load_raw("train", quick, assay)
    idx = training_order(len(raw_tr["sim_Q"]))[:min(n_train, len(raw_tr["sim_Q"]))]
    raw_tr = subset(raw_tr, idx)
    norm = Normalizer.fit(raw_tr, residual_proteome=residual_proteome)
    def b(raw):
        return build(raw, norm, gem_residual=gem_residual)
    return (b(raw_tr), b(load_raw("val", quick, assay)),
            {s: b(load_raw(s, quick, assay)) for s in splits})
