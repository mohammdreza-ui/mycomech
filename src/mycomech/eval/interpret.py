"""Interpretability checked against simulator ground truth.

1. Latent agreement: does the head's logit ell track the true C-fraction logit,
   and does s * g(u) track the true selection rate over the next week?
2. Control effects: learned log-effects w vs the simulator's true values.
3. Module occlusion: which proteome / flux modules the prediction relies on.
4. Cross-attention gate openings per layer.
"""
import copy

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .. import params as P
from ..data.dataset import PATCH, cutoff_token
from ..gem.tables import MODULES
from ..models.mycomech import Config, MycoMech
from ..paths import RESULTS
from ..sim.dynamics import logit
from ..train import predict


def load_model(tag, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(RESULTS / "runs" / f"{tag}.pt", map_location=device)
    model = MycoMech(Config(**ck["cfg"])).to(device)
    model.load_state_dict(ck["state"])
    return model.eval()


def true_control_weights():
    """Log-effects on s per unit of each control input (see params.py).
    pH: d ln g / d pH at pH 5.8; D input is (D - 0.175) / 0.025.
    osc is approximate: the simulator replaces the pH effect by a constant."""
    return dict(pH=P.PH_SLOPE.value, nsrc=float(np.log(P.N_SWITCH_FACTOR.value)),
                osc=float(np.log(P.OSC_FACTOR.value)), D=P.D_SLOPE.value * 0.025)


def latent_agreement(model, arrays, day=21):
    pred = predict(model, arrays)
    k = cutoff_token(day)
    t = (k + 1) * PATCH - 1
    f = arrays["latent"]["f"][:, t]
    emerged = f > 1e-4
    ell_true, ell_pred = logit(f), pred["ell"][:, k]
    g = model.control_rate(torch.as_tensor(arrays["ctrl_hourly"], device=next(model.parameters()).device))
    g = g.detach().cpu().numpy()
    week = slice(t + 1, min(t + 1 + 168, g.shape[1]))
    rate_pred = pred["s"][:, k] * g[:, week].mean(1)
    rate_true = arrays["latent"]["s_ctrl"][:, week].mean(1)
    return dict(
        n_emerged=int(emerged.sum()),
        ell_spearman=float(spearmanr(ell_pred[emerged], ell_true[emerged])[0]),
        rate_spearman=float(spearmanr(rate_pred, rate_true)[0]),
        rate_ratio_median=float(np.median(rate_pred / rate_true)),
        scatter=dict(ell_true=ell_true[emerged], ell_pred=ell_pred[emerged],
                     rate_true=rate_true, rate_pred=rate_pred))


def _auroc_at(model, arrays, k):
    p = predict(model, arrays)["p_logit"][:, k]
    return roc_auc_score(arrays["labels"]["violated"], p), p


def module_occlusion(model, arrays, day=21):
    """Hide one module at a time (as missing data) and measure the effect."""
    k = cutoff_token(day)
    base_auc, base_p = _auroc_at(model, arrays, k)
    rows = []
    W = arrays["prot_tok"].shape[-1] // 2
    for m, name in enumerate(MODULES):
        a = copy.copy(arrays)
        pt = arrays["prot_tok"].copy()
        pt[:, :, m, :W], pt[:, :, m, W:] = 0.0, 1.0
        a["prot_tok"] = pt
        auc, p = _auroc_at(model, a, k)
        rows.append(dict(view="proteome", module=name, d_auroc=auc - base_auc,
                         mean_abs_dlogit=float(np.abs(p - base_p).mean())))
    if "flux_tok" in arrays:
        fmods = MODULES[:-1] + ["global"]
        for m, name in enumerate(fmods):
            a = copy.copy(arrays)
            ft = arrays["flux_tok"].copy()
            ft[:, :, m] = 0.0
            a["flux_tok"] = ft
            auc, p = _auroc_at(model, a, k)
            rows.append(dict(view="flux", module=name, d_auroc=auc - base_auc,
                             mean_abs_dlogit=float(np.abs(p - base_p).mean())))
    return dict(base_auroc=float(base_auc), rows=sorted(rows, key=lambda r: -r["mean_abs_dlogit"]))


def gate_openings(model):
    """tanh(gate) per layer for the image and omics cross-attention."""
    out = []
    for blk in getattr(model, "blocks", []):
        if len(blk.gates) == 2:
            out.append(dict(images=float(torch.tanh(blk.gates[0].detach())), omics=float(torch.tanh(blk.gates[1].detach()))))
    return out
