"""Counterfactual test: "what if pH had been dropped to 4.5 on day 10?"

Truth: re-run the simulator for each test campaign with identical random draws
and the new pH programme. Model: change the *planned* controls after day 10 and
read the prediction made with data up to day 10. Only the mechanistic head can
respond, because it integrates the planned controls; a direct head's day-10
token cannot see the future plan, so its predicted effect is zero by design.

Caveat for the report: interventions are randomised in the simulator, so the
model can learn their effect; in plant data they are not, and confounding is
the main obstacle.
"""
import copy

import numpy as np

from ..data.dataset import cutoff_token
from ..sim import design as dz
from ..sim import dynamics as dy
from ..train import predict

T_END = 840.0


def eligible(raw_design, labels, day):
    """Violating campaigns with no oscillation and no pH drop before `day`."""
    drop = raw_design["drop_day"]
    return np.where((labels["violated"] == 1) & (labels["t_viol"] > (day + 2) * 24)
                    & np.isnan(raw_design["osc_day"]) & ~(drop <= day))[0]


def true_effect(split, idx, day, ph):
    design, lat, variant = dz.replay(split)
    base = dy.simulate(design, lat, variant)
    t_base, t_cf = [], []
    for i in idx:
        one = {k: v[i:i + 1] for k, v in lat.items()}
        cf = dy.simulate(dz.with_ph_drop(design, i, day, ph), one, variant)
        t_base.append(base["t_viol"][i])
        t_cf.append(cf["t_viol"][0] if cf["violated"][0] else np.inf)
    return np.array(t_base), np.array(t_cf), design


def predicted_effect(model, arrays, idx, day, ph):
    k = cutoff_token(day)
    sub = {key: (v[idx] if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == len(arrays["labels"]["Q"])
                 and key not in ("proc_t", "img_t", "omics_t") else v) for key, v in arrays.items()}
    sub["labels"] = {key: v[idx] for key, v in arrays["labels"].items()}
    cf = copy.copy(sub)
    ch = sub["ctrl_hourly"].copy()
    ch[:, day * 24:, 0] = ph - 5.8
    ch[:, day * 24:, 2] = 0.0
    cf["ctrl_hourly"] = ch
    pb, pc = predict(model, sub), predict(model, cf)
    return pb["t_star"][:, k], pc["t_star"][:, k], pb["p_logit"][:, k], pc["p_logit"][:, k]


def run(model, arrays, split="test", day=10, ph=4.5):
    raw_design, _, _ = dz.replay(split)
    idx = eligible(raw_design, arrays["labels"], day)
    t_base, t_cf, _ = true_effect(split, idx, day, ph)
    pb, pc, lb, lc = predicted_effect(model, arrays, idx, day, ph)
    true_delta = (np.minimum(t_cf, T_END) - t_base) / 24
    pred_delta = (np.minimum(pc, T_END) - np.minimum(pb, T_END)) / 24
    censored = ~np.isfinite(t_cf)
    from scipy.stats import spearmanr
    return dict(
        n=int(len(idx)), n_prevented=int(censored.sum()),
        true_delta_days=true_delta, pred_delta_days=pred_delta, censored=censored,
        spearman=float(spearmanr(true_delta, pred_delta)[0]) if len(idx) > 2 and pred_delta.std() > 0 else np.nan,
        mae_days_uncensored=float(np.mean(np.abs(true_delta - pred_delta)[~censored])) if (~censored).any() else np.nan,
        mean_true=float(true_delta.mean()), mean_pred=float(pred_delta.mean()),
        dprob_mean=float(np.mean(1 / (1 + np.exp(-lc)) - 1 / (1 + np.exp(-lb)))))
