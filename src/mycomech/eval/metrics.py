"""Metrics at fixed cut-off days, bootstrap intervals over campaigns, and
alarm lead time at a fixed false-alarm rate."""
import numpy as np
from sklearn.metrics import roc_auc_score

from ..data.dataset import CUTOFF_DAYS, PATCH, cutoff_token


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def at_cutoff(pred, labels, day, idx=None):
    """pred: dict with (N, K) arrays p_logit, t_star, Q. Returns metric dict."""
    k = cutoff_token(day)
    idx = np.arange(len(labels["Q"])) if idx is None else idx
    v, tv, Q = labels["violated"][idx], labels["t_viol"][idx], labels["Q"][idx]
    p = _sigmoid(pred["p_logit"][idx, k])
    m = dict(n=len(idx))
    m["auroc"] = roc_auc_score(v, p) if 0 < v.mean() < 1 else np.nan
    m["brier"] = np.mean((p - v) ** 2)
    q = pred["Q"][idx, k]
    m["q_mae"] = np.mean(np.abs(q - Q))
    m["q_r2"] = 1 - np.sum((q - Q) ** 2) / np.sum((Q - Q.mean()) ** 2)
    pending = np.isfinite(tv) & (tv > day * 24)
    m["n_pending"] = int(pending.sum())
    m["tviol_mae_days"] = np.mean(np.abs(pred["t_star"][idx, k][pending] - tv[pending])) / 24 if pending.any() else np.nan
    return m


def evaluate(pred, labels, n_boot=0, seed=0):
    """Point estimates (and optional 95% bootstrap CIs) for every cut-off."""
    out = {}
    rng = np.random.default_rng(seed)
    n = len(labels["Q"])
    for day in CUTOFF_DAYS:
        m = at_cutoff(pred, labels, day)
        if n_boot:
            boots = [at_cutoff(pred, labels, day, rng.integers(0, n, n)) for _ in range(n_boot)]
            for key in ("auroc", "brier", "q_mae", "q_r2", "tviol_mae_days"):
                vals = np.array([b[key] for b in boots], float)
                m[key + "_ci"] = np.nanpercentile(vals, [2.5, 97.5]).tolist()
        out[f"day{day}"] = {k: (float(v) if np.isscalar(v) else v) for k, v in m.items()}
    return out


def alarm_threshold(p_logit, labels, far=0.10):
    """Threshold on P(violation) so that `far` of non-violating campaigns ever alarm."""
    ok = labels["violated"] == 0
    peak = _sigmoid(p_logit[ok]).max(axis=1)
    return float(np.quantile(peak, 1 - far)) if ok.any() else 0.5


def lead_time(p_logit, labels, threshold):
    """Detection rate and median warning time (days) before violation."""
    p = _sigmoid(p_logit)
    t_tok = (np.arange(p.shape[1]) + 1) * PATCH
    alarm = p >= threshold
    first = np.where(alarm.any(1), t_tok[alarm.argmax(1)], np.inf)
    v = labels["violated"] == 1
    tv = labels["t_viol"]
    detected = v & (first < tv)
    lead = (tv[detected] - first[detected]) / 24
    return dict(detection_rate=float(detected.sum() / max(v.sum(), 1)),
                median_lead_days=float(np.median(lead)) if detected.any() else 0.0,
                false_alarm_rate=float(np.isfinite(first[~v]).mean()) if (~v).any() else np.nan,
                threshold=threshold)
