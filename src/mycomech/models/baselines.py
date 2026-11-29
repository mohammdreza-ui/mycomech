"""Non-neural baselines. Each is trained separately per cut-off day on features
built only from data available by that day, and returns predictions in the
same (N, K) format as the neural models (filled at the cut-off tokens)."""
import lightgbm as lgb
import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..data.dataset import CUTOFF_DAYS, cutoff_token


def control_features(a):
    """Planned control programme (known in advance in a real plant)."""
    c = a["ctrl_hourly"]                       # (N, T, 4): pH-5.8, nsrc, osc, D(z)
    first_low = np.where((c[..., 0] < -0.75).any(1), (c[..., 0] < -0.75).argmax(1), 2000)
    first_n = np.where((c[..., 1] > 0).any(1), (c[..., 1] > 0).argmax(1), 2000)
    return np.column_stack([c[:, 0, 3], c[:, 0, 0], c[..., 0].mean(1), c[..., 0].min(1),
                            c[..., 1].mean(1), c[..., 2].mean(1), first_low, first_n])


def handcrafted_features(a, day):
    k = cutoff_token(day)
    proc = a["proc"]
    last = proc[:, k - 3:k + 1].mean(1)
    prev = proc[:, max(k - 15, 0):k - 11].mean(1)
    views = dict(controls=control_features(a), process=np.column_stack([last, last - prev]))
    t = day * 24
    if "img" in a:
        j = np.searchsorted(a["img_t"], t, side="right")
        views["images"] = a["img"][:, max(j - 2, 0):j].mean(1)
    s = np.searchsorted(a["omics_t"], t, side="right") - 1
    if s >= 0:
        W = a["prot_tok"].shape[-1] // 2
        vals, miss = a["prot_tok"][:, s, :, :W], a["prot_tok"][:, s, :, W:]
        views["proteome"] = (vals * (1 - miss)).sum(-1) / np.maximum((1 - miss).sum(-1), 1)
        if "flux_flat" in a:
            views["flux"] = a["flux_flat"][:, s]
    else:
        views["proteome"] = np.zeros((len(proc), a["prot_tok"].shape[2]))
        if "flux_flat" in a:
            views["flux"] = np.zeros((len(proc), a["flux_flat"].shape[-1]))
    return views


def _empty(n, K):
    return dict(p_logit=np.zeros((n, K)), t_star=np.full((n, K), 840.0), Q=np.zeros((n, K)))


def fit_predict(kind, train, evals, seed=0):
    """kind: constant | lgbm_controls | lgbm | mlp. Returns list of prediction dicts."""
    y = train["labels"]
    K = train["proc"].shape[1]
    preds = [_empty(len(e["labels"]["Q"]), K) for e in evals]
    for day in CUTOFF_DAYS:
        k = cutoff_token(day)
        pending = np.isfinite(y["t_viol"]) & (y["t_viol"] > day * 24)
        if kind == "constant":
            p = np.clip(y["violated"].mean(), 1e-3, 1 - 1e-3)
            tv = np.median(y["t_viol"][pending]) if pending.any() else 840.0
            for pr in preds:
                pr["p_logit"][:, k] = np.log(p / (1 - p))
                pr["Q"][:, k] = y["Q"].mean()
                pr["t_star"][:, k] = tv
            continue
        def feats(a):
            v = handcrafted_features(a, day)
            return v["controls"] if kind == "lgbm_controls" else np.column_stack(list(v.values()))
        X = feats(train)
        Xe = [feats(e) for e in evals]
        if kind == "mlp":
            sc = StandardScaler().fit(X)
            X, Xe = sc.transform(X), [sc.transform(x) for x in Xe]
            clf = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=2000, random_state=seed)
            reg = lambda: MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=2000, random_state=seed)  # noqa: E731
        else:
            clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=8,
                                     min_child_samples=5, random_state=seed, verbose=-1)
            reg = lambda: lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=8,  # noqa: E731
                                            min_child_samples=5, random_state=seed, verbose=-1)
        clf.fit(X, y["violated"])
        rq = reg().fit(X, y["Q"])
        rt = reg().fit(X[pending], y["t_viol"][pending]) if pending.sum() >= 5 else None
        for pr, x in zip(preds, Xe):
            p = np.clip(clf.predict_proba(x)[:, 1], 1e-4, 1 - 1e-4)
            pr["p_logit"][:, k] = np.log(p / (1 - p))
            pr["Q"][:, k] = rq.predict(x)
            pr["t_star"][:, k] = rt.predict(x) if rt is not None else 840.0
    return preds
