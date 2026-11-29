"""Training losses. Only campaign-level labels are used (violation, violation
time with censoring at day 35, final quality). The physics terms need no labels."""
import torch
from torch.nn import functional as F

T_END = 840.0
WEIGHTS = dict(bce=1.0, time=0.3, q=0.5, consistency=0.1, smooth=0.1)


def loss_terms(out, y, start_token=8, consistency=True):
    """out: model outputs (B, K); y: labels (B,). Tokens before day 2 are skipped."""
    sl = slice(start_token, None)
    p, ts, Q = out["p_logit"][:, sl], out["t_star"][:, sl], out["Q"][:, sl]
    v = y["violated"][:, None].expand_as(p)
    terms = dict(bce=F.binary_cross_entropy_with_logits(p, v))

    tv = y["t_viol"][:, None].expand_as(ts)
    viol = torch.isfinite(tv)
    err = torch.where(viol, (ts - torch.where(viol, tv, ts)) / 24, F.relu(T_END - ts) / 24)
    terms["time"] = F.huber_loss(err, torch.zeros_like(err), delta=2.0)
    terms["q"] = F.mse_loss(Q / 20, y["Q"][:, None].expand_as(Q) / 20)

    if "ell" in out and consistency:
        ell, s, Gk = out["ell"], out["s"], out["Gk"]
        pred_next = ell[:, :-1] + s[:, :-1] * (Gk[:, 1:] - Gk[:, :-1])
        terms["consistency"] = ((ell[:, 1:] - pred_next) ** 2).mean()
        terms["smooth"] = ((torch.log(s[:, 1:]) - torch.log(s[:, :-1])) ** 2).mean()
    total = sum(WEIGHTS[k] * v for k, v in terms.items())
    return total, {k: float(v.detach()) for k, v in terms.items()}
