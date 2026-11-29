"""Fit and predict for the neural models (MycoMech and its variants)."""
import copy
import time

import numpy as np
import torch

from .data.dataset import CUTOFF_DAYS, cutoff_token
from .models.losses import loss_terms
from .models.mycomech import MycoMech

SHARED = ("proc_t", "img_t", "omics_t")


def to_device(arrays, device):
    """Arrays dict -> tensors on device. Per-campaign arrays keep a leading N axis."""
    out = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()
           if isinstance(v, np.ndarray)}
    out["y"] = {k: torch.as_tensor(v, device=device) for k, v in arrays["labels"].items()}
    return out


def batch(data, idx):
    b = {k: (v if k in SHARED else v[idx]) for k, v in data.items() if k != "y"}
    return b, {k: v[idx] for k, v in data["y"].items()}


def param_groups(model, lr, fast_mult):
    """Global mechanistic parameters and cross-attention gates are few, scalar and
    shared by every campaign; at the base rate they barely move before early
    stopping, so they get a larger learning rate and no weight decay."""
    fast, slow = [], []
    for name, p in model.named_parameters():
        (fast if name in ("w_ctrl", "kappa") or ".gates." in name else slow).append(p)
    return [dict(params=slow, lr=lr), dict(params=fast, lr=lr * fast_mult, weight_decay=0.0)]


def fit(cfg, train, val, seed=0, epochs=200, lr=1e-3, batch_size=16, patience=25,
        consistency=True, device=None, log_every=0, fast_mult=20.0):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MycoMech(cfg).to(device)
    opt = torch.optim.AdamW(param_groups(model, lr, fast_mult), weight_decay=1e-2)
    tr, va = to_device(train, device), to_device(val, device)
    n = len(train["labels"]["Q"])
    cut = torch.tensor([cutoff_token(d) for d in CUTOFF_DAYS], device=device)
    best, best_state, wait, t0 = np.inf, None, 0, time.time()
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(n, device=device).split(batch_size):
            b, y = batch(tr, idx)
            loss, _ = loss_terms(model(b), y, consistency=consistency)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_loss = evaluate_loss(model, va, cut)
        if val_loss < best - 1e-4:
            best, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if log_every and ep % log_every == 0:
            print(f"  epoch {ep:3d} val {val_loss:.4f} best {best:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    return model, dict(epochs=ep + 1, best_val=best, seconds=time.time() - t0)


@torch.no_grad()
def evaluate_loss(model, data, cut):
    """Validation loss on the evaluation cut-off tokens only (no physics terms)."""
    model.eval()
    b, y = batch(data, torch.arange(len(data["y"]["Q"]), device=cut.device))
    out = {k: v[:, cut] for k, v in model(b).items() if v.dim() == 2}
    loss, _ = loss_terms(out, y, start_token=0, consistency=False)
    return float(loss)


@torch.no_grad()
def predict(model, arrays, drop=(), device=None):
    device = device or next(model.parameters()).device
    model.eval()
    data = to_device(arrays, device)
    b, _ = batch(data, torch.arange(len(arrays["labels"]["Q"]), device=device))
    return {k: v.cpu().numpy() for k, v in model(b, drop=drop).items() if v.dim() == 2}
