"""Predictions at a cut-off must not depend on anything not yet available."""
import numpy as np
import pytest
import torch

from mycomech.data.dataset import cutoff_token
from mycomech.models.mycomech import MycoMech, make_config


def fake_arrays(rng, n=3):
    a = dict(
        proc=rng.normal(size=(n, 140, 22)), ctrl=rng.normal(size=(n, 140, 4)) * 0.1,
        ctrl_hourly=rng.normal(size=(n, 840, 4)) * 0.1, proc_t=(np.arange(140) + 1) * 6.0,
        prot_tok=rng.normal(size=(n, 12, 12, 34)), prot_flat=rng.normal(size=(n, 12, 366)),
        omics_t=np.arange(0, 840, 72)[:12] + 48.0, flux_tok=rng.normal(size=(n, 12, 12, 8)),
        flux_flat=rng.normal(size=(n, 12, 68)), img=rng.normal(size=(n, 70, 17)),
        img_t=np.arange(6, 840, 12).astype(float))
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in a.items()}


def perturb_future(a, day, rng):
    b = {k: v.clone() for k, v in a.items()}
    t = day * 24
    k = cutoff_token(day)
    b["proc"][:, k + 1:] = torch.tensor(rng.normal(size=b["proc"][:, k + 1:].shape), dtype=torch.float32)
    late_img = a["img_t"] > t
    b["img"][:, late_img] += 5.0
    late_omics = a["omics_t"] > t
    for key in ("prot_tok", "prot_flat", "flux_tok", "flux_flat"):
        b[key][:, late_omics] += 5.0
    return b


@pytest.mark.parametrize("backbone,head", [("transformer", "mech"), ("transformer", "direct"),
                                           ("early", "direct"), ("gru", "direct")])
@pytest.mark.parametrize("day", [7, 14, 21])
def test_no_future_leakage(backbone, head, day):
    rng = np.random.default_rng(0)
    a = fake_arrays(rng)
    np_view = {k: v.numpy() for k, v in a.items()}
    torch.manual_seed(0)
    model = MycoMech(make_config(np_view, backbone=backbone, head=head)).eval()
    with torch.no_grad():
        for blk in getattr(model, "blocks", []):
            for g in blk.gates:
                g.fill_(1.0)                     # open the cross-attention gates
        base = model(a)
        pert = model(perturb_future(a, day, rng))
    k = cutoff_token(day)
    for key in ("p_logit", "t_star", "Q"):
        assert torch.allclose(base[key][:, k], pert[key][:, k], atol=1e-5), key
    # Sanity: the perturbation does change later predictions.
    assert not torch.allclose(base["p_logit"][:, -1], pert["p_logit"][:, -1])
