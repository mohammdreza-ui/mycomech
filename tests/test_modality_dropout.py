"""Modality dropout must hide a modality exactly as a missing modality at test time."""
import numpy as np
import torch

from mycomech.models.mycomech import MycoMech, make_config
from test_causal_mask import fake_arrays


def test_full_dropout_equals_test_time_drop():
    rng = np.random.default_rng(0)
    a = fake_arrays(rng)
    torch.manual_seed(0)
    cfg = make_config({k: v.numpy() for k, v in a.items()}, dropout=0.0, modality_dropout=1.0)
    model = MycoMech(cfg)
    with torch.no_grad():
        for blk in model.blocks:
            for g in blk.gates:
                g.fill_(1.0)
        model.train()
        dropped = model(a)
        model.eval()
        ref = model(a, drop=("images", "proteome", "flux"))
        full = model(a)
    for key in ("p_logit", "t_star", "Q"):
        assert torch.allclose(dropped[key], ref[key], atol=1e-5), key
    assert not torch.allclose(full["p_logit"], ref["p_logit"])


def test_no_dropout_in_eval():
    rng = np.random.default_rng(1)
    a = fake_arrays(rng)
    cfg = make_config({k: v.numpy() for k, v in a.items()}, modality_dropout=1.0)
    model = MycoMech(cfg).eval()
    with torch.no_grad():
        assert torch.equal(model(a)["p_logit"], model(a)["p_logit"])
