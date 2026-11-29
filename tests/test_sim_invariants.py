import numpy as np
import pytest

from mycomech import params as P
from mycomech.gem.tables import load_panel
from mycomech.sim import design as dz
from mycomech.sim import dynamics as dy
from mycomech.sim.observe_process import observe_process
from mycomech.sim.observe_proteome import observe_proteome, panel_effects


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(0)
    design = dz.sample_design(60, rng)
    lat = dy.sample_latents(60, rng)
    return design, lat, dy.simulate(design, lat)


@pytest.mark.parametrize("variant", dy.VARIANTS)
def test_fraction_and_biomass_valid(variant):
    rng = np.random.default_rng(1)
    design = dz.sample_design(30, rng)
    sim = dy.simulate(design, dy.sample_latents(30, rng, variant=variant), variant)
    assert np.all((sim["f"] >= 0) & (sim["f"] <= 1))
    assert np.all(sim["X"] > 0)
    assert np.all((sim["Q"] >= 0) & (sim["Q"] <= 100))


def test_fraction_zero_before_emergence(world):
    _, lat, sim = world
    t = np.arange(sim["f"].shape[1])
    before = t[None, :] < lat["tau"][:, None]
    assert np.all(sim["f"][before] == 0)


def test_labels_consistent(world):
    _, _, sim = world
    th = P.VIOLATION_THRESHOLD.value
    for i in range(len(sim["Q"])):
        if sim["violated"][i]:
            k = int(sim["t_viol"][i])
            assert sim["f"][i, k] >= th and (k == 0 or sim["f"][i, k - 1] < th)
        else:
            assert np.isnan(sim["t_viol"][i]) and sim["f"][i].max() < th


def test_low_ph_slows_selection():
    g = dy.selection_factor(np.array([4.5, 5.8, 6.2]), 0.175, np.zeros(3), np.zeros(3, bool))
    assert g[0] < g[1] < g[2]
    assert g[0] / g[1] == pytest.approx(1 - P.PH_SLOPE.value * 1.3)


def test_ph_drop_counterfactual_delays_violation(world):
    design, lat, sim = world
    i = int(np.nanargmin(np.where(sim["violated"], sim["t_viol"], np.nan)))
    one = {k: v[i:i + 1] for k, v in lat.items()}
    base = dy.simulate({k: v[i:i + 1] for k, v in design.items()}, one)
    cf = dy.simulate(dz.with_ph_drop(design, i, 3.0, 4.5), one)
    assert np.all(cf["f"] <= base["f"] + 1e-12)


def test_process_and_proteome_shapes(world):
    design, _, sim = world
    rng = np.random.default_rng(2)
    proc = observe_process(design, sim, rng)
    assert proc.shape == (60, P.HOURS.value, 8)
    assert 0 < np.isnan(proc).mean() < 0.1
    panel = load_panel()
    prot = observe_proteome(design, sim, panel_effects(panel, rng), rng)
    assert prot["prot"].shape == (60, 12, len(panel))
    assert np.all(prot["t_avail"] == prot["t_sample"] + P.PROTEOME_LAG.value)


def test_proteome_carries_c_signal(world):
    """LRG1 drops as the C fraction rises (the signal exists, if faint)."""
    design, _, sim = world
    rng = np.random.default_rng(3)
    panel = load_panel()
    prot = observe_proteome(design, sim, panel_effects(panel, rng), rng)
    j = [g["name"] for g in panel].index("LRG1")
    f = sim["f"][:, prot["t_sample"]].ravel()
    x = prot["prot"][..., j].ravel()
    ok = np.isfinite(x)
    assert np.corrcoef(f[ok], x[ok])[0, 1] < -0.3


@pytest.mark.parametrize("assay", ["daily", "lrg1_assay"])
def test_assay_designs(world, assay):
    design, _, sim = world
    rng = np.random.default_rng(4)
    panel = load_panel()
    prot = observe_proteome(design, sim, panel_effects(panel, rng), rng, assay=assay)
    if assay == "daily":
        assert prot["prot"].shape[1] == 35 and np.all(prot["t_avail"] - prot["t_sample"] == 24)
    else:
        allele = prot["prot"][..., -1]
        f = sim["f"][:, prot["t_sample"]]
        assert prot["prot"].shape[2] == len(panel) + 1
        assert np.nanmean(allele[f > 0.01]) > np.nanmean(allele[f == 0]) + 2


def test_detection_limit_bulk_vs_allele():
    from mycomech.eval.detection import analytic_limit
    dc = np.r_[np.full(10, 1.0), -3.0, np.zeros(100)]
    bulk, allele = analytic_limit(dc, "base"), analytic_limit(dc, "lrg1_assay")
    assert allele < 0.01 < bulk < 0.5
    assert analytic_limit(dc, "low_noise") < bulk
