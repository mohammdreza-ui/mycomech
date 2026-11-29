"""Campaign designs: dilution rate, pH programme and nitrogen-source switch.

Interventions are randomised here (unlike real plants), which is what lets the
counterfactual test in eval/ compare against a true intervention effect.
"""
import numpy as np

from .. import params as P

WORLD_SEED = 20261111  # split k uses default_rng(WORLD_SEED + 1 + k): design first, then latents

# Benchmark splits. Sizes are campaign counts.
SPLITS = {
    "train": dict(n=400, kind="id"),
    "val": dict(n=60, kind="id"),
    "test": dict(n=150, kind="id"),
    "ood_process": dict(n=80, kind="ood_process"),
    "ood_measure": dict(n=80, kind="id", harsh_measurement=True),
    "mis_two_lineage": dict(n=80, kind="id", variant="two_lineage"),
    "mis_freq_dep": dict(n=80, kind="id", variant="freq_dep"),
    "mis_periodic": dict(n=80, kind="id", variant="periodic"),
}


def sample_design(n, rng, kind="id", T=None):
    """Return dict of per-campaign scalars and hourly control arrays (n, T)."""
    T = T or P.HOURS.value
    lo, hi = P.DILUTION_RANGE.value
    plo, phi = P.PH_SETPOINT_RANGE.value
    if kind == "ood_process":
        # Outside the training ranges on both axes.
        D = rng.uniform(hi, hi + 0.03, n)
        ph0 = rng.uniform(plo - 0.4, plo, n)
    else:
        D = rng.uniform(lo, hi, n)
        ph0 = rng.uniform(plo, phi, n)
    s_in = rng.uniform(*P.S_IN_RANGE.value, n)

    t = np.arange(T)
    pH = np.repeat(ph0[:, None], T, axis=1)
    nsrc = np.zeros((n, T), dtype=np.int8)
    osc = np.zeros((n, T), dtype=bool)

    dlo, dhi = P.INTERVENTION_DAY_RANGE.value
    drop_day = np.full(n, np.nan)
    switch_day = np.full(n, np.nan)
    osc_day = np.full(n, np.nan)
    for i in range(n):
        u = rng.random()
        if u < P.P_OSCILLATION.value:
            osc_day[i] = rng.uniform(0, dlo)
            on = t >= osc_day[i] * 24
            phase = ((t - osc_day[i] * 24) // P.OSC_PERIOD.value).astype(int) % 2
            pH[i, on] = np.where(phase[on] == 0, 4.8, 6.6)
            osc[i, on] = True
        elif u < P.P_OSCILLATION.value + P.P_PH_DROP.value:
            drop_day[i] = rng.uniform(dlo, dhi)
            pH[i, t >= drop_day[i] * 24] = rng.uniform(*P.PH_DROP_RANGE.value)
        if rng.random() < P.P_N_SWITCH.value:
            switch_day[i] = rng.uniform(dlo, dhi)
            nsrc[i, t >= switch_day[i] * 24] = 1

    return dict(D=D, ph0=ph0, s_in=s_in, pH=pH, nsrc=nsrc, osc=osc,
                drop_day=drop_day, switch_day=switch_day, osc_day=osc_day)


def with_ph_drop(design, i, day, value):
    """Copy of campaign i's design with a pH drop at `day` (counterfactual)."""
    out = {k: (v[i:i + 1].copy() if isinstance(v, np.ndarray) else v) for k, v in design.items()}
    T = out["pH"].shape[1]
    t = np.arange(T)
    out["pH"][0, t >= day * 24] = value
    out["osc"][0, t >= day * 24] = False
    out["drop_day"][0] = day
    return out


def replay(name, scale=1.0):
    """Regenerate a split's design and latents exactly as scripts/01_simulate.py drew them."""
    from .dynamics import sample_latents
    k = list(SPLITS).index(name)
    spec = SPLITS[name]
    rng = np.random.default_rng(WORLD_SEED + 1 + k)
    n = max(8, int(round(spec["n"] * scale)))
    design = sample_design(n, rng, spec["kind"])
    lat = sample_latents(n, rng, variant=spec.get("variant", "base"))
    return design, lat, spec.get("variant", "base")
