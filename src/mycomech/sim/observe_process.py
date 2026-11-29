"""Hourly process sensors with realistic nuisances.

O2 and CO2 rates of each strain come from the GEM table, so the C-variant
leaves a small mechanistic footprint in OUR/CER/RQ. Hyper-branched mycelium is
assumed to lower broth viscosity.
"""
import numpy as np

from ..gem.tables import load_rates

CHANNELS = ["biomass_probe", "OUR", "CER", "DO", "pH", "base_rate", "temperature", "viscosity"]


def observe_process(design, sim, rng, harsh=False):
    n, T = design["pH"].shape
    f, X = sim["f"], sim["X"]
    r = load_rates()(design["D"])
    qo2 = (1 - f) * r["qO2_w"][:, None] + f * r["qO2_c"][:, None]
    qco2 = (1 - f) * r["qCO2_w"][:, None] + f * r["qCO2_c"][:, None]
    our, cer = qo2 * X, qco2 * X
    visc = 0.05 * X ** 1.5 * (1 - 0.5 * f)
    do = np.clip(95 - 0.8 * our * (visc / 1.58) ** 0.3, 5, 100)
    base = 0.6 * design["D"][:, None] * X * np.where(design["nsrc"] == 1, 0.3, 1.0)
    temp = 30 + _walk(rng, n, T, 0.02)
    probe = X * (1 + 0.1 * f)

    obs = np.stack([probe, our, cer, do, design["pH"].astype(float), base, temp, visc], axis=-1)
    k = 2.0 if harsh else 1.0
    gain = rng.lognormal(0, 0.03 * k, (n, 1, 8))
    gain[..., [4, 6]] = 1.0
    obs = obs * gain
    days = np.arange(T)[None, :] / 24
    obs[..., 0] *= 1 + rng.normal(0, 0.004 * k, (n, 1)) * days      # probe fouling drift
    obs[..., 3] += rng.normal(0, 0.15 * k, (n, 1)) * days            # DO membrane drift
    obs[..., 4] += rng.normal(0, 0.05, (n, 1))                       # pH probe offset
    rel = np.array([0.02, 0.02, 0.02, 0.0, 0.0, 0.05, 0.0, 0.03]) * k
    absn = np.array([0.0, 0.0, 0.0, 1.0, 0.02, 0.0, 0.05, 0.0]) * k
    obs = obs * (1 + rng.normal(0, 1, obs.shape) * rel) + rng.normal(0, 1, obs.shape) * absn

    # Antifoam additions: DO jumps, OUR dips for ~2 h.
    for i in range(n):
        for t0 in np.where(rng.random(T) < 1 / 72)[0]:
            obs[i, t0:t0 + 2, 3] += 8
            obs[i, t0:t0 + 2, 1] *= 0.9
    # Sensor dropouts and sporadic missing values.
    for i in range(n):
        for c in range(8):
            for _ in range(rng.poisson(2 * k)):
                t0 = rng.integers(0, T)
                obs[i, t0:t0 + rng.integers(2, 13), c] = np.nan
    obs[rng.random(obs.shape) < 0.01 * k] = np.nan
    return obs.astype(np.float32)


def _walk(rng, n, T, sigma):
    return np.cumsum(rng.normal(0, sigma, (n, T)), axis=1) * 0.2
