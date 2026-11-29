"""Proteome condition residuals (dataset.Normalizer)."""
import numpy as np


def test_proteome_reference_removes_condition_effect():
    """The Phase I reference model recovers a known pH effect from early samples only."""
    from mycomech.data.dataset import Normalizer, fit_proteome_reference
    rng = np.random.default_rng(0)
    n, t = 40, np.arange(0, 839, 72)
    pH = np.repeat(rng.uniform(4.5, 6.2, n)[:, None], 840, 1)
    raw = dict(design_pH=pH, design_nsrc=np.zeros((n, 840)), design_D=rng.uniform(0.15, 0.2, n), prot_t=t)
    prot = 20 + 0.8 * (5.8 - pH[:, t])[..., None] + rng.normal(0, 0.1, (n, len(t), 3))
    prot[:, t >= 336, 0] += 2.0                      # late shift that must not leak into the fit
    raw["prot"] = prot
    beta, rsd = fit_proteome_reference(raw)
    assert np.allclose(beta[1], 0.8, atol=0.1)
    assert np.all(rsd < 0.2)
    norm = Normalizer(*([None] * 8), prot_beta=beta, prot_rsd=rsd)
    z = norm.proteome(raw)
    assert abs(np.mean(z[:, t < 336, 1])) < 0.5 and np.mean(z[:, t >= 336, 0]) > 5
