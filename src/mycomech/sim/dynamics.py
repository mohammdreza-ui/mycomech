"""Two-strain chemostat with stochastic C-variant emergence.

Total biomass follows a first-order relaxation to the Monod steady state.
The C-variant fraction f follows replicator dynamics on its logit:
    d logit(f) / dt = s(t),   s(t) = s0 * g_pH * g_D * g_N + OU noise.
Misspecified variants (two lineages, frequency dependence, periodic selection
in the wild-type) break that linear-logit assumption on purpose.

All randomness is drawn once in `sample_latents`, so a campaign can be re-run
under a different control programme with identical noise (counterfactuals).
"""
import numpy as np

from .. import params as P

VARIANTS = ("base", "two_lineage", "freq_dep", "periodic")


def logit(f, eps=1e-12):
    f = np.clip(f, eps, 1 - eps)
    return np.log(f) - np.log1p(-f)


def sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


def selection_factor(pH, D, nsrc, osc):
    """Multiplicative effect of controls on s. Shapes broadcast."""
    g_ph = np.clip(1 - P.PH_SLOPE.value * (P.PH_REF.value - pH), 0.05, None)
    g_ph = np.where(osc, P.OSC_FACTOR.value, g_ph)
    g_d = 1 + P.D_SLOPE.value * (D - 0.175)
    g_n = np.where(nsrc == 1, P.N_SWITCH_FACTOR.value, 1.0)
    return g_ph * g_d * g_n


def sample_latents(n, rng, T=None, variant="base"):
    T = T or P.HOURS.value
    lat = dict(
        tau=rng.exponential(P.TAU_MEAN.value, n),
        log10_f0=rng.uniform(*P.F0_LOG10_RANGE.value, n),
        s0=P.S0_MEDIAN.value * rng.lognormal(0, P.S0_CV.value, n),
        ou=_ou(rng, n, T, P.S_NOISE.value, 48.0),
        feed=_ou(rng, n, T, 0.02, 24.0),
        q_noise=rng.normal(0, 1.5, n),
    )
    if variant == "two_lineage":
        lat["tau2"] = lat["tau"] + rng.exponential(150.0, n)
        lat["log10_f02"] = rng.uniform(*P.F0_LOG10_RANGE.value, n)
        lat["s02"] = lat["s0"] * rng.uniform(0.8, 1.4, n)
    if variant == "periodic":
        k = int(T // P.PERIODIC_SELECTION_INTERVAL.value) + 2
        lat["ps_times"] = np.cumsum(rng.normal(P.PERIODIC_SELECTION_INTERVAL.value, 12, (n, k)), axis=1)
        lat["ps_steps"] = rng.uniform(0.0015, 0.003, (n, k))
    return lat


def _ou(rng, n, T, sigma, tau):
    a = np.exp(-1.0 / tau)
    eps = rng.normal(0, sigma * np.sqrt(1 - a * a), (n, T))
    x = np.zeros((n, T))
    x[:, 0] = rng.normal(0, sigma, n)
    for t in range(1, T):
        x[:, t] = a * x[:, t - 1] + eps[:, t]
    return x


def simulate(design, lat, variant="base"):
    """Run the campaigns. Returns latent trajectories and labels."""
    assert variant in VARIANTS
    pH, nsrc, osc = design["pH"], design["nsrc"], design["osc"]
    n, T = pH.shape
    D = design["D"]
    t = np.arange(T)

    g = selection_factor(pH, D[:, None], nsrc, osc)
    s_ctrl = lat["s0"][:, None] * g
    if variant == "periodic":
        # Wild-type keeps adapting, eroding the C-variant's advantage.
        hits = (lat["ps_times"][:, None, :] <= t[None, :, None])
        erosion = (hits * lat["ps_steps"][:, None, :]).sum(-1)
        s_ctrl = np.maximum(s_ctrl - erosion * g, 0.3 * s_ctrl)
    s_ctrl = s_ctrl + lat["ou"]

    ell = _integrate_logit(s_ctrl, lat["tau"], lat["log10_f0"])
    if variant == "two_lineage":
        s2 = lat["s02"][:, None] * g + lat["ou"]
        ell2 = _integrate_logit(s2, lat["tau2"], lat["log10_f02"])
        # Three types: wild-type (weight 1) and two C lineages (weights e^ell).
        f = (np.exp(ell) + np.exp(ell2)) / (1 + np.exp(ell) + np.exp(ell2))
    elif variant == "freq_dep":
        f = _integrate_freq_dep(s_ctrl, lat["tau"], lat["log10_f0"])
    else:
        f = sigmoid(ell)

    # Effective selection rate actually experienced by the C population.
    ell_eff = logit(f)
    s_eff = np.gradient(ell_eff, axis=1)
    s_eff[f < 1e-9] = s_ctrl[f < 1e-9]

    X, S = _biomass(design, lat, f)
    labels = make_labels(f, lat["q_noise"])
    return dict(f=f, ell=ell_eff, s=s_eff, s_ctrl=s_ctrl, X=X, S=S, **labels)


def _integrate_logit(s, tau, log10_f0):
    n, T = s.shape
    t = np.arange(T)
    ell0 = logit(10.0 ** log10_f0)
    active = t[None, :] >= tau[:, None]
    ell = ell0[:, None] + np.cumsum(np.where(active, s, 0.0), axis=1)
    return np.where(active, ell, -np.inf)


def _integrate_freq_dep(s, tau, log10_f0):
    n, T = s.shape
    f = np.zeros((n, T))
    ell = logit(10.0 ** log10_f0)
    for t in range(T):
        on = t >= tau
        fc = sigmoid(ell)
        ell = np.where(on, ell + s[:, t] * (1 - 0.8 * fc), ell)
        f[:, t] = np.where(on, sigmoid(ell), 0.0)
    return f


def _biomass(design, lat, f):
    D, s_in, pH, nsrc = design["D"], design["s_in"], design["pH"], design["nsrc"]
    n, T = pH.shape
    ks, mu_max = P.KS_GLUCOSE.value, P.MU_MAX.value
    S_star = ks * D / (mu_max - D)
    Y = P.YIELD_XS.value * (1 - 0.03 * (pH - 5.8) ** 2) * np.where(nsrc == 1, 0.97, 1.0)
    X_star = Y * (s_in[:, None] * (1 + lat["feed"]) - S_star[:, None])
    X = np.empty((n, T))
    X[:, 0] = X_star[:, 0]
    a = np.exp(-D)
    for t in range(1, T):
        X[:, t] = X_star[:, t] + (X[:, t - 1] - X_star[:, t]) * a
    S = np.repeat(S_star[:, None], T, axis=1)
    return X, S


def make_labels(f, q_noise):
    T = f.shape[1]
    theta = P.VIOLATION_THRESHOLD.value
    over = f >= theta
    violated = over.any(axis=1)
    t_viol = np.where(violated, over.argmax(axis=1).astype(float), np.nan)
    tail = f[:, 28 * 24:min(T, 35 * 24)].mean(axis=1)
    Q = np.clip(100 * (1 - tail) ** P.QUALITY_EXPONENT.value + q_noise, 0, 100)
    return dict(t_viol=t_viol, violated=violated, Q=Q)
