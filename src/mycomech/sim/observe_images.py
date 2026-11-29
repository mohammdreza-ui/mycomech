"""Procedural 64x64 microscopy-like images of hyphal fragments.

Wild-type: long, sparsely branched hyphae. C-variant: short, densely branched.
Nuisances: per-campaign blur and brightness, debris, and compact clumps that
look C-like but are not.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from .. import params as P

SIZE = 64


def image_times(T):
    every = P.IMAGE_EVERY.value
    return np.arange(every // 2, T, every)


def _segment(rng, x0, y0, theta, length, wiggle=0.08):
    th = theta + np.cumsum(rng.normal(0, wiggle, int(length * 2)))
    xs = x0 + np.cumsum(0.5 * np.cos(th))
    ys = y0 + np.cumsum(0.5 * np.sin(th))
    return xs, ys


def _hypha(rng, x, y, kind):
    pts = []
    theta = rng.uniform(0, 2 * np.pi)
    if kind == "wild":
        main_len, n_br, br_len = rng.uniform(22, 34), rng.integers(0, 2), (6, 10)
    elif kind == "c":
        main_len, n_br, br_len = rng.uniform(6, 10), rng.integers(4, 8), (3, 6)
    else:  # clump: C-like confuser
        main_len, n_br, br_len = rng.uniform(2, 4), rng.integers(5, 9), (2, 4)
    xs, ys = _segment(rng, x, y, theta, main_len)
    pts.append((xs, ys))
    for _ in range(n_br):
        j = rng.integers(0, len(xs))
        side = rng.choice([-1, 1]) * rng.uniform(0.5, 1.6)
        pts.append(_segment(rng, xs[j], ys[j], theta + side, rng.uniform(*br_len)))
    return pts


def render(rng, n_c, n_w, n_clump, blur, bright, n_debris):
    img = np.zeros((SIZE, SIZE))
    kinds = ["c"] * n_c + ["wild"] * n_w + ["clump"] * n_clump
    for kind in kinds:
        x, y = rng.uniform(8, SIZE - 8, 2)
        for xs, ys in _hypha(rng, x, y, kind):
            ok = (xs >= 0) & (xs < SIZE) & (ys >= 0) & (ys < SIZE)
            np.add.at(img, (ys[ok].astype(int), xs[ok].astype(int)), 1.0)
    for _ in range(n_debris):
        img[rng.integers(0, SIZE), rng.integers(0, SIZE)] += rng.uniform(0.5, 2)
    img = gaussian_filter(np.minimum(img, 2.0), blur)
    img = bright * img / (img.max() + 1e-6) + rng.normal(0, 0.04, img.shape) + 0.1
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def observe_campaign_images(f_traj, seed, harsh=False):
    """Images and true object counts for one campaign."""
    rng = np.random.default_rng(seed)
    ts = image_times(len(f_traj))
    blur = rng.uniform(0.6, 1.4) * (1.5 if harsh else 1.0)
    bright = rng.uniform(0.6, 0.9)
    clump_rate = rng.uniform(0.0, 0.1)
    n_obj, r = P.IMAGE_OBJECTS.value, P.C_COUNT_RATIO.value
    imgs = np.empty((len(ts), SIZE, SIZE), np.uint8)
    n_c = np.empty(len(ts), np.int16)
    for k, t in enumerate(ts):
        f = f_traj[t]
        p = r * f / (r * f + 1 - f)
        n_c[k] = rng.binomial(n_obj, p)
        n_clump = rng.binomial(3, clump_rate)
        imgs[k] = render(rng, n_c[k], n_obj - n_c[k], n_clump, blur, bright, rng.poisson(6))
    return imgs, n_c
