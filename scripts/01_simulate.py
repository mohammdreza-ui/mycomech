"""Generate the benchmark: all splits, all modalities.

    python scripts/01_simulate.py            # full benchmark
    python scripts/01_simulate.py --quick    # 10% size, for a smoke test
    python scripts/01_simulate.py --check    # acceptance statistics only (no files)
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycomech.gem.tables import load_panel  # noqa: E402
from mycomech.paths import SIM  # noqa: E402
from mycomech.sim import design as dz  # noqa: E402
from mycomech.sim.design import WORLD_SEED  # noqa: E402
from mycomech.sim import dynamics as dy  # noqa: E402
from mycomech.sim.observe_images import image_times, observe_campaign_images  # noqa: E402
from mycomech.sim.observe_process import observe_process  # noqa: E402
from mycomech.sim.observe_proteome import observe_proteome, panel_effects  # noqa: E402



def _images(args):
    return observe_campaign_images(*args)


def simulate_split(name, spec, scale, rng, eff, pool):
    n = max(8, int(round(spec["n"] * scale)))
    variant = spec.get("variant", "base")
    harsh = spec.get("harsh_measurement", False)
    design = dz.sample_design(n, rng, spec["kind"])
    lat = dy.sample_latents(n, rng, variant=variant)
    sim = dy.simulate(design, lat, variant)
    out = dict(**{f"design_{k}": v for k, v in design.items()},
               **{f"sim_{k}": v for k, v in sim.items() if k not in ("S",)},
               process=observe_process(design, sim, rng, harsh))
    prot = observe_proteome(design, sim, eff, rng, harsh)
    out.update(prot=prot["prot"], prot_t=prot["t_sample"], prot_avail=prot["t_avail"])
    if pool is not None:
        seeds = rng.integers(0, 2**31, n)
        res = pool.map(_images, [(sim["f"][i], int(seeds[i]), harsh) for i in range(n)], chunksize=4)
        out["images"] = np.stack([r[0] for r in res])
        out["image_nc"] = np.stack([r[1] for r in res])
        out["image_t"] = image_times(design["pH"].shape[1])
    return out


def summary(name, d):
    v = d["sim_violated"]
    tv = d["sim_t_viol"][v] / 24
    q = np.percentile(tv, [10, 50, 90]).round(1) if v.any() else []
    miss = np.isnan(d["prot"]).mean()
    return f"{name:16s} n={len(v):4d} violated={v.mean():.2f} t_viol(d) q10/50/90={q} Q={d['sim_Q'].mean():5.1f} prot_missing={miss:.2f}"


def controls_only_auroc(train, test):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    def feats(d):
        dd = lambda k: np.nan_to_num(d[f"design_{k}"], nan=-1)  # noqa: E731
        return np.column_stack([d["design_D"], d["design_ph0"], dd("drop_day"), dd("switch_day"), dd("osc_day"),
                                d["design_pH"].mean(1), d["design_nsrc"].mean(1)])
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=8, verbose=-1)
    m.fit(feats(train), train["sim_violated"])
    return roc_auc_score(test["sim_violated"], m.predict_proba(feats(test))[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    scale = 0.1 if args.quick else 1.0
    t0 = time.time()
    panel = load_panel()
    eff = panel_effects(panel, np.random.default_rng(WORLD_SEED))
    pool = None if args.check else Pool()
    data = {}
    for k, (name, spec) in enumerate(dz.SPLITS.items()):
        rng = np.random.default_rng(WORLD_SEED + 1 + k)
        data[name] = simulate_split(name, spec, scale, rng, eff, pool)
        print(summary(name, data[name]), flush=True)
    print(f"controls-only LightGBM AUROC (train -> test): {controls_only_auroc(data['train'], data['test']):.3f}"
          "  [acceptance: <= 0.75]")
    if args.check:
        return
    out_dir = SIM / ("quick" if args.quick else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in data.items():
        np.savez(out_dir / f"{name}.npz", **d)
    np.savez(out_dir / "world.npz", **eff)
    (out_dir / "panel.json").write_text(json.dumps(panel))
    print(f"saved to {out_dir} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
