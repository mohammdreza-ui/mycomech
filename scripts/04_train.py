"""Train one model configuration and evaluate it on every test split.

    python scripts/04_train.py --model mycomech --n_train 192 --seed 0
    python scripts/04_train.py --model lgbm --n_train 48
    python scripts/04_train.py --model mycomech --no_flux          # ablation
    python scripts/04_train.py --model mycomech --no_flux --assay lrg1_assay   # omics value map
    python scripts/04_train.py --quick --model mycomech --epochs 5 # smoke test

Writes results/runs/<tag>.json (metrics with bootstrap CIs) and, for neural
models, results/runs/<tag>.pt and test predictions <tag>_test.npz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycomech.data import dataset as ds  # noqa: E402
from mycomech.eval import metrics  # noqa: E402
from mycomech.models import baselines  # noqa: E402
from mycomech.models.mycomech import make_config  # noqa: E402
from mycomech.paths import RESULTS  # noqa: E402
from mycomech.sim.observe_proteome import ASSAYS  # noqa: E402
from mycomech import train as tr  # noqa: E402

NEURAL = {
    "mycomech": dict(backbone="transformer", head="mech"),
    "mycomech_direct": dict(backbone="transformer", head="direct"),
    "early_fusion": dict(backbone="early", head="direct"),
    "gru_process": dict(backbone="gru", head="direct", use_images=False, use_proteome=False, use_flux=False),
}
BASELINES = ["constant", "lgbm_controls", "lgbm", "mlp"]
ABLATIONS = ["no_images", "no_proteome", "no_flux", "no_gem_residual", "proteome_flat", "no_consistency",
             "raw_proteome", "no_modality_dropout"]
MODALITY_DROPOUT = 0.25


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(NEURAL) + BASELINES, default="mycomech")
    ap.add_argument("--n_train", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--assay", choices=list(ASSAYS), default="base", help="proteomics design (scripts/03b_assays.py)")
    ap.add_argument("--shuffle_labels", action="store_true", help="sanity check (train and val labels): should give AUROC ~0.5")
    for a in ABLATIONS:
        ap.add_argument(f"--{a}", action="store_true")
    return ap.parse_args()


def tag_of(args):
    abl = "".join(f"-{a}" for a in ABLATIONS if getattr(args, a))
    abl += f"-assay_{args.assay}" if args.assay != "base" else ""
    extra = ("_shuffled" if args.shuffle_labels else "") + ("_quick" if args.quick else "")
    return f"{args.model}{abl}_n{args.n_train}_s{args.seed}{extra}"


def load_arrays(args):
    return ds.experiment_arrays(args.n_train, args.quick, gem_residual=not args.no_gem_residual,
                                residual_proteome=not args.raw_proteome, assay=args.assay)


def main():
    args = parse()
    tag = tag_of(args)
    out_dir = RESULTS / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train, val, evals = load_arrays(args)
    if args.shuffle_labels:
        # Shuffle validation labels too: early stopping on true validation labels
        # would otherwise select, among random predictors, the one that happens
        # to match the outcome (measured: AUROC ~0.59 instead of ~0.5).
        rng = np.random.default_rng(args.seed)
        for part in (train, val):
            perm = rng.permutation(len(part["labels"]["Q"]))
            part["labels"] = {k: v[perm] for k, v in part["labels"].items()}
    result = dict(tag=tag, args=vars(args))

    if args.model in NEURAL:
        kw = dict(NEURAL[args.model])
        if kw["backbone"] != "gru":
            kw["modality_dropout"] = 0.0 if args.no_modality_dropout else MODALITY_DROPOUT
        if args.model == "mycomech":
            kw.update(use_images=not args.no_images, use_proteome=not args.no_proteome,
                      use_flux=not args.no_flux, proteome_flat=args.proteome_flat)
        cfg = make_config(train, **kw)
        model, info = tr.fit(cfg, train, val, seed=args.seed, epochs=args.epochs,
                             consistency=not args.no_consistency, log_every=10)
        result["train"] = info
        preds = {s: tr.predict(model, a) for s, a in evals.items()}
        thr = metrics.alarm_threshold(tr.predict(model, val)["p_logit"], val["labels"])
        result["lead_time"] = {s: metrics.lead_time(preds[s]["p_logit"], evals[s]["labels"], thr) for s in evals}
        if cfg.backbone == "transformer":
            result["drop_modality"] = {
                m: metrics.evaluate(tr.predict(model, evals["test"], drop=(m,)), evals["test"]["labels"])
                for m in ("images", "proteome", "flux")}
        if cfg.head == "mech":
            result["control_weights"] = dict(zip(["pH", "nsrc", "osc", "D"], model.w_ctrl.detach().cpu().tolist()))
        torch.save(dict(state=model.state_dict(), cfg=vars(cfg)), out_dir / f"{tag}.pt")
        np.savez(out_dir / f"{tag}_test.npz", **preds["test"])
    else:
        plist = baselines.fit_predict(args.model, train, list(evals.values()), seed=args.seed)
        preds = dict(zip(evals, plist))

    result["metrics"] = {s: metrics.evaluate(preds[s], evals[s]["labels"], n_boot=args.n_boot, seed=args.seed)
                         for s in evals}
    result["seconds"] = time.time() - t0
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=1))
    m = result["metrics"]["test"]
    print(f"{tag}: " + "  ".join(f"d{d} AUROC {m[f'day{d}']['auroc']:.3f} Q-MAE {m[f'day{d}']['q_mae']:.1f} "
                                 f"tMAE {m[f'day{d}']['tviol_mae_days']:.1f}d" for d in ds.CUTOFF_DAYS)
          + f"  ({result['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
