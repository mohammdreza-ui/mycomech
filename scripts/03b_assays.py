"""Omics value map, part 1: re-measure the proteome under hypothetical assay
designs and bound what each design can detect.

    python scripts/03b_assays.py [--quick]

For every split and every non-base assay in observe_proteome.ASSAYS, the
proteome is drawn again from the *same* simulated campaigns (same C-variant
trajectories, same process data and images); only the measurement changes.
Writes {split}_prot-{assay}.npz next to the benchmark, and
results/detection.json with the analytic detection limit and the oracle
(matched-filter) detectability of each design on the test split.
Training runs on these designs are part of scripts/05_experiments.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycomech.data import dataset as ds  # noqa: E402
from mycomech.eval import detection  # noqa: E402
from mycomech.paths import RESULTS, SIM  # noqa: E402
from mycomech.sim.design import SPLITS, WORLD_SEED  # noqa: E402
from mycomech.sim.observe_proteome import ALLELE_NAME, ASSAYS, observe_proteome  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    sim_dir = SIM / ("quick" if args.quick else "full")
    eff = dict(np.load(sim_dir / "world.npz"))
    assays = [a for a in ASSAYS if a != "base"]
    for k, (name, spec) in enumerate(SPLITS.items()):
        d = np.load(sim_dir / f"{name}.npz")
        design = dict(D=d["design_D"], pH=d["design_pH"], nsrc=d["design_nsrc"])
        for j, assay in enumerate(assays):
            rng = np.random.default_rng(WORLD_SEED + 1000 + 10 * k + j)
            pr = observe_proteome(design, dict(f=d["sim_f"]), eff, rng,
                                  spec.get("harsh_measurement", False), assay)
            extra = [ALLELE_NAME] if ASSAYS[assay]["allele"] else []
            np.savez(sim_dir / f"{name}_prot-{assay}.npz", prot=pr["prot"], prot_t=pr["t_sample"],
                     prot_avail=pr["t_avail"], extra_names=np.array(extra, dtype=str),
                     extra_modules=np.array(["cell_wall_integrity"] * len(extra), dtype=str))
        print(f"{name}: {', '.join(assays)}", flush=True)

    raws = {a: ds.load_raw("test", args.quick, a) for a in ASSAYS}
    table = detection.assay_table(raws, eff)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / ("detection_quick.json" if args.quick else "detection.json")
    out.write_text(json.dumps(table, indent=1))
    print(f"\n{'assay':16s} {'f_min(z=2)':>10s} {'AUROC by C fraction':40s} lead(d) >=7d early")
    for a, r in table.items():
        au = " ".join(f"{v:.2f}" for v in r["auroc_by_f"].values())
        print(f"{a:16s} {r['f_min_z2']:10.4f} {au:40s} {r['median_lead_days']:6.1f} {r['detected_7d_before']:.2f}")
    print(f"AUROC bins (C fraction): {list(table['base']['auroc_by_f'])}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
