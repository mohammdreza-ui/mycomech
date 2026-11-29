"""Proteome-constrained FBA for every proteomics sample (the fluxomic view).

    python scripts/02_fluxes.py [--quick]

Needs cobra and data/external from scripts/00_fetch_gem.py. The reference
proteome is the per-gene median of *training* day-0 samples only.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycomech.gem.fluxes import FLUX_EXTRA, FluxEngine  # noqa: E402
from mycomech.gem.tables import load_flux_reactions  # noqa: E402
from mycomech.paths import GEM_XML, SIM  # noqa: E402
from mycomech.sim.design import SPLITS  # noqa: E402

_engine = None


def _init(panel, rxns):
    global _engine
    _engine = FluxEngine(GEM_XML, panel, rxns)


def _run(job):
    D, genes, log2r = job
    return _engine.sample(D, dict(zip(genes, log2r)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    sim_dir = SIM / ("quick" if args.quick else "full")
    panel = json.loads((sim_dir / "panel.json").read_text())
    genes = [g["gene"] for g in panel]
    rxns = [r["reaction"] for r in load_flux_reactions()]
    ref = np.nanmedian(np.load(sim_dir / "train.npz")["prot"][:, 0, :], axis=0)

    t0 = time.time()
    with Pool(initializer=_init, initargs=(panel, rxns)) as pool:
        for name in SPLITS:
            d = np.load(sim_dir / f"{name}.npz")
            prot, D = d["prot"], d["design_D"]
            n, k, _ = prot.shape
            jobs = [(float(D[i]), genes, prot[i, j] - ref) for i in range(n) for j in range(k)]
            res = pool.map(_run, jobs, chunksize=8)
            flux = np.stack([r[0] for r in res]).reshape(n, k, -1)
            failed = np.array([r[1] for r in res]).reshape(n, k)
            np.savez(sim_dir / f"{name}_flux.npz", flux=flux, failed=failed,
                     names=np.array(rxns + FLUX_EXTRA), ref=ref)
            print(f"{name:16s} {n * k:5d} samples  failed={failed.mean():.3f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
