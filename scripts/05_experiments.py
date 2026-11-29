"""Run the full experiment grid (resumable: finished runs are skipped).

    nohup python scripts/05_experiments.py > results/experiments.log 2>&1 &

Grid: data-efficiency curve (8 models x 4 training sizes x 3 seeds),
MycoMech ablations at 192 campaigns (x 3 seeds), shuffled-label sanity runs,
and the omics value map: MycoMech without fluxes on each proteomics design of
scripts/03b_assays.py (run that first), against the same model without proteome.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
MODELS = ["constant", "lgbm_controls", "lgbm", "mlp", "gru_process", "early_fusion", "mycomech_direct", "mycomech"]
SIZES = [24, 48, 96, 192]
SEEDS = [0, 1, 2]
ABLATIONS = ["no_images", "no_proteome", "no_flux", "no_gem_residual", "proteome_flat", "no_consistency",
             "raw_proteome", "no_modality_dropout"]
ASSAYS = ["low_noise", "daily", "daily_low_noise", "lrg1_assay"]   # "base" = the no_flux ablation


def jobs():
    for n in SIZES:
        for model in MODELS:
            for seed in SEEDS:
                yield [f"--model={model}", f"--n_train={n}", f"--seed={seed}"], f"{model}_n{n}_s{seed}"
    for abl in ABLATIONS:
        for seed in SEEDS:
            yield ["--model=mycomech", f"--{abl}", "--n_train=192", f"--seed={seed}"], f"mycomech-{abl}_n192_s{seed}"
    for seed in SEEDS:
        yield (["--model=mycomech", "--no_proteome", "--no_flux", "--n_train=192", f"--seed={seed}"],
               f"mycomech-no_proteome-no_flux_n192_s{seed}")
        for assay in ASSAYS:
            yield (["--model=mycomech", "--no_flux", f"--assay={assay}", "--n_train=192", f"--seed={seed}"],
                   f"mycomech-no_flux-assay_{assay}_n192_s{seed}")
    for model in ("lgbm", "mycomech"):
        for seed in range(5):
            yield ([f"--model={model}", "--n_train=192", f"--seed={seed}", "--shuffle_labels"],
                   f"{model}_n192_s{seed}_shuffled")
    for abl in ("no_consistency", "no_modality_dropout", "raw_proteome"):   # is the shuffled check model-specific?
        for seed in range(5):
            yield (["--model=mycomech", f"--{abl}", "--n_train=192", f"--seed={seed}", "--shuffle_labels"],
                   f"mycomech-{abl}_n192_s{seed}_shuffled")


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    todo = [(a, t) for a, t in jobs() if not (RUNS / f"{t}.json").exists()]
    print(f"{len(todo)} runs to do", flush=True)
    t0 = time.time()
    for i, (args, tag) in enumerate(todo, 1):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "04_train.py"), *args],
                           capture_output=True, text=True)
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        status = "ok" if r.returncode == 0 else f"FAILED\n{r.stderr[-2000:]}"
        print(f"[{i}/{len(todo)} {time.time() - t0:6.0f}s] {tag}: {status}\n    {last}", flush=True)


if __name__ == "__main__":
    main()
