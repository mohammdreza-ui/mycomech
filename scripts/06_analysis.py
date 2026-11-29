"""Aggregate the grid, run interpretability and the counterfactual test,
and write figures, tables and results/summary.json (the report's numbers).

    python scripts/06_analysis.py

Works on a partial grid: missing runs are skipped and reported.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycomech.data import dataset as ds  # noqa: E402
from mycomech.eval import counterfactual, interpret  # noqa: E402
from mycomech.eval.plots import ASSAY_STYLE, INK2, MODEL_STYLE, MUTED, VIEW_COLORS, plt, save, setup  # noqa: E402
from mycomech.paths import FIGURES, RESULTS  # noqa: E402
from mycomech.train import predict  # noqa: E402

ABLATIONS = ["no_images", "no_proteome", "no_flux", "no_gem_residual", "proteome_flat", "no_consistency",
             "raw_proteome", "no_modality_dropout"]
MAIN = "mycomech"


def load_runs():
    runs = []
    for p in sorted((RESULTS / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        a = r["args"]
        if a.get("quick"):
            continue
        abl = [x for x in ABLATIONS if a.get(x)]
        assay = a.get("assay", "base")
        r["key"] = (a["model"] + "".join(f"-{x}" for x in abl) + (f"-assay_{assay}" if assay != "base" else "")
                    + ("-shuffled" if a.get("shuffle_labels") else ""), a["n_train"])
        runs.append(r)
    return runs


def agg(runs, split="test", day=21, metric="auroc"):
    """{(name, n): (mean, sd, count)} over seeds."""
    vals = defaultdict(list)
    for r in runs:
        v = r["metrics"][split][f"day{day}"][metric]
        if v is not None and np.isfinite(v):
            vals[r["key"]].append(v)
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in vals.items()}


def agg_ci(runs, split="test", day=21, metric="auroc"):
    """Bootstrap 95% CI over test campaigns, averaged over seeds."""
    vals = defaultdict(list)
    for r in runs:
        ci = r["metrics"][split][f"day{day}"].get(metric + "_ci")
        if ci and all(np.isfinite(ci)):
            vals[r["key"]].append(ci)
    return {k: np.mean(v, axis=0) for k, v in vals.items()}


def fmt_ci(t, ci, digits=3):
    if t is None:
        return "-"
    return f"{t[0]:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci is not None else f"{t[0]:.{digits}f}"


def fmt(t, digits=3):
    return "-" if t is None else f"{t[0]:.{digits}f} ± {t[1]:.{digits}f}"


# ----------------------------------------------------------------------------
def fig_data_efficiency(runs, summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (metric, label) in zip(axes, [("auroc", "AUROC, violation by day 35"), ("q_mae", "Final-quality MAE")]):
        a = agg(runs, metric=metric)
        for model, (color, marker, name) in MODEL_STYLE.items():
            pts = sorted((n, *a[(model, n)][:2]) for (m, n) in a if m == model)
            if not pts:
                continue
            n, mu, sd = map(np.array, zip(*pts))
            ls = "--" if model == "constant" else "-"
            ax.errorbar(n, mu, yerr=sd, color=color, marker=marker, ls=ls, lw=2 if model == MAIN else 1.4,
                        capsize=2, label=name, zorder=3 if model == MAIN else 2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([24, 48, 96, 192], ["24", "48", "96", "192"])
        ax.set_xlabel("Training campaigns")
        ax.set_title(f"{label} (day 21)", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, FIGURES / "fig_data_efficiency")
    summary["data_efficiency"] = {f"{m}|n{n}": v for (m, n), v in agg(runs).items()}


def fig_by_day(runs, summary):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    table = {}
    for model, (color, marker, name) in MODEL_STYLE.items():
        pts = []
        for d in ds.CUTOFF_DAYS:
            t = agg(runs, day=d).get((model, 192))
            if t:
                pts.append((d, *t[:2]))
        if not pts:
            continue
        d, mu, sd = map(np.array, zip(*pts))
        table[model] = dict(zip([int(x) for x in d], mu.round(3).tolist()))
        ax.errorbar(d, mu, yerr=sd, color=color, marker=marker, ls="--" if model == "constant" else "-",
                    lw=2 if model == MAIN else 1.4, capsize=2, label=name)
    ax.set_xticks(ds.CUTOFF_DAYS)
    ax.set_xlabel("Cut-off day (data available up to)")
    ax.set_title("AUROC by cut-off, 192 training campaigns", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, FIGURES / "fig_auroc_by_day")
    summary["auroc_by_day_n192"] = table


def tables(runs, summary):
    lines = ["## Test set, 192 training campaigns",
             "Mean over 3 seeds; AUROC d21 and Q-MAE d21 with 95% bootstrap CI over test campaigns.",
             "Seeds change only the initialisation (training subset is fixed), so deterministic",
             "LightGBM has seed sd 0; use the bootstrap CI to compare models.", "",
             "| Model | AUROC d14 | AUROC d21 [95% CI] | Brier d21 | Q-MAE d21 [95% CI] | t-viol MAE d21 (days) | lead time (days) | detection |",
             "|---|---|---|---|---|---|---|---|"]
    lead = defaultdict(list)
    for r in runs:
        if "lead_time" in r:
            lead[r["key"]].append(r["lead_time"]["test"])
    main_rows = {}
    for model, (_, _, name) in MODEL_STYLE.items():
        k = (model, 192)
        cells = [fmt(agg(runs, day=14).get(k)), fmt_ci(agg(runs).get(k), agg_ci(runs).get(k)),
                 fmt(agg(runs, metric="brier").get(k)),
                 fmt_ci(agg(runs, metric="q_mae").get(k), agg_ci(runs, metric="q_mae").get(k), 1),
                 fmt(agg(runs, metric="tviol_mae_days").get(k), 1)]
        lt = lead.get(k)
        cells += [f"{np.mean([x['median_lead_days'] for x in lt]):.1f}" if lt else "-",
                  f"{np.mean([x['detection_rate'] for x in lt]):.2f}" if lt else "-"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
        main_rows[model] = cells
    summary["table_main"] = main_rows

    base = {d: agg(runs, day=d).get((MAIN, 192)) for d in (14, 21)}
    base_q = agg(runs, metric="q_mae").get((MAIN, 192))
    lines += ["", "## Ablations of MycoMech (192 campaigns; change vs full model)", "",
              "| Variant | ΔAUROC d14 | ΔAUROC d21 | ΔQ-MAE d21 |", "|---|---|---|---|"]
    abl_rows = {}
    for abl in ABLATIONS:
        k = (f"{MAIN}-{abl}", 192)
        a14, a21, q = agg(runs, day=14).get(k), agg(runs).get(k), agg(runs, metric="q_mae").get(k)
        if not (a14 and base[14]):
            continue
        row = [a14[0] - base[14][0], a21[0] - base[21][0], q[0] - base_q[0]]
        abl_rows[abl] = row
        lines.append(f"| {abl} | {row[0]:+.3f} | {row[1]:+.3f} | {row[2]:+.1f} |")
    summary["ablations"] = abl_rows

    lines += ["", "## Robustness: AUROC at day 21 by test split (192 campaigns)", ""]
    splits = ds.EVAL_SPLITS
    lines += ["| Model | " + " | ".join(splits) + " |", "|---" * (len(splits) + 1) + "|"]
    rob = {}
    for model in ("mycomech", "mycomech_direct", "early_fusion", "gru_process", "lgbm"):
        vals = [agg(runs, split=s).get((model, 192)) for s in splits]
        if vals[0] is None:
            continue
        rob[model] = [v[0] if v else None for v in vals]
        lines.append(f"| {MODEL_STYLE[model][2]} | " + " | ".join(fmt(v) for v in vals) + " |")
    summary["robustness"] = dict(splits=splits, rows=rob)

    drop = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["key"] == (MAIN, 192) and "drop_modality" in r:
            for m, met in r["drop_modality"].items():
                drop[m]["auroc"].append(met["day21"]["auroc"])
    if drop:
        lines += ["", "## Missing modality at test time (MycoMech, AUROC d21)", ""]
        lines += [f"- without {m}: {np.mean(v['auroc']):.3f}" for m, v in drop.items()]
        summary["drop_modality"] = {m: float(np.mean(v["auroc"])) for m, v in drop.items()}

    sh = defaultdict(list)
    for r in runs:
        if "shuffled" in r["key"][0]:
            sh[r["key"][0]].append(r["metrics"]["test"]["day21"]["auroc"])
    if sh:
        lines += ["", "## Sanity: shuffled train and val labels (AUROC d21, expect ~0.5)", ""]
        lines += [f"- {k}: mean {np.mean(v):.3f}, range {min(v):.3f}-{max(v):.3f} over {len(v)} seeds" for k, v in sh.items()]
        summary["shuffled"] = {k: dict(mean=float(np.mean(v)), values=v) for k, v in sh.items()}

    paired = paired_bootstrap()
    if paired:
        lines += ["", "## Paired bootstrap: MycoMech minus comparator, AUROC (same resampled test campaigns)", "",
                  "| Comparator | day | ΔAUROC | 95% CI | P(Δ ≤ 0) |", "|---|---|---|---|---|"]
        lines += [f"| {MODEL_STYLE[m][2]} | {d} | {v['delta']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | {v['p_le_0']:.3f} |"
                  for (m, d), v in paired.items()]
        summary["paired_bootstrap"] = {f"{m}|day{d}": v for (m, d), v in paired.items()}
    (RESULTS / "tables.md").write_text("\n".join(lines) + "\n")


def paired_bootstrap(n_boot=2000, seeds=(0, 1, 2), days=(14, 21)):
    """ΔAUROC(MycoMech - comparator) on identical bootstrap resamples of the test
    campaigns, averaged over seeds. LightGBM is refit here (deterministic, ~1 s)."""
    from sklearn.metrics import roc_auc_score
    from mycomech.models import baselines
    runs_dir = RESULTS / "runs"
    if not all((runs_dir / f"{MAIN}_n192_s{s}_test.npz").exists() for s in seeds):
        return {}
    train, _, ev = ds.experiment_arrays(192, splits=["test"])
    y = ev["test"]["labels"]["violated"]
    preds = {m: [np.load(runs_dir / f"{m}_n192_s{s}_test.npz")["p_logit"] for s in seeds]
             for m in (MAIN, "mycomech_direct", "gru_process") if (runs_dir / f"{m}_n192_s0_test.npz").exists()}
    preds["lgbm"] = [baselines.fit_predict("lgbm", train, [ev["test"]])[0]["p_logit"]] * len(seeds)
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    idx = [i for i in idx if 0 < y[i].mean() < 1]
    out = {}
    for m in [k for k in preds if k != MAIN]:
        for d in days:
            k = ds.cutoff_token(d)
            deltas = np.array([[roc_auc_score(y[i], a[i, k]) - roc_auc_score(y[i], b[i, k]) for i in idx]
                               for a, b in zip(preds[MAIN], preds[m])]).mean(0)
            full = np.mean([roc_auc_score(y, a[:, k]) - roc_auc_score(y, b[:, k]) for a, b in zip(preds[MAIN], preds[m])])
            out[(m, d)] = dict(delta=float(full), ci=np.percentile(deltas, [2.5, 97.5]).tolist(),
                               p_le_0=float((deltas <= 0).mean()))
    return out


# ----------------------------------------------------------------------------
def omics_value(runs, summary):
    """Omics value map: oracle detectability of each proteomics design, and what
    adding that proteome adds to MycoMech (no fluxes; paired by seed)."""
    det_path = RESULTS / "detection.json"
    det = json.loads(det_path.read_text()) if det_path.exists() else {}
    by_seed = defaultdict(dict)
    for r in runs:
        if r["key"][1] == 192 and (r["key"][0].startswith(f"{MAIN}-no_flux") or r["key"][0] == f"{MAIN}-no_proteome-no_flux"):
            by_seed[r["key"][0]][r["args"]["seed"]] = r["metrics"]["test"]
    ref = by_seed.get(f"{MAIN}-no_proteome-no_flux", {})
    rows = {}
    for assay in ASSAY_STYLE:
        key = f"{MAIN}-no_flux" + (f"-assay_{assay}" if assay != "base" else "")
        runs_a = by_seed.get(key, {})
        seeds = sorted(set(runs_a) & set(ref))
        row = dict(det.get(assay, {}))
        row.pop("spec", None)
        for d in (14, 21):
            dl = [runs_a[s][f"day{d}"]["auroc"] - ref[s][f"day{d}"]["auroc"] for s in seeds]
            row[f"auroc_d{d}"] = float(np.mean([runs_a[s][f"day{d}"]["auroc"] for s in seeds])) if seeds else None
            row[f"delta_d{d}"] = float(np.mean(dl)) if dl else None
            row[f"delta_d{d}_sd"] = float(np.std(dl)) if dl else None
        row["n_seeds"] = len(seeds)
        rows[assay] = row
    if ref:
        summary["omics_value_ref_auroc"] = {d: float(np.mean([m[f"day{d}"]["auroc"] for m in ref.values()]))
                                            for d in (14, 21)}
    summary["omics_value"] = rows
    if not det:
        print("no results/detection.json: run scripts/03b_assays.py")
        return

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    for assay, (color, marker, label) in ASSAY_STYLE.items():
        a = det.get(assay, {}).get("auroc_by_f", {})
        if not a:
            continue
        centres = [np.sqrt(float(lo) * float(hi)) for lo, hi in (k.split("-") for k in a)]
        ax.plot(centres, list(a.values()), color=color, marker=marker, label=label, lw=2 if assay == "base" else 1.4)
    ax.axvline(0.10, color=INK2, lw=0.8, ls=":")
    ax.text(0.093, 0.53, "spec limit", color=INK2, fontsize=7.5, rotation=90, ha="right", va="bottom")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("True C-variant fraction in the sample")
    ax.set_ylabel("Oracle AUROC vs samples without C")
    ax.set_title("a  What one sample can reveal", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)

    ax = axes[1]
    names = [a for a in ASSAY_STYLE if rows[a].get("delta_d14") is not None]
    x = np.arange(len(names))
    for j, (d, hatch) in enumerate(((14, None), (21, "///"))):
        vals = [rows[a][f"delta_d{d}"] for a in names]
        sds = [rows[a][f"delta_d{d}_sd"] for a in names]
        ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, yerr=sds, capsize=2, hatch=hatch,
               color=[ASSAY_STYLE[a][0] for a in names], edgecolor="white", label=f"day {d}",
               error_kw=dict(ecolor=INK2, elinewidth=0.8))
    ax.axhline(0, color=MUTED, lw=0.8)
    short = dict(base="Benchmark", low_noise="Low noise", daily="Daily", daily_low_noise="Daily,\nlow noise",
                 lrg1_assay="+ LRG1\nassay")
    ax.set_xticks(x, [short[a] for a in names], fontsize=7.5)
    ax.set_ylabel("ΔAUROC from adding the proteome")
    ax.set_title("b  What MycoMech gains from it", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, FIGURES / "fig_omics_value")

    lines = ["", "## Omics value map (MycoMech without fluxes, 192 campaigns; Δ vs the same model without proteome)", "",
             "| Proteomics design | f at z=2 | oracle AUROC at f 1-3% | oracle: detected ≥7 d before violation | AUROC d14 | ΔAUROC d14 | ΔAUROC d21 |",
             "|---|---|---|---|---|---|---|"]
    def num(v, sign=False):
        return "-" if v is None else (f"{v:+.3f}" if sign else f"{v:.3f}")
    for a in ASSAY_STYLE:
        r = rows[a]
        cells = [ASSAY_STYLE[a][2], f"{r.get('f_min_z2', float('nan')):.3f}",
                 f"{r.get('auroc_by_f', {}).get('0.01-0.03', float('nan')):.2f}",
                 f"{r.get('detected_7d_before', float('nan')):.2f}",
                 num(r["auroc_d14"]), num(r["delta_d14"], True), num(r["delta_d21"], True)]
        lines.append("| " + " | ".join(cells) + " |")
    with open(RESULTS / "tables.md", "a") as fh:
        fh.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------
def interpretability(summary):
    tags = [f"{MAIN}_n192_s{s}" for s in range(3) if (RESULTS / "runs" / f"{MAIN}_n192_s{s}.pt").exists()]
    if not tags:
        print("no MycoMech n192 checkpoints: skipping interpretability")
        return None, None
    _, _, ev = ds.experiment_arrays(192, splits=["test"])
    test = ev["test"]
    model = interpret.load_model(tags[0])
    lat = interpret.latent_agreement(model, test)
    occ = interpret.module_occlusion(model, test)
    weights = [interpret.load_model(t).w_ctrl.detach().cpu().numpy() for t in tags]
    summary["interpretability"] = dict(
        model=tags[0], ell_spearman=lat["ell_spearman"], rate_spearman=lat["rate_spearman"],
        rate_ratio_median=lat["rate_ratio_median"], n_emerged=lat["n_emerged"],
        control_weights_learned=dict(zip(["pH", "nsrc", "osc", "D"], np.mean(weights, 0).round(3).tolist())),
        control_weights_sd=dict(zip(["pH", "nsrc", "osc", "D"], np.std(weights, 0).round(3).tolist())),
        control_weights_true=interpret.true_control_weights(),
        occlusion_base_auroc=occ["base_auroc"], occlusion_top=occ["rows"][:8],
        gates=interpret.gate_openings(model))

    fig = plt.figure(figsize=(9, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    sc = lat["scatter"]
    ax = axes[0]
    ax.scatter(sc["ell_true"], sc["ell_pred"], s=14, color=MODEL_STYLE[MAIN][0], alpha=0.7, edgecolor="white", lw=0.5)
    lo, hi = min(sc["ell_true"].min(), sc["ell_pred"].min()), max(sc["ell_true"].max(), sc["ell_pred"].max())
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
    ax.set_xlabel("True logit of C-variant fraction (hidden)")
    ax.set_ylabel("Predicted logit, day 21")
    ax.set_title(f"a  Latent state (Spearman {lat['ell_spearman']:.2f})", loc="left")

    ax = axes[1]
    names = ["pH", "nsrc", "osc", "D"]
    true = interpret.true_control_weights()
    x = np.arange(4)
    ax.bar(x - 0.18, [true[n] for n in names], 0.34, color="white", edgecolor=INK2, hatch="///", label="Simulator (true)")
    ax.bar(x + 0.18, np.mean(weights, 0), 0.34, yerr=np.std(weights, 0), color=MODEL_STYLE[MAIN][0],
           capsize=2, label="Learned (3 seeds)")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, ["pH − 5.8", "N-source switch", "pH oscillation", "dilution rate"], rotation=15)
    ax.set_title("b  Control effects on selection (log scale)", loc="left")
    ax.legend()

    ax = axes[2]
    top = occ["rows"][:10][::-1]
    ax.barh([f"{r['view']}: {r['module']}" for r in top], [r["mean_abs_dlogit"] for r in top],
            color=[VIEW_COLORS[r["view"]] for r in top])
    ax.set_xlabel("Mean |change in violation logit| when hidden")
    ax.set_title("c  Module occlusion, day 21", loc="left")
    fig.tight_layout()
    save(fig, FIGURES / "fig_interpretability")
    return model, test


def counterfactual_fig(model, test, summary):
    res = counterfactual.run(model, test)
    out = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
    direct_tag = f"{MAIN}_direct_n192_s0"
    if (RESULTS / "runs" / f"{direct_tag}.pt").exists():
        rd = counterfactual.run(interpret.load_model(direct_tag), test)
        out["direct_head_mean_pred"] = rd["mean_pred"]
    summary["counterfactual"] = out
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    c = res["censored"]
    color = MODEL_STYLE[MAIN][0]
    ax.scatter(res["true_delta_days"][~c], res["pred_delta_days"][~c], s=30, color=color,
               edgecolor="white", lw=0.5, label="Violation delayed")
    ax.scatter(res["true_delta_days"][c], res["pred_delta_days"][c], s=30, facecolor="none",
               edgecolor=color, lw=1, label="Prevented by day 35 (true Δ is a lower bound)")
    m = max(res["true_delta_days"].max(), res["pred_delta_days"].max(), 1)
    ax.plot([0, m], [0, m], color=MUTED, lw=1, ls="--")
    ax.set_xlabel("True delay of violation (days)")
    ax.set_ylabel("Predicted delay, made on day 10 (days)")
    ax.set_title(f"pH 4.5 from day 10 (n={res['n']}, Spearman {res['spearman']:.2f})", loc="left")
    ax.legend(loc="upper left")
    save(fig, FIGURES / "fig_counterfactual")


def example_campaign(model, test):
    """One test campaign: hidden C fraction, the model's warning, and images."""
    raw = ds.load_raw("test")
    lab = test["labels"]
    cand = np.where((lab["violated"] == 1) & (lab["t_viol"] > 18 * 24) & (lab["t_viol"] < 28 * 24))[0]
    if not len(cand):
        return
    i = int(cand[0])
    pred = predict(model, test)
    t_tok = test["proc_t"] / 24
    days = np.arange(raw["sim_f"].shape[1]) / 24
    fig = plt.figure(figsize=(9, 4.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[2.2, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(days, raw["sim_f"][i], color=INK2, lw=1.5, label="C-variant fraction (hidden from model)")
    ax.axhline(0.10, color=MUTED, ls="--", lw=1)
    ax.text(0.3, 0.115, "spec limit 10%", color=MUTED, fontsize=8)
    p = 1 / (1 + np.exp(-pred["p_logit"][i]))
    ax.plot(t_tok, p, color=MODEL_STYLE[MAIN][0], label="MycoMech P(violation by day 35)")
    ax.axvline(lab["t_viol"][i] / 24, color=INK2, lw=0.8, ls=":")
    for t in raw["prot_avail"]:
        ax.axvline(t / 24, color="#e1e0d9", lw=0.6, zorder=0)
    ax.set_xlim(0, 35)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Day")
    ax.set_title("Example test campaign (grey ticks: proteomics data arrive)", loc="left")
    ax.legend(loc="upper left")
    for j, d in enumerate(np.linspace(4, 30, 6)):
        k = int(np.argmin(np.abs(raw["image_t"] / 24 - d)))
        a = fig.add_subplot(gs[1, j])
        a.imshow(raw["images"][i, k], cmap="gray")
        a.set_title(f"day {raw['image_t'][k] / 24:.1f}, C objects {raw['image_nc'][i, k]}", fontsize=7)
        a.axis("off")
    fig.tight_layout()
    save(fig, FIGURES / "fig_example_campaign")


def main():
    setup()
    runs = load_runs()
    print(f"{len(runs)} runs found")
    summary = dict(n_runs=len(runs))
    if runs:
        fig_data_efficiency(runs, summary)
        fig_by_day(runs, summary)
        tables(runs, summary)
        omics_value(runs, summary)
    model, test = interpretability(summary)
    if model is not None:
        counterfactual_fig(model, test, summary)
        example_campaign(model, test)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print((RESULTS / "tables.md").read_text() if (RESULTS / "tables.md").exists() else "")
    print(json.dumps({k: summary[k] for k in ("interpretability", "counterfactual") if k in summary},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
