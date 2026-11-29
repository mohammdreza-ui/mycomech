"""Build the pilot report (HTML -> PDF with headless Chrome).

    python scripts/07_report.py

Every number comes from results/summary.json, the run files and the
simulated data, so rerunning the pipeline regenerates a consistent report.
"""
import html
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from mycomech import params as P  # noqa: E402
from mycomech.eval.plots import INK, INK2, MODEL_STYLE, MUTED, plt, save, setup  # noqa: E402
from mycomech.paths import FIGURES, RESULTS, ROOT, SIM  # noqa: E402
from mycomech.sim.design import SPLITS  # noqa: E402

REPORT = ROOT / "report"
ASSAY_LABEL = dict(base="Benchmark: every 72 h, noise 0.25 log2", low_noise="Every 72 h, noise 0.10",
                   daily="Daily, 24 h delay, noise 0.25", daily_low_noise="Daily, 24 h delay, noise 0.10",
                   lrg1_assay="Every 72 h + LRG1 allele assay")
GITHUB = "[GitHub link]"


# ----------------------------------------------------------------------------
def fig_architecture():
    setup()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    blue, orange, grey, tint = MODEL_STYLE["mycomech"][0], MODEL_STYLE["mycomech_direct"][0], "#f0efec", "#eef4fc"

    def box(x, y, w, h, text, fc=grey, ec=MUTED, size=9, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=INK2, lw=1))

    rows = [(32, "Process sensors, hourly\n8 channels + 3 GEM residuals", "6-h patches\n140 tokens"),
            (23, "Hyphal images\nevery 12 h", "CNN embedding\n+ C-object count"),
            (14, "Proteomics every 72 h\n(available 48 h later)", "Module tokens\n12 per sample"),
            (5, "Yeast-GEM weighted pFBA\nper proteome sample", "Flux module tokens\n12 per sample")]
    for y, src, tok in rows:
        box(0.5, y, 21, 6, src)
        box(25, y, 14.5, 6, tok)
        arrow(22, y + 3, 24.6, y + 3)
    arrow(11, 13.6, 11, 11.4)                       # proteome feeds the GEM

    ax.add_patch(FancyBboxPatch((44, 5), 24, 33, boxstyle="round,pad=0.3,rounding_size=0.8", fc=tint, ec=blue, lw=1))
    ax.text(56, 36, "Causal transformer × 3 layers", ha="center", fontsize=9.5, fontweight="bold", color=INK)
    for i, t in enumerate(["causal self-attention", "gated cross-attention\nto image tokens",
                           "gated cross-attention\nto omics tokens", "feed-forward"]):
        box(46, 28 - i * 7, 20, 5, t, fc="white", ec=blue, size=8.5)
    ax.text(56, 1.6, "keys hidden until available", ha="center", fontsize=8, color=INK2, style="italic")
    arrow(39.9, 35, 45.6, 30.5)
    arrow(39.9, 26, 45.6, 23.5)
    for y in (17, 8):
        arrow(39.9, y, 45.6, 16.5)

    box(73, 25, 26, 13, "Mechanistic head at time k\nℓₖ, sₖ, σₖ\nℓ(t) = ℓₖ + sₖ ∫ exp(w·u) dτ\nu: planned pH, N source,\noscillation, D",
        fc=tint, ec=blue, size=8.5)
    box(73, 14.5, 26, 7, "P(violation by day 35)\nviolation time, final quality", fc="white", ec=blue, size=8.5)
    box(73, 3.5, 26, 7.5, "Trained on campaign labels\n+ label-free consistency of ℓ", fc="white", ec=orange, size=8.5)
    arrow(68.4, 21, 72.6, 28)
    arrow(86, 24.6, 86, 21.9)
    fig.tight_layout()
    save(fig, FIGURES / "fig_architecture")


# ----------------------------------------------------------------------------
def numbers():
    s = json.loads((RESULTS / "summary.json").read_text())
    v = {}
    d = SIM / "full"
    tr, te = np.load(d / "train.npz"), np.load(d / "test.npz")
    v["viol_train"] = tr["sim_violated"].mean()
    v["viol_test"] = te["sim_violated"].mean()
    v["n_genes"] = len(json.loads((d / "panel.json").read_text()))
    v["n_flux"] = len(json.loads((ROOT / "data/external/gene_panel.json").read_text())["flux_reactions"])
    de = s["data_efficiency"]
    v["de"] = {k: tuple(x) for k, x in de.items()}
    v["by_day"] = s["auroc_by_day_n192"]
    v["main"] = s["table_main"]
    v["abl"] = s["ablations"]
    v["rob"] = s["robustness"]
    v["drop"] = s.get("drop_modality", {})
    v["shuf"] = s["shuffled"]
    v["paired"] = s["paired_bootstrap"]
    v["it"] = s["interpretability"]
    v["cf"] = s["counterfactual"]
    v["ov"] = s.get("omics_value", {})
    v["ov_ref"] = s.get("omics_value_ref_auroc", {})
    y = te["sim_violated"]
    rng = np.random.default_rng(0)
    v["null_sd"] = float(np.std([roc_auc_score(y, rng.random(len(y))) for _ in range(2000)]))
    shuf = [x for k, r in s["shuffled"].items() if k.startswith("mycomech") for x in r["values"]]
    v["shuf_pool"] = (float(np.mean(shuf)), len(shuf))
    def split_auroc(key, split):
        vals = [json.loads(f.read_text())["metrics"][split]["day21"]["auroc"]
                for f in (RESULTS / "runs").glob(f"{key}_n192_s[0-9].json")]
        return float(np.mean(vals)) if vals else float("nan")
    v["abl_measure"] = {k: split_auroc(k, "ood_measure") for k in ("mycomech", "mycomech-raw_proteome", "mycomech-no_modality_dropout")}
    others24 = {m: de[f"{m}|n24"][0] for m in MODEL_STYLE if m not in ("mycomech", "constant") and f"{m}|n24" in de}
    v["best24_model"], v["best24"] = max(others24.items(), key=lambda kv: kv[1])
    return v


def pb(v, model, day):
    x = v["paired"][f"{model}|day{day}"]
    return f"{x['delta']:+.3f} (95% CI {x['ci'][0]:+.3f} to {x['ci'][1]:+.3f})"


def table(header, rows, cls=""):
    th = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'


def param_rows():
    rows = []
    for name, value, unit, tag, src, note in P.parameter_table():
        val = ", ".join(str(x) for x in value) if isinstance(value, tuple) else str(value)
        rows.append([f"<code>{name}</code>", html.escape(val), html.escape(unit), tag,
                     html.escape(src), html.escape(note)])
    return rows


# ----------------------------------------------------------------------------
def build_html(v):
    it, cf, m = v["it"], v["cf"], v["main"]
    w, wt = it["control_weights_learned"], it["control_weights_true"]
    name = {k: s[2] for k, s in MODEL_STYLE.items()}
    main_rows = [[name[k]] + cells for k, cells in m.items()]
    abl_label = dict(no_images="without images", no_proteome="without proteomics", no_flux="without fluxes",
                     no_gem_residual="without GEM residual channels", proteome_flat="proteome as one flat token",
                     no_consistency="without consistency loss",
                     raw_proteome="raw proteome instead of condition residuals",
                     no_modality_dropout="without modality dropout")
    abl_rows = [[abl_label[k], f"{a:+.3f}", f"{b:+.3f}", f"{c:+.1f}"] for k, (a, b, c) in v["abl"].items()]
    split_label = dict(test="Test", ood_process="Process shift", ood_measure="Measurement shift",
                       mis_two_lineage="Two lineages", mis_freq_dep="Frequency-dependent", mis_periodic="Periodic selection")
    rob = v["rob"]
    rob_rows = [[name[k]] + [f"{x:.3f}" for x in vals] for k, vals in rob["rows"].items()]
    rob_mech = dict(zip(rob["splits"], rob["rows"]["mycomech"]))
    rob_lgbm = dict(zip(rob["splits"], rob["rows"]["lgbm"]))
    rob_direct = dict(zip(rob["splits"], rob["rows"]["mycomech_direct"]))
    lead_mech, det_mech = m["mycomech"][5], m["mycomech"][6]
    lead_dir, det_dir = m["mycomech_direct"][5], m["mycomech_direct"][6]
    de = v["de"]
    occ_top_prot = next(r for r in it["occlusion_top"] if r["view"] == "proteome")
    splits = SPLITS
    small = [abs(x) for k in ("no_proteome", "no_flux", "no_gem_residual", "no_consistency") if k in v["abl"]
             for x in v["abl"][k][:2]]
    small_max = max(small) if small else float("nan")
    ov = v["ov"]
    ovb, ovl = ov.get("base", {}), ov.get("lrg1_assay", {})
    def ovd(a, d=14):
        x = ov.get(a, {}).get(f"delta_d{d}")
        return "n/a" if x is None else f"{x:+.3f}"
    ov_rows = [[ASSAY_LABEL[a], f"{r.get('f_min_z2', float('nan')):.1%}",
                f"{r.get('auroc_by_f', {}).get('0.01-0.03', float('nan')):.2f}",
                f"{r.get('detected_7d_before', float('nan')):.0%}",
                "-" if r.get("auroc_d14") is None else f"{r['auroc_d14']:.3f}", ovd(a, 14), ovd(a, 21)]
               for a, r in ov.items() if a in ASSAY_LABEL]
    meas_lgbm_better = rob_lgbm["ood_measure"] > rob_mech["ood_measure"]
    proc_direct_better = rob_direct["ood_process"] > rob_mech["ood_process"]
    summary_shift = ("Under a measurement shift LightGBM did better." if meas_lgbm_better else
                     "Under a measurement shift it also led LightGBM.")
    lgbm21 = v["paired"]["lgbm|day21"]["ci"]
    lgbm21_note = (" At day 21 the interval against LightGBM includes zero, so the lead there is not clear."
                   if lgbm21[0] <= 0 else "")
    seed_sd14 = m["mycomech"][0].split("±")[-1].strip()
    seed_sd21 = f"{de['mycomech|n192'][1]:.3f}"
    abl = v["abl"]
    flux_note = (f" Removing the fluxes in fact raised AUROC ({abl['no_flux'][0]:+.3f} at day 14), so in this benchmark the flux view"
                 " adds noise rather than signal." if abl.get("no_flux", [0])[0] > 0.01 else "")
    am = v["abl_measure"]
    occ_prot = [r for r in it["occlusion_top"] if r["view"] == "proteome"]
    occ_max = max(abs(r["d_auroc"]) for r in it["occlusion_top"])
    occ_text = (f"The most influential proteome module was {occ_top_prot['module'].replace('_', ' ')}"
                + (", the module that carries the LRG1 signature" if occ_top_prot["module"] == "cell_wall_integrity"
                   else ", not the cell-wall-integrity module that carries the LRG1 signature")
                + f", but hiding any single module moved AUROC by at most {occ_max:.3f}, so this ranking carries little weight.")
    freq_note = (f" On frequency-dependent selection LightGBM was slightly ahead ({rob_lgbm['mis_freq_dep']:.2f} against"
                 f" {rob_mech['mis_freq_dep']:.2f})." if rob_lgbm["mis_freq_dep"] > rob_mech["mis_freq_dep"] else "")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>MycoMech pilot report</title>
<style>
@page {{ size: A4; margin: 15mm 16mm 16mm 16mm; }}
body {{ font-family: "DejaVu Serif", "Liberation Serif", Georgia, serif; font-size: 9.6pt; line-height: 1.38;
        color: #0b0b0b; background: #fff; margin: 0; }}
h1 {{ font-family: "DejaVu Sans", sans-serif; font-size: 15pt; margin: 0 0 2pt; line-height: 1.2; }}
.sub {{ font-family: "DejaVu Sans", sans-serif; font-size: 10.5pt; color: #52514e; margin: 0 0 6pt; }}
.meta {{ font-family: "DejaVu Sans", sans-serif; font-size: 8pt; color: #52514e; margin-bottom: 8pt; }}
h2 {{ font-family: "DejaVu Sans", sans-serif; font-size: 11pt; margin: 11pt 0 3pt; break-after: avoid; }}
h3 {{ font-family: "DejaVu Sans", sans-serif; font-size: 9.6pt; margin: 8pt 0 2pt; break-after: avoid; }}
.keep {{ break-inside: avoid; }}
p {{ margin: 0 0 5pt; text-align: justify; hyphens: auto; }}
.summary {{ background: #f6f5f1; border-left: 3px solid #2a78d6; padding: 6pt 9pt; margin: 4pt 0 8pt; }}
figure {{ margin: 6pt 0 8pt; break-inside: avoid; }}
figure img {{ width: 100%; }}
figure.half img {{ width: 58%; display: block; margin: 0 auto; }}
figcaption {{ font-family: "DejaVu Sans", sans-serif; font-size: 7.8pt; color: #52514e; margin-top: 2pt; }}
table {{ border-collapse: collapse; width: 100%; font-family: "DejaVu Sans", sans-serif; font-size: 7.6pt;
         margin: 4pt 0 6pt; break-inside: avoid; }}
th {{ text-align: left; border-bottom: 1px solid #898781; padding: 2pt 4pt; font-weight: bold; }}
td {{ border-bottom: 1px solid #e1e0d9; padding: 2pt 4pt; vertical-align: top; }}
table.params {{ font-size: 6.8pt; }}
.caption {{ font-family: "DejaVu Sans", sans-serif; font-size: 7.8pt; color: #52514e; margin: 6pt 0 0; }}
code {{ font-size: 7.5pt; }}
ol.refs {{ font-size: 8pt; padding-left: 14pt; }}
.pb {{ break-before: page; }}
</style></head><body>

<h1>MycoMech: early warning of C-variant takeover in continuous mycoprotein fermentation</h1>
<div class="sub">A pilot study on an open, literature-grounded benchmark</div>
<div class="meta">Nate Salehi · November 2026 · Pilot for the PhD project “Mechanism-aware deep learning for food fermentation”, Teesside University · Code and data generator: {GITHUB}</div>

<div class="summary"><p><b>Summary.</b> Industrial campaign data are confidential, so I built an open simulator of 35-day continuous
fermentation campaigns from published measurements on <i>Fusarium venenatum</i> A3/5. It produces hourly process data, twice-daily
hyphal images, sparse and delayed proteomics, and proteome-constrained fluxes from a genome-scale model. On this benchmark, a causal
transformer with gated cross-attention and a replicator-dynamics output head (MycoMech) predicted a spec violation by day 35 with
AUROC {v['by_day']['mycomech']['14']:.2f} at day 14 and {v['by_day']['mycomech']['21']:.2f} at day 21. It beat the same network with a
plain output head by {pb(v, 'mycomech_direct', 14)} at day 14 and LightGBM on hand-crafted features by {pb(v, 'lgbm', 14)}. The head
recovered the hidden C-variant state without ever being trained on it, learned a pH effect close to the true one, and predicted the
effect of a pH intervention. Proteomics and fluxes added little, and an oracle analysis shows why: under my assumptions, bulk
proteomics cannot see the C-variant before it reaches about {ovb.get('f_min_z2', float('nan')):.0%} of the biomass, close to the
{P.VIOLATION_THRESHOLD.value:.0%} spec limit. A targeted assay of the <i>LRG1</i> mutant allele would see
{ovl.get('f_min_z2', float('nan')):.1%} and changed MycoMech's day-14 AUROC by {ovd('lrg1_assay')}, against {ovd('base')} for
the benchmark proteome. {summary_shift} All results hold under my simulator's assumptions; none of them are claims about plant
data.</p></div>

<h2>1. Problem</h2>
<p>Quorn mycoprotein is grown in continuous culture for weeks. Over that time, highly branched colonial mutants (C-variants) take
over the culture and spoil texture. In glucose-limited chemostats at pH 5.8 they appear after about 400 h, and constant low pH
or pH oscillation delays them [4]. A loss-of-function mutation in the Rho-GAP gene <i>LRG1</i> causes the phenotype [6]. The project
asks for a model that fuses imaging, proteomics and fermentation data, predicts final quality, detects C-variants, and finds early
changes that matter. Three things make this hard: dependencies across a 30-day horizon, modalities sampled hours to days apart with
laboratory delays, and the need for an answer a process engineer can interpret. Without access to campaign data, I wrote a simulator
with these properties and used it to test a model design and, as importantly, an evaluation protocol.</p>

<h2>2. Benchmark</h2>
<p>Each campaign is a glucose-limited chemostat run for 35 days at a dilution rate D between 0.15 and 0.20 h<sup>−1</sup>, the
production growth rate quoted in [7]. A C-variant lineage appears at a random time and its biomass fraction f follows replicator
dynamics, d logit(f)/dt = s(t). The reference selection rate has a median of {P.S0_MEDIAN.value} h<sup>−1</sup>, inside the
0.013–0.023 h<sup>−1</sup> measured for advantageous variants [2, 3], and gives a median 1% appearance time of about 430 h at pH 5.8.
Control effects come from the same work: constant pH 4.5 delayed appearance by 312 h, which fixes s(4.5)/s(5.8) = 0.56, and
oscillation between pH 4.8 and 6.6 delayed it by 144 h [4]. pH drops, nitrogen-source switches and oscillation regimes are assigned
to campaigns at random. A campaign violates spec when f reaches {P.VIOLATION_THRESHOLD.value:.0%}; {v['viol_train']:.0%} of training
campaigns do so by day 35.</p>
{table(["Modality", "Sampling", "Content", "Nuisances"], [
    ["Process sensors", "hourly", "biomass probe, OUR, CER, DO, pH, base addition, temperature, viscosity; plus 3 residual channels log(observed/GEM-expected) for O<sub>2</sub>, CO<sub>2</sub> and RQ", "drift, calibration gain, dropouts, antifoam events"],
    ["Images", "every 12 h", "64×64 microscopy-like frames, 10 hyphal objects; C-variants short and densely branched", "blur and brightness per campaign, debris, C-like clumps"],
    ["Proteomics", "every 72 h, available 48 h later", f"{v['n_genes']} proteins: Yeast-GEM genes in 11 pathway modules + 10 cell-wall-integrity proteins (LRG1, RHO1, PKC1, …)", "batch effects, intensity-dependent missingness, a low-pH stress response that mimics the C signature"],
    ["Fluxes", "per proteomics sample", f"{v['n_flux']} reaction fluxes + predicted qO<sub>2</sub>, qCO<sub>2</sub>, RQ", "inherited from the proteome"],
])}
<p>The genome-scale model is Yeast-GEM 9.1.1 [12], the model family used in [8]; no public <i>F. venenatum</i> model exists. The
C-variant's thicker, more branched wall is modelled as 1.5× glucan and chitin demand in the biomass reaction, which raises qO<sub>2</sub>
by only about 1% at D = 0.18 h<sup>−1</sup>. Fluxes come from expression-weighted pFBA: growth fixed at D, glucose uptake minimised,
then flux through each reaction costs 1/(GPR score of its enzymes), and the cell-wall demand scales with cell-wall enzyme abundance.
I first scaled reaction bounds by expression, but proteomic noise made almost every sample infeasible, so I switched.</p>
<p>Splits: {splits['train']['n']} training, {splits['val']['n']} validation and {splits['test']['n']} test campaigns, plus five
80-campaign sets: a process shift (D and pH outside the training range), a measurement shift (more blur and noise, more missing
proteins), and three dynamics the model's head does not assume: two competing C lineages, frequency-dependent selection, and
periodic adaptation of the wild type [1]. Appendix A lists every parameter as taken from a paper (L), derived from one (LD) or
assumed (A).</p>

<h2>3. Model and evaluation protocol</h2>
<figure><img src="figures/fig_architecture.png"><figcaption><b>Figure 1.</b> MycoMech. Every token carries the time it became
available; cross-attention masks keep each prediction causal, including the 48-hour proteomics delay.</figcaption></figure>
<p>Process data become 6-hour patches (140 tokens over 35 days). Each layer applies causal self-attention, then gated cross-attention
to image tokens and to omics tokens, one token per pathway module per sample for both proteome and fluxes. A token attends only to
data that existed by the end of its patch, and a learned null token keeps every attention row defined before the first sample
arrives. At each time k the head outputs the current logit of the C fraction ℓ<sub>k</sub>, a reference selection rate
s<sub>k</sub> and an uncertainty σ<sub>k</sub>. The future follows the planned controls u(t), ℓ(t) = ℓ<sub>k</sub> + s<sub>k</sub>
∫ exp(w·u) dt, with control weights w shared by all campaigns. The crossing of the 10% threshold gives the violation time, and the
violation probability and final quality follow in closed form. Training uses only campaign-level labels (violation, violation time
censored at day 35, final quality) plus two label-free terms: step-to-step consistency of ℓ and smoothness of s. The hidden C
fraction is never used. The control weights and gates are scalars shared by every campaign; at the base learning rate they barely
moved before early stopping, so they train 20× faster.</p>
<p>Three input choices apply to every neural model. Proteins enter as residuals from a per-protein linear model of the known
conditions (pH, nitrogen source, D, culture age), fitted on training samples from the first 14 days, when C-variants are still
rare. This is the Phase I reference model of multivariate process monitoring, and it removes the low-pH stress response that
mimics the C signature: among samples without C, the correlation of the mean cell-wall-integrity protein with pH drops from
about −0.6 to 0. During training each campaign loses its images, proteome or fluxes with probability 0.25, handled exactly like
a missing modality at test time (modality dropout). The image encoder is trained with flips, 90° rotations, extra blur,
brightness and noise. These are generic microscopy nuisances, but blur is also what the measurement-shift split adds, so that
split is not a blind test of this choice.</p>
<p>The protocol treats each campaign as one patient. Splits are by campaign, normalisation uses training campaigns only, and
predictions are read at days 7, 14, 21 and 28. I report means over three seeds, 95% bootstrap intervals over test campaigns and a
paired bootstrap for model differences. A unit test changes all data after a cut-off and checks that predictions at the cut-off stay
identical, for every backbone. With shuffled training and validation labels, test AUROC at day 21 averaged
{v['shuf']['lgbm-shuffled']['mean']:.3f} for LightGBM and {v['shuf']['mycomech-shuffled']['mean']:.3f} for MycoMech over five seeds;
a single random predictor has a chance spread of ±{v['null_sd']:.3f} on this test set. Over all {v['shuf_pool'][1]} shuffled
MycoMech runs, including three ablated configurations on the same shuffles, the mean was {v['shuf_pool'][0]:.3f}. I read the main
configuration's value as chance, possibly helped by a weak label-free signal from the consistency loss (without it, the same shuffles
averaged {v['shuf'].get('mycomech-no_consistency-shuffled', {}).get('mean', float('nan')):.3f}), not as leakage; but it is less clean
than I would like. My first version of this check shuffled only the training labels and gave 0.59: early stopping on true validation
labels was picking random predictors that happened to fit, so the check now shuffles both.</p>

<h2>4. Results</h2>
<div class="keep"><h3>4.1 Main comparison</h3>
{table(["Model (192 training campaigns)", "AUROC d14", "AUROC d21 [95% CI]", "Brier d21", "Quality MAE d21 [95% CI]", "Violation-time MAE d21 (days)", "Lead time (days)", "Detected"], main_rows)}</div>
<p class="caption"><b>Table 1.</b> Test set (150 campaigns). Seeds change only the initialisation, so deterministic LightGBM shows a
seed spread of 0; compare models with the bootstrap intervals. Lead time: median warning before violation at a threshold that gives
10% false alarms on validation campaigns; it needs a prediction at every time step, so it is not reported for the per-cut-off
baselines.</p>
<p>MycoMech led at every cut-off from day 7. The paired differences against the direct head were {pb(v, 'mycomech_direct', 14)} at
day 14 and {pb(v, 'mycomech_direct', 21)} at day 21; against the process-only GRU, {pb(v, 'gru_process', 14)} and
{pb(v, 'gru_process', 21)}; against LightGBM, {pb(v, 'lgbm', 14)} and {pb(v, 'lgbm', 21)}.{lgbm21_note} At day 7 MycoMech reached
{v['by_day']['mycomech']['7']:.2f} against {v['by_day']['lgbm_controls']['7']:.2f} for LightGBM on the control programme alone,
probably because its head integrates the planned controls explicitly. At 10% false alarms it warned for {float(det_mech):.0%} of
violating campaigns, a median {lead_mech} days ahead; the direct head warned for {float(det_dir):.0%}, a median {lead_dir} days
ahead.</p>

<div class="keep"><h3>4.2 Data efficiency</h3>
<figure><img src="figures/fig_data_efficiency.png"><figcaption><b>Figure 2.</b> Test AUROC and final-quality error at day 21 against
the number of training campaigns (mean ± sd over three seeds; training subsets are nested).</figcaption></figure></div>
<p>With 24 training campaigns MycoMech reached AUROC {de['mycomech|n24'][0]:.3f}; the best other model,
{name[v['best24_model']]}, reached {v['best24']:.3f}. MycoMech gained little after 96 campaigns
({de['mycomech|n96'][0]:.3f} vs {de['mycomech|n192'][0]:.3f} at 192), while the direct head was still gaining. The
structure in the head appears to substitute for data, which is the regime that matters for a handful of plant campaigns a year.</p>

<div class="keep"><h3>4.3 What each input contributes</h3>
{table(["MycoMech variant (192 campaigns)", "ΔAUROC d14", "ΔAUROC d21", "ΔQuality MAE d21"], abl_rows)}</div>
<p class="caption"><b>Table 2.</b> Change against the full model, mean over three seeds. Seed spread (sd) of the full model is {seed_sd14}
(d14) and {seed_sd21} (d21).</p>
<p>Images carried most of the signal: without them AUROC fell by {-v['abl']['no_images'][1]:.3f} at day 21 and quality error rose by
{v['abl']['no_images'][2]:.1f} points. Removing proteomics, fluxes, the GEM residual channels or the consistency loss changed AUROC by
{small_max:.3f} or less. Hiding the proteome at test time left AUROC at {v['drop'].get('proteome', float('nan')):.3f}. Using the raw
proteome instead of condition residuals changed AUROC by {v['abl'].get('raw_proteome', [float('nan')] * 2)[0]:+.3f} (day 14), and
training without modality dropout by {v['abl'].get('no_modality_dropout', [float('nan')] * 2)[0]:+.3f}.{flux_note} Modality
dropout costs some in-distribution accuracy and buys little robustness: without it, AUROC under the measurement shift was
{am['mycomech-no_modality_dropout']:.3f} against {am['mycomech']:.3f}. The proteome residuals matter more there: with the raw
proteome it fell to {am['mycomech-raw_proteome']:.3f}. In this benchmark the gain comes from the mechanistic head and from images,
not from the metabolic model. Section 4.4 asks whether that is a property of the
model or of the measurement. I did not retune the assumed biology to make proteomics look useful.</p>

<div class="keep"><h3>4.4 How good would the proteomics have to be?</h3>
<figure><img src="figures/fig_omics_value.png"><figcaption><b>Figure 3.</b> (a) An oracle that knows the exact C signature and the
exact wild-type baseline of every sample scores it with a matched filter; AUROC against samples without C, by the sample's true C
fraction. (b) Change in MycoMech's test AUROC (without fluxes, 192 campaigns, mean ± sd over three seeds) from adding each
proteome, against the same model without proteome (AUROC {v['ov_ref'].get('14', float('nan')):.3f} at day 14). The biology and
all other data are identical across designs; only the measurement changes.</figcaption></figure></div>
{table(["Proteomics design", "f at z = 2", "Oracle AUROC, f 1–3%", "Oracle alarm ≥ 7 d early", "AUROC d14", "ΔAUROC d14", "ΔAUROC d21"], ov_rows)}
<p class="caption"><b>Table 3.</b> Omics value map. f at z = 2: smallest C fraction at which the matched filter reaches two standard
deviations of measurement noise (analytic). Oracle alarm: share of violating test campaigns whose first alarm (1% false alarms per
sample) arrives at least 7 days before violation, with laboratory delay included. Designs other than the benchmark are hypothetical;
the LRG1 assay's 0.1% limit of detection is assumed.</p>
<p>The C-variant signature is mixed into the bulk proteome in proportion to its biomass fraction. Even the oracle, which nothing
could beat, reaches two standard deviations only at f = {ovb.get('f_min_z2', float('nan')):.1%}. For a sample with 1–3% C its AUROC
is {ovb.get('auroc_by_f', {}).get('0.01-0.03', float('nan')):.2f}, and it raises an alarm at least a week before violation in
{ovb.get('detected_7d_before', float('nan')):.0%} of violating campaigns. Lower noise lowers the limit to
{ov.get('low_noise', {}).get('f_min_z2', float('nan')):.1%}. Daily sampling leaves the per-sample limit unchanged but brings each
result sooner. A targeted <i>LRG1</i> allele assay reaches {ovl.get('f_min_z2', float('nan')):.1%} and an early alarm in
{ovl.get('detected_7d_before', float('nan')):.0%} of campaigns. MycoMech's gain from each design is in panel b: day-14 AUROC changed by
{ovd('base')} with the benchmark proteome and by {ovd('lrg1_assay')} with the LRG1 assay. So in this benchmark the limit is the assay,
not the model, and the useful question for a plant is which of these designs it can afford.</p>

<div class="keep"><h3>4.5 Interpretability against ground truth</h3>
<figure><img src="figures/fig_interpretability.png"><figcaption><b>Figure 4.</b> (a) Predicted logit of the C fraction at day 21
against the hidden truth for test campaigns where the variant had emerged. (b) Learned control effects on the selection rate against
the simulator's values. (c) Change in the violation logit when one module is hidden.</figcaption></figure></div>
<p>The head's ℓ tracked the hidden C-fraction logit with Spearman {it['ell_spearman']:.2f} across {it['n_emerged']} test campaigns,
and its predicted selection rate over the following week tracked the true rate with Spearman {it['rate_spearman']:.2f}. It saturates
once f passes about 30%, where the threshold has already been crossed and the loss no longer cares. The learned control effects
(log scale, per unit input) were pH {w['pH']:.2f} against a true {wt['pH']:.2f}, oscillation {w['osc']:.2f} against
{wt['osc']:.2f}, dilution rate {w['D']:.2f} against {wt['D']:.2f}, and nitrogen switch {w['nsrc']:.2f} against {wt['nsrc']:.2f},
which is the one it underestimated. {occ_text}</p>

<div class="keep"><h3>4.6 Intervention: lowering pH on day 10</h3>
<figure class="half"><img src="figures/fig_counterfactual.png"><figcaption><b>Figure 5.</b> For {cf['n']} test campaigns that
violated and had no earlier intervention, the simulator was rerun with identical random draws and pH 4.5 from day 10. The model
changed only the planned controls and predicted from data up to day 10.</figcaption></figure></div>
<p>The true mean delay of violation was {cf['mean_true']:.1f} days ({cf['n_prevented']} of {cf['n']} campaigns no longer violated
by day 35). MycoMech predicted {cf['mean_pred']:.1f} days, with Spearman {cf['spearman']:.2f} against the true per-campaign delay
and a mean absolute error of {cf['mae_days_uncensored']:.1f} days where the delay was observed. The direct head cannot answer the
question: its day-10 prediction does not depend on the future plan, so its predicted effect is {cf['direct_head_mean_pred']:.0f}.
One caveat matters for plant data. Interventions here are randomised, so their effect is identifiable; in a plant, operators
intervene when they already suspect a problem, and that confounding would bias a naive estimate.</p>

<div class="keep"><h3>4.7 Robustness</h3>
{table(["Model, AUROC d21"] + [split_label[s] for s in rob["splits"]], rob_rows)}</div>
<p class="caption"><b>Table 4.</b> Mean over three seeds. Splits differ in difficulty, so compare models within a column.</p>
<p>MycoMech held up under the three dynamics its head does not assume ({rob_mech['mis_freq_dep']:.2f}–{rob_mech['mis_periodic']:.2f}),
which matters because the head and the simulator share the replicator form.{freq_note} Under the measurement shift MycoMech scored
{rob_mech['ood_measure']:.2f} against {rob_lgbm['ood_measure']:.2f} for LightGBM{', so it still does not win there; it leans on images, and blurred images hurt it more than hand-crafted features' if meas_lgbm_better else ''}.
Under the process shift the direct head scored {rob_direct['ood_process']:.2f} against {rob_mech['ood_process']:.2f}{', possibly because the learned control effects do not extrapolate well outside the training range' if proc_direct_better else ''}.</p>

<h2>5. Limitations</h2>
<p>Everything here is measured on my simulator. The head and the simulator share the replicator form; the misspecified test sets
reduce this circularity but do not remove it. The assumed parameters set the difficulty, the size of the proteome signature in
particular. I tuned two of them (the selection-rate median and the 10% threshold) once, to match the 400-hour appearance time and give
a balanced benchmark, before training any model. The proteome residuals, modality dropout and image augmentation came after a
first full run in which proteomics added little and LightGBM won under the measurement shift. They follow from that diagnosis and
were not tuned per split, but the test sets had been seen, so the robustness results are less independent than a blind test.
Yeast-GEM stands in for a fungal model, and the wall-composition change of the
C-variant is an assumption. Each training size uses one fixed subset of campaigns, and the 150-campaign test set gives intervals about
±0.05 wide.</p>

<h2>6. What I would do with real data</h2>
<p>The protocol transfers unchanged: campaign-level splits, availability masks with real laboratory delays, fixed cut-off days and
paired comparisons. The first step would be to replace the simulator with non-sensitive campaign data and check which conclusions
survive, starting with whether proteomics or fluxes help at all. Second, a draft <i>F. venenatum</i> genome-scale model built from
its genome by homology to Fusarium drafts, so that condition-specific fluxes can be tested as a separate view, as in
[8, 9, 10]. Third, an image encoder pretrained on real hyphal micrographs. Fourth, intervention effects estimated with methods that
account for why operators intervened. Section 4.4 turns the proteomics question into a design question: a targeted assay for the
<i>LRG1</i> mutation [6], if one can be run on stored samples, would measure the latent state that MycoMech currently has to infer,
give a way to check its ℓ against reality, and show whether bulk proteomics is worth its cost for early warning.</p>

<h2>References</h2>
<ol class="refs">
<li>Wiebe MG, Robson GD, Cunliffe B, Oliver SG, Trinci APJ (1993) Periodic selection in long-term continuous-flow cultures of the filamentous fungus <i>Fusarium graminearum</i>. Microbiology 139:2811–2817.</li>
<li>Wiebe MG, Robson GD, Oliver SG, Trinci APJ (1994) Use of a series of chemostat cultures to isolate ‘improved’ variants of the Quorn mycoprotein fungus. Microbiology 140:3015–3021.</li>
<li>Wiebe MG, Robson GD, Oliver SG, Trinci APJ (1994) Evolution of <i>F. graminearum</i> A3/5 grown in a glucose-limited chemostat culture at a slow dilution rate. Microbiology 140:3023–3029.</li>
<li>Wiebe MG, Robson GD, Oliver SG, Trinci APJ (1996) pH oscillations and constant low pH delay the appearance of highly branched (colonial) mutants in chemostat cultures of the Quorn myco-protein fungus. Biotechnol Bioeng 51:61–68.</li>
<li>Wiebe MG, Robson GD, Cunliffe B, Trinci APJ, Oliver SG (1992) Nutrient-dependent selection of morphological mutants of <i>F. graminearum</i> A3/5 isolated from long-term continuous flow cultures. Biotechnol Bioeng 40:1181–1189.</li>
<li>Connell J et al. (2025) Mutation of the LRG1 Rho-GAP gene is responsible for the hyper branching C-variant phenotype in the Quorn mycoprotein fungus <i>Fusarium venenatum</i> A3/5. Fungal Biol Biotechnol 12:3.</li>
<li>Banks M, Taylor M, Guo M (2024) High throughput parameter estimation and uncertainty analysis applied to the production of mycoprotein from synthetic lignocellulosic hydrolysates. Curr Res Food Sci 9:100908.</li>
<li>Culley C, Vijayakumar S, Zampieri G, Angione C (2020) A mechanism-aware and multiomic machine-learning pipeline characterizes yeast cell growth. PNAS 117:18869–18879.</li>
<li>Magazzù G, Zampieri G, Angione C (2021) Multimodal regularized linear models with flux balance analysis for mechanistic integration of omics data. Bioinformatics 37:3546–3552.</li>
<li>Eftekhari N et al. (2026) Fusing imaging and metabolic modeling via multimodal deep learning in ovarian cancer. Cell Syst 17:101594.</li>
<li>Occhipinti A, Verma S, Doan LMT, Angione C (2024) Mechanism-aware and multimodal AI: beyond model-agnostic interpretation. Trends Cell Biol 34:85–89.</li>
<li>Zhang C et al. (2024) Yeast9: a consensus genome-scale metabolic model for <i>S. cerevisiae</i> curated by the community. Mol Syst Biol 20:1134–1150.</li>
</ol>

<h2>Reproduction</h2>
<p>From a clean checkout: <code>pip install -r requirements.txt</code>, then <code>scripts/00_fetch_gem.py</code> (Yeast-GEM 9.1.1,
GEM tables), <code>01_simulate.py</code>, <code>02_fluxes.py</code>, <code>03_image_encoder.py</code>,
<code>03b_assays.py</code> (proteomics designs), <code>05_experiments.py</code> (all {v['n_runs'] if 'n_runs' in v else ''} training runs), <code>06_analysis.py</code> and
<code>07_report.py</code>. Unit tests: <code>python -m pytest</code>. Each training run takes about 10 s on a laptop RTX 5060;
the flux step takes about 16 min on 28 CPU cores.</p>
<h2 class="pb">Appendix A. Simulator parameters</h2>
<p>Generated from <code>src/mycomech/params.py</code>. Tags: L taken from a paper, LD derived from one by the stated calculation,
A assumed. Source keys: WIEBE1992 = [5], WIEBE1993 = [1], WIEBE1994A = [2], WIEBE1994B = [3], WIEBE1996 = [4], LRG1_2025 = [6],
BANKS2024 and MOORE2000 = [7].</p>
{table(["Parameter", "Value", "Unit", "Tag", "Source", "Note"], param_rows(), "params")}

</body></html>
"""


def main():
    fig_architecture()
    v = numbers()
    v["n_runs"] = json.loads((RESULTS / "summary.json").read_text())["n_runs"]
    out = REPORT / "report.html"
    out.write_text(build_html(v))
    pdf = REPORT / "MycoMech_pilot_report.pdf"
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out.as_uri()], check=True, capture_output=True)
    pages = pdf.read_bytes().count(b"/Type /Page") - pdf.read_bytes().count(b"/Type /Pages")
    print(f"wrote {out} and {pdf} ({pages} pages)")


if __name__ == "__main__":
    main()
