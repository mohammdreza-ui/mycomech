<div align="center">

<img src="docs/assets/banner.svg" width="100%" alt="MycoMech: early warning of C-variant takeover in continuous mycoprotein fermentation">

<br>

![Python](https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![COBRApy](https://img.shields.io/badge/COBRApy-Yeast--GEM%209.1.1-2a78d6?style=flat-square)
![LightGBM](https://img.shields.io/badge/baseline-LightGBM-9acd32?style=flat-square)
![Tests](https://img.shields.io/badge/unit%20tests-34-1baf7a?style=flat-square)
![Runs](https://img.shields.io/badge/training%20runs-160-8b5cf6?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-52514e?style=flat-square)

**[📄 Pilot report (PDF)](report/MycoMech_pilot_report.pdf)** &nbsp;·&nbsp;
**[📊 Results tables](results/tables.md)** &nbsp;·&nbsp;
**[🧪 Every simulator parameter, with its source](src/mycomech/params.py)** &nbsp;·&nbsp;
**[⚡ Quick start](#-quick-start)**

</div>

<br>

Quorn mycoprotein is grown for weeks in continuous culture. Over that time, a highly branched mutant of
*Fusarium venenatum*, the **C-variant**, slowly takes over the fermenter and ruins the texture of the product.

This repository asks one question:

<div align="center">

### *How early can we see it coming, and what would delay it?*

</div>

> [!NOTE]
> Pilot study for the PhD project *Mechanism-aware deep learning for food fermentation* (Teesside University).
> **All results come from a simulator, not from plant data.** The simulator is open precisely so that its
> assumptions can be argued with.

<br>

<table>
<tr>
<td align="center" width="25%">
<h1>0.81</h1>
<b>AUROC on day 14</b><br>
<sub>violation by day 35, predicted three weeks out<br>(LightGBM: 0.58)</sub>
</td>
<td align="center" width="25%">
<h1>17&nbsp;d</h1>
<b>median early warning</b><br>
<sub>at 10% false alarms<br>(same network, plain head: 4 d)</sub>
</td>
<td align="center" width="25%">
<h1>+0.107</h1>
<b>ΔAUROC from the head alone</b><br>
<sub>paired bootstrap, day 14<br>95% CI +0.035 to +0.183</sub>
</td>
<td align="center" width="25%">
<h1>4.7&nbsp;d</h1>
<b>predicted "what if" delay</b><br>
<sub>pH → 4.5 on day 10<br>(simulator truth: 6.3 d)</sub>
</td>
</tr>
</table>

<details>
<summary><b>📑 Contents</b></summary>

- [What is in here](#-what-is-in-here)
- [The idea in one equation](#-the-idea-in-one-equation)
- [Results](#-results)
- [The benchmark](#-the-benchmark)
- [How good would the proteomics have to be?](#-how-good-would-the-proteomics-have-to-be)
- [Gallery](#-gallery)
- [What did not work](#-what-did-not-work)
- [Evaluation protocol](#-evaluation-protocol)
- [Quick start](#-quick-start)
- [Limitations and next steps](#-limitations-and-next-steps)
- [Citation](#-citation)

</details>

---

## 🧭 What is in here

<table>
<tr>
<td width="33%" valign="top">

### 🧫 An open benchmark
Industrial campaign data are confidential. So there is a simulator of **1,010 35-day chemostat campaigns**
built from published measurements: hourly sensors, hyphal images, delayed proteomics and genome-scale-model fluxes.

</td>
<td width="33%" valign="top">

### 🧠 MycoMech
A causal transformer that fuses all four data types. Its output head is a **population-genetics equation**
rather than a black box, so its internal state means something physical.

</td>
<td width="33%" valign="top">

### 🔒 A leak-free protocol
Campaign-level splits, data-availability masks, paired bootstrap comparisons, **misspecified test worlds** and a
shuffled-label check.

</td>
</tr>
</table>

<p align="center"><img src="report/figures/fig_architecture.png" width="900" alt="MycoMech architecture"></p>

---

## 🧮 The idea in one equation

A black-box head maps features straight to a probability. MycoMech's head predicts three quantities at every 6-hour
step *k*:

| Symbol | Meaning |
|:---:|---|
| ℓₖ | the logit of the C-variant fraction now |
| sₖ | its selection rate |
| σₖ | the model's uncertainty |

The future then follows **replicator dynamics** under the planned process controls *u(t)*: pH, nitrogen source,
pH oscillation and dilution rate.

$$
\ell(t) \;=\; \ell_k \;+\; s_k \int_{t_k}^{t} \exp\big(\mathbf{w}^\top u(\tau)\big)\,d\tau
$$

The violation time, the violation probability and the final quality then follow in closed form. The
control-effect weights **w** are shared by all campaigns and learned from data. Three things come out of this
for free:

| | Property | Why it matters |
|:---:|---|---|
| 📉 | **Data efficiency** | The growth law is built in, so the network only has to estimate the current state. It is the best model at every training size. |
| 🔍 | **Interpretability** | ℓ and s are physical quantities, which can be checked against ground truth. |
| 🔀 | **Counterfactuals** | Change the planned control programme *u(t)* and the forecast changes with it. |

---

## 📊 Results

Test set: 150 held-out campaigns. Models are trained on 192 campaigns, with 3 seeds and 95% bootstrap intervals.

| | **MycoMech** | Same network, plain head | LightGBM, hand-crafted |
|---|:---:|:---:|:---:|
| **AUROC, spec violation by day 35, predicted on day 14** | **0.81** | 0.70 | 0.58 |
| AUROC, predicted on day 21 | **0.86** | 0.81 | 0.82 |
| Median early warning at 10% false alarms | **17 days** | 4 days | n/a |
| AUROC with only 24 training campaigns (day 21) | **0.78** | 0.68 | 0.64 |
| AUROC under a measurement shift (blur, noise, missing proteins) | **0.88** | 0.83 | 0.81 |

<p align="center"><img src="report/figures/fig_auroc_by_day.png" width="760" alt="AUROC by prediction day"></p>

**🎯 What the mechanistic head adds.** On identical resampled test campaigns:

| MycoMech minus … | Day | ΔAUROC | 95% CI |
|---|:---:|:---:|:---:|
| same network, plain head | 14 | **+0.107** | +0.035 to +0.183 |
| LightGBM, hand-crafted | 14 | **+0.226** | +0.135 to +0.320 |
| LightGBM, hand-crafted | 21 | +0.036 | includes zero |

**🔬 It learns the hidden biology without being shown it.** Training uses only campaign-level outcomes. The model
still recovers:

- the hidden C-variant fraction (Spearman **0.78** with the truth);
- the effect of pH on selection (**0.25**, against a true 0.34).

**🔮 It answers "what if".** Ask it on day 10 what happens if the pH drops to 4.5. It predicts a **4.7-day** delay
of the violation. Rerunning the simulator with identical random draws gives **6.3 days**. A plain output head cannot
answer this question at all.

<details>
<summary><b>All eight models compared</b></summary>

| Model | What it is |
|---|---|
| **MycoMech** | causal transformer over 6-h process patches, gated cross-attention to image and omics tokens, replicator head |
| MycoMech, direct head | same backbone, plain MLP outputs (isolates the head) |
| Early-fusion transformer | latest image/omics features concatenated to each process token |
| GRU, process only | no images, no omics |
| MLP, concatenated views | late fusion in the style of multiview omics models |
| LightGBM, hand-crafted | per-cut-off features from every modality |
| LightGBM, controls only | the planned control programme alone (how much is predictable from the plan) |
| Constant | base rate |

Full numbers, ablations and robustness splits: [`results/tables.md`](results/tables.md).
</details>

---

## 🧫 The benchmark

```mermaid
flowchart LR
    A["📚 Literature<br/>Wiebe et al. 1992-96<br/>LRG1 (2025)<br/>Banks et al. 2024"] --> B["⚗️ Two-strain chemostat<br/>replicator dynamics<br/>random emergence<br/>randomised interventions"]
    B --> C["📈 Process sensors<br/>hourly, 8 channels"]
    B --> D["🔬 Hyphal images<br/>every 12 h"]
    B --> E["🧬 Proteomics<br/>every 72 h, +48 h lab delay"]
    E --> F["🕸️ Yeast-GEM 9.1.1<br/>expression-weighted pFBA"]
    C & D & E & F --> G["🧠 MycoMech"]
```

| Modality | Sampling | What is in it | Deliberate nuisances |
|---|---|---|---|
| **Process** | hourly | biomass, OUR, CER, DO, pH, base, temperature, viscosity, plus 3 GEM residual channels | drift, calibration gain, dropouts, antifoam |
| **Images** | every 12 h | 64×64 procedural micrographs; C-variants are short and densely branched | blur, brightness, debris, C-like clumps |
| **Proteomics** | every 72 h, available 48 h later | 183 proteins: Yeast-GEM genes in 11 pathways + 10 cell-wall-integrity proteins (LRG1, RHO1, PKC1, …) | batch effects, missing-not-at-random values, a low-pH stress response that mimics the C signature |
| **Fluxes** | per proteomics sample | 64 reaction fluxes from proteome-weighted pFBA | inherited from the proteome |

Every number in the simulator lives in [`params.py`](src/mycomech/params.py) with a tag:

| Tag | Meaning |
|:---:|---|
| ![L](https://img.shields.io/badge/L-literature-1baf7a?style=flat-square) | taken from a paper |
| ![LD](https://img.shields.io/badge/LD-derived-2a78d6?style=flat-square) | derived from one, with the calculation stated |
| ![A](https://img.shields.io/badge/A-assumed-eda100?style=flat-square) | assumed |

For example, a constant pH of 4.5 delayed C-variants by 312 h in Wiebe et al. (1996), which fixes
s(4.5)/s(5.8) = 400/712. The report's appendix table is generated from this file, so the two can never drift apart.

**🌍 Six test worlds.** Besides the in-distribution test set there are five more, each with 80 campaigns:

| World | What changes |
|---|---|
| `ood_process` | D and pH outside the training range |
| `ood_measure` | worse images, noisier proteomics |
| `mis_two_lineage` | two competing C lineages |
| `mis_freq_dep` | frequency-dependent selection |
| `mis_periodic` | periodic adaptation of the wild type |

The last three use dynamics the model's head does **not** assume. They are the answer to the obvious question:

> *"Didn't the model just learn your simulator?"*

---

## 🧬 How good would the proteomics have to be?

This is the most interesting result, and it started as a disappointment: **proteomics added almost nothing**.
Instead of tuning the biology until it did, I asked what *any* model could extract.

An **oracle** knows the exact C-variant signature and the exact wild-type baseline of every sample, and scores the
sample with a matched filter. Nothing can beat it. The analysis was then repeated on the same simulated campaigns
under hypothetical measurement designs: lower noise, daily sampling, and a targeted assay of the *LRG1* mutant
allele.

<p align="center"><img src="report/figures/fig_omics_value.png" width="900" alt="Omics value map"></p>

| Proteomics design | Oracle sees C at | Oracle alarm ≥ 7 days early | MycoMech ΔAUROC d14 from adding it |
|---|:---:|:---:|:---:|
| **Benchmark**: every 72 h, noise 0.25 log2 | 9.4% of biomass | 11% of campaigns | +0.031 |
| Every 72 h, noise 0.10 | 4.8% | 4% | +0.023 |
| Daily, 24 h delay | 9.4% | 15% | +0.013 |
| Daily, noise 0.10 | 4.8% | 19% | +0.020 |
| **+ LRG1 allele assay** (0.1% detection limit, assumed) | **0.2%** | **56%** | **+0.049** |

> [!IMPORTANT]
> The spec limit is 10%. Under these assumptions, bulk proteomics sees the C-variant only when it is already almost
> too late. **The limit is the assay, not the model.** For a plant, the useful question is therefore *which
> measurement is worth paying for*. The causal gene is now known (Connell et al. 2025), which makes a targeted assay
> a realistic option.

---

## 🖼️ Gallery

<table>
<tr>
<td width="50%"><img src="report/figures/fig_data_efficiency.png" alt="Data efficiency"><br><sub><b>Data efficiency.</b> MycoMech leads at every training size; the plain head stays behind at every size.</sub></td>
<td width="50%"><img src="report/figures/fig_counterfactual.png" alt="Counterfactual"><br><sub><b>Counterfactual.</b> Predicted against true delay of violation when pH drops to 4.5 on day 10 (Spearman 0.58).</sub></td>
</tr>
<tr>
<td colspan="2"><img src="report/figures/fig_interpretability.png" alt="Interpretability"><br><sub><b>Interpretability against ground truth.</b> (a) The learned latent against the hidden C fraction. (b) Learned against true control effects. (c) Module occlusion.</sub></td>
</tr>
<tr>
<td colspan="2"><img src="report/figures/fig_example_campaign.png" alt="Example campaign"><br><sub><b>One test campaign.</b> The hidden C fraction, the model's violation probability as data arrive, and the images it saw.</sub></td>
</tr>
</table>

---

## 🚧 What did not work

> [!WARNING]
> Pilots are useful when they say where they fail.

- **Fluxes from Yeast-GEM hurt slightly.** Removing them raises day-14 AUROC by 0.022. The C-variant's thicker cell
  wall moves predicted O₂ uptake by only about 1%, which is too little for the flux view to carry a signal.
- **LightGBM catches up by day 21** (0.82 against 0.86, with an interval that includes zero). It also wins on
  frequency-dependent selection (0.79 against 0.77).
- **Modality dropout** buys little robustness for a small in-distribution cost.
- **Shuffled labels:**
  - The main configuration averaged 0.575, where 0.5 is chance; one run's chance spread is ±0.054.
  - Across 20 shuffled runs in four configurations, the mean is 0.53.
  - Without the label-free consistency loss, the same shuffles give 0.508.
  - I read this as chance plus a weak label-free signal, not leakage. The
    [report](report/MycoMech_pilot_report.pdf) discusses it.
- **The test sets were not blind for the v2 changes.** Proteome residuals, modality dropout and image augmentation
  were added after a first full run, and that run is described in the report.

---

## 🔒 Evaluation protocol

| | Guard | How |
|:---:|---|---|
| 🧍 | No campaign in two splits | each campaign is treated like one patient |
| ⏱️ | No future data | every token carries the hour it became available; cross-attention masks include the 48 h lab delay |
| ✅ | Tested, not assumed | a unit test perturbs all data after a cut-off and asserts the prediction at the cut-off is unchanged, for every backbone |
| 📏 | No test statistics | normalisation, proteome reference model and image encoder use training campaigns only |
| 🎲 | No lucky seeds | 3 seeds, bootstrap CIs over test campaigns, paired bootstrap for every model comparison |
| 🙈 | No hidden labels | the true C fraction is never a training target; only violation, violation time and final quality |
| 🔀 | Sanity | shuffled train *and* validation labels (shuffling only the training labels let early stopping pick lucky predictors: 0.59) |

---

## ⚡ Quick start

```bash
pip install -r requirements.txt
python scripts/00_fetch_gem.py          # download Yeast-GEM 9.1.1, build GEM tables
python -m pytest                        # unit tests
python scripts/01_simulate.py --quick   # a 10% smoke run of the benchmark
```

<details open>
<summary><b>Reproduce everything</b></summary>

```mermaid
flowchart LR
    s0["00<br/>fetch GEM"] --> s1["01<br/>simulate<br/>1,010 campaigns"] --> s2["02<br/>fluxes<br/>pFBA"] --> s3["03<br/>image<br/>encoder"] --> s3b["03b<br/>assay designs<br/>+ oracle"] --> s5["05<br/>160 training<br/>runs"] --> s6["06<br/>analysis"] --> s7["07<br/>PDF report"]
```

```bash
python scripts/00_fetch_gem.py      # download Yeast-GEM 9.1.1, build GEM tables
python -m pytest                    # unit tests
python scripts/01_simulate.py       # the benchmark: 1,010 campaigns, all modalities
python scripts/02_fluxes.py         # proteome-weighted pFBA for every proteomics sample
python scripts/03_image_encoder.py  # CNN on annotated images, embeds every split
python scripts/03b_assays.py        # hypothetical proteomics designs + oracle detection limits
python scripts/05_experiments.py    # all 160 training runs (resumable)
python scripts/06_analysis.py       # tables, figures, results/summary.json
python scripts/07_report.py         # report/MycoMech_pilot_report.pdf
```

Add `--quick` to scripts 01, 02, 03 and 03b for a 10% smoke run in a few minutes.

| Step | Time (28-core CPU, RTX 5060 Laptop) |
|---|---|
| Simulation | about a minute |
| Fluxes | about 16 min |
| Image encoder | about 10 s |
| 160 training runs | about 30 min (each run 10–15 s) |
| Analysis + report | a few minutes |

The simulator is seeded, so the benchmark files are bit-identical between runs.
</details>

<details>
<summary><b>Train a single model</b></summary>

```bash
python scripts/04_train.py --model mycomech --n_train 192 --seed 0
python scripts/04_train.py --model mycomech --no_flux --assay lrg1_assay    # omics value map
python scripts/04_train.py --model mycomech --raw_proteome                   # an ablation
```
</details>

<details>
<summary><b>Repository layout</b></summary>

```
src/mycomech/
  params.py                 every simulator number, tagged L / LD / A with its source
  sim/                      design, dynamics (+ misspecified variants), process, images, proteome (+ assay designs)
  gem/                      GPR parsing, Yeast-GEM chemostat setup, expression-weighted pFBA
  data/dataset.py           tokens, availability times, train-only normalisation, proteome residuals
  models/                   MycoMech (transformer / early fusion / GRU; mechanistic / direct head), losses, baselines
  eval/                     metrics, interpretability, counterfactual, detection limits, plotting style
scripts/                    00 to 07, one step each
tests/                      causal mask, modality dropout, simulator invariants, GPR, toy GEM, proteome residuals
results/                    tables.md, summary.json, detection.json (runs/ is regenerated)
report/                     the PDF and its figures
docs/assets/                README banner
```
</details>

---

## 🗺️ Limitations and next steps

<table>
<tr>
<td width="50%" valign="top">

### ⚠️ Limitations

- Everything is measured on a simulator. The head and the simulator share the replicator form; the misspecified
  worlds reduce this circularity but do not remove it.
- The assumed parameters set the difficulty, the size of the proteome signature most of all.
- Yeast-GEM stands in for a fungal model, because no public *F. venenatum* genome-scale model exists. The
  C-variant's wall composition is an assumption.
- Interventions are randomised here. In a plant, operators intervene when they already suspect trouble, and that
  confounding would bias a naive estimate of their effect.

</td>
<td width="50%" valign="top">

### 🚀 With real data, next

The protocol transfers unchanged. The plan, in order:

- [ ] Replace the simulator with non-sensitive campaign data and see which conclusions survive.
- [ ] Build a draft *F. venenatum* genome-scale model.
- [ ] Pretrain the image encoder on real micrographs.
- [ ] Estimate intervention effects with methods that account for why operators intervened.
- [ ] Check the model's latent state against a targeted *LRG1* assay on stored samples.

</td>
</tr>
</table>

---

## 📚 Key references

- Wiebe et al. (1992, 1993, 1994, 1996). Selection and pH control of colonial mutants in *F. graminearum* A3/5
  chemostats. *Biotechnol Bioeng*; *Microbiology*.
- Connell et al. (2025). Mutation of the LRG1 Rho-GAP gene is responsible for the C-variant phenotype in
  *F. venenatum* A3/5. *Fungal Biol Biotechnol* 12:3.
- Culley, Vijayakumar, Zampieri, Angione (2020). A mechanism-aware and multiomic machine-learning pipeline
  characterizes yeast cell growth. *PNAS* 117:18869.
- Eftekhari et al. (2026). Fusing imaging and metabolic modeling via multimodal deep learning in ovarian cancer.
  *Cell Systems* 17:101594.
- Occhipinti, Verma, Doan, Angione (2024). Mechanism-aware and multimodal AI: beyond model-agnostic interpretation.
  *Trends Cell Biol* 34:85.
- Zhang et al. (2024). Yeast9: a consensus genome-scale metabolic model for *S. cerevisiae*. *Mol Syst Biol* 20:1134.

The full list is in the [report](report/MycoMech_pilot_report.pdf).

## 📝 Citation

```bibtex
@misc{salehi2026mycomech,
  author = {Salehi, Nate},
  title  = {{MycoMech}: Early warning of {C}-variant takeover in continuous mycoprotein fermentation,
            with a mechanism-aware multimodal transformer},
  year   = {2026},
  note   = {Pilot study for the PhD project ``Mechanism-aware deep learning for food fermentation'', Teesside University}
}
```

## ⚖️ License

Code released under the [MIT License](LICENSE). Yeast-GEM is downloaded from its own repository by
`scripts/00_fetch_gem.py` and keeps its own license.

<div align="center">
<br>
<sub>Built by Nate Salehi · November 2026 · 🍄 → 🧠</sub>
</div>
