## Test set, 192 training campaigns
Mean over 3 seeds; AUROC d21 and Q-MAE d21 with 95% bootstrap CI over test campaigns.
Seeds change only the initialisation (training subset is fixed), so deterministic
LightGBM has seed sd 0; use the bootstrap CI to compare models.

| Model | AUROC d14 | AUROC d21 [95% CI] | Brier d21 | Q-MAE d21 [95% CI] | t-viol MAE d21 (days) | lead time (days) | detection |
|---|---|---|---|---|---|---|---|
| MycoMech (mechanistic head) | 0.806 ± 0.012 | 0.855 [0.798, 0.908] | 0.138 ± 0.002 | 15.7 [13.3, 18.2] | 3.1 ± 0.2 | 17.3 | 0.44 |
| MycoMech, direct head | 0.699 ± 0.002 | 0.810 [0.738, 0.875] | 0.152 ± 0.005 | 18.1 [15.6, 20.2] | 3.3 ± 0.5 | 4.2 | 0.48 |
| Early-fusion transformer | 0.651 ± 0.025 | 0.730 [0.647, 0.804] | 0.178 ± 0.003 | 25.1 [21.6, 28.5] | 4.3 ± 0.1 | 15.3 | 0.19 |
| GRU, process only | 0.671 ± 0.009 | 0.783 [0.706, 0.856] | 0.162 ± 0.007 | 22.1 [19.7, 24.5] | 3.6 ± 0.3 | 9.2 | 0.19 |
| MLP, concatenated views | 0.680 ± 0.015 | 0.694 [0.610, 0.765] | 0.263 ± 0.007 | 24.5 [21.6, 27.3] | 6.0 ± 0.1 | - | - |
| LightGBM, hand-crafted | 0.580 ± 0.000 | 0.819 [0.750, 0.881] | 0.186 ± 0.000 | 17.6 [15.1, 20.2] | 2.9 ± 0.0 | - | - |
| LightGBM, controls only | 0.616 ± 0.000 | 0.616 [0.507, 0.712] | 0.213 ± 0.000 | 30.6 [27.5, 33.7] | 3.7 ± 0.0 | - | - |
| Constant | 0.500 ± 0.000 | 0.500 [0.500, 0.500] | 0.196 ± 0.000 | 35.0 [32.6, 37.4] | 3.4 ± 0.0 | - | - |

## Ablations of MycoMech (192 campaigns; change vs full model)

| Variant | ΔAUROC d14 | ΔAUROC d21 | ΔQ-MAE d21 |
|---|---|---|---|
| no_images | -0.020 | -0.046 | +7.2 |
| no_proteome | -0.005 | -0.005 | -0.3 |
| no_flux | +0.022 | +0.013 | -1.3 |
| no_gem_residual | -0.002 | -0.002 | +1.1 |
| proteome_flat | +0.002 | +0.003 | -1.5 |
| no_consistency | -0.000 | -0.004 | +0.2 |
| raw_proteome | -0.013 | -0.009 | -0.2 |
| no_modality_dropout | +0.017 | +0.013 | -1.1 |

## Robustness: AUROC at day 21 by test split (192 campaigns)

| Model | test | ood_process | ood_measure | mis_two_lineage | mis_freq_dep | mis_periodic |
|---|---|---|---|---|---|---|
| MycoMech (mechanistic head) | 0.855 ± 0.014 | 0.849 ± 0.023 | 0.880 ± 0.028 | 0.879 ± 0.003 | 0.774 ± 0.006 | 0.929 ± 0.012 |
| MycoMech, direct head | 0.810 ± 0.007 | 0.828 ± 0.021 | 0.826 ± 0.012 | 0.851 ± 0.009 | 0.766 ± 0.022 | 0.908 ± 0.010 |
| Early-fusion transformer | 0.730 ± 0.008 | 0.718 ± 0.036 | 0.735 ± 0.033 | 0.781 ± 0.015 | 0.728 ± 0.012 | 0.759 ± 0.010 |
| GRU, process only | 0.783 ± 0.018 | 0.715 ± 0.024 | 0.751 ± 0.045 | 0.795 ± 0.022 | 0.722 ± 0.020 | 0.770 ± 0.022 |
| LightGBM, hand-crafted | 0.819 ± 0.000 | 0.780 ± 0.000 | 0.806 ± 0.000 | 0.865 ± 0.000 | 0.794 ± 0.000 | 0.942 ± 0.000 |

## Missing modality at test time (MycoMech, AUROC d21)

- without images: 0.802
- without proteome: 0.855
- without flux: 0.858

## Sanity: shuffled train and val labels (AUROC d21, expect ~0.5)

- lgbm-shuffled: mean 0.476, range 0.390-0.538 over 5 seeds
- mycomech-no_consistency-shuffled: mean 0.508, range 0.402-0.606 over 5 seeds
- mycomech-no_modality_dropout-shuffled: mean 0.550, range 0.455-0.630 over 5 seeds
- mycomech-raw_proteome-shuffled: mean 0.490, range 0.361-0.605 over 5 seeds
- mycomech-shuffled: mean 0.575, range 0.490-0.615 over 5 seeds

## Paired bootstrap: MycoMech minus comparator, AUROC (same resampled test campaigns)

| Comparator | day | ΔAUROC | 95% CI | P(Δ ≤ 0) |
|---|---|---|---|---|
| MycoMech, direct head | 14 | +0.107 | [+0.035, +0.183] | 0.002 |
| MycoMech, direct head | 21 | +0.045 | [+0.008, +0.085] | 0.007 |
| GRU, process only | 14 | +0.135 | [+0.054, +0.220] | 0.001 |
| GRU, process only | 21 | +0.072 | [+0.016, +0.130] | 0.007 |
| LightGBM, hand-crafted | 14 | +0.226 | [+0.135, +0.320] | 0.000 |
| LightGBM, hand-crafted | 21 | +0.036 | [-0.023, +0.093] | 0.106 |

## Omics value map (MycoMech without fluxes, 192 campaigns; Δ vs the same model without proteome)

| Proteomics design | f at z=2 | oracle AUROC at f 1-3% | oracle: detected ≥7 d before violation | AUROC d14 | ΔAUROC d14 | ΔAUROC d21 |
|---|---|---|---|---|---|---|
| Benchmark: every 72 h, noise 0.25 | 0.094 | 0.65 | 0.11 | 0.828 | +0.031 | +0.026 |
| Every 72 h, noise 0.10 | 0.048 | 0.67 | 0.04 | 0.819 | +0.023 | +0.028 |
| Daily, noise 0.25 | 0.094 | 0.62 | 0.15 | 0.810 | +0.013 | +0.015 |
| Daily, noise 0.10 | 0.048 | 0.67 | 0.19 | 0.816 | +0.020 | +0.023 |
| Every 72 h + LRG1 allele assay | 0.002 | 1.00 | 0.56 | 0.846 | +0.049 | +0.050 |
