Subject: Pilot study for your fermentation project: early warning of C-variant takeover

Dear Prof Angione,

As promised, please find attached a short report on a pilot study I did for your project. The code is at [GitHub link]; each step is one script, and they regenerate every number and figure in the report.

Because campaign data are confidential, I built an open simulator from Wiebe et al.'s chemostat measurements and the recent LRG1 result. It produces hourly process data, hyphal images, delayed proteomics and proteome-constrained fluxes from Yeast-GEM.

On it, a causal transformer with gated cross-attention and a replicator-dynamics output head predicted a spec violation by day 35 with AUROC 0.81 at day 14. That is 0.11 above the same network without the mechanistic head (paired 95% CI 0.04 to 0.18). The head also recovered the hidden C-variant state and predicted the effect of lowering pH on day 10.

Proteomics and GEM fluxes added little in this benchmark. An oracle analysis shows why: under my assumptions, bulk proteomics cannot see the C-variant before it reaches about 9% of the biomass, close to the 10% spec limit. A targeted LRG1 allele assay would see 0.2%, and it added 0.05 AUROC at day 14 against 0.03 for the bulk proteome. Which measurement is worth its cost on real samples is one of the questions I would most like to work on with you.

I would be glad to discuss it.

Warm regards,
Nate Salehi
