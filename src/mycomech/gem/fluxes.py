"""Proteome-constrained fluxes: the mechanistic (fluxomic) view.

For each proteomics sample:
  1. gene ratios vs the wild-type reference  -> reaction scores via GPR
  2. pFBA cost per unit flux = 1 / score, so routes with scarce enzymes are
     avoided (expression-weighted pFBA; always feasible, unlike hard bounds,
     which proteomic noise made infeasible for almost every sample)
  3. the biomass cell-wall demand is scaled by the mean ratio of cell-wall
     synthesis enzymes (proteome-informed biomass composition)
  4. growth fixed to D, glucose minimised, then the weighted pFBA
Outputs log-ratios of panel-reaction fluxes vs reference, plus predicted
qO2, qCO2 and RQ. The proteome is the only sample-specific input, so the
flux view never sees the hidden C fraction.
"""
from pathlib import Path

import numpy as np

from . import gpr
from . import model as gm

CELL_WALL_GENE_NAMES = {"FKS1", "GSC2", "CHS1", "CHS2", "CHS3", "GFA1"}


class FluxEngine:
    def __init__(self, gem, panel, flux_reactions, score_clip=(0.25, 4.0)):
        """gem: path to SBML, or an already loaded cobra model."""
        self.model = gm.load(gem) if isinstance(gem, (str, Path)) else gem
        self.ids = gm.find_ids(self.model)
        self.panel_genes = {g["gene"] for g in panel}
        self.cw_genes = [g["gene"] for g in panel if g["name"].upper() in CELL_WALL_GENE_NAMES]
        self.flux_reactions = flux_reactions
        self.score_clip = score_clip
        self.rules = {}
        for r in self.model.reactions:
            tree = gpr.parse(r.gene_reaction_rule)
            if gpr.genes(tree) & self.panel_genes:
                self.rules[r.id] = tree
        self._ref = {}

    def reference(self, D):
        key = round(float(D), 3)
        if key not in self._ref:
            with self.model:
                gm.set_chemostat(self.model, self.ids, key)
                self._ref[key] = gm.min_glucose_pfba(self.model, self.ids)
        return self._ref[key]

    def sample(self, D, log2_ratio):
        """log2_ratio: dict gene -> log2(abundance / reference). Returns (features, failed)."""
        ratio = {g: 2.0 ** v for g, v in log2_ratio.items() if np.isfinite(v)}
        v_ref = self.reference(D)
        cw = [ratio[g] for g in self.cw_genes if g in ratio]
        cw_factor = float(np.clip(np.mean(cw), 0.5, 2.0)) if cw else 1.0
        # Flux through a reaction costs more when its enzymes are scarce.
        weights = {rid: 1.0 / float(np.clip(gpr.evaluate(tree, ratio), *self.score_clip))
                   for rid, tree in self.rules.items()}
        with self.model:
            gm.set_chemostat(self.model, self.ids, round(float(D), 3))
            gm.scale_cell_wall(self.model, self.ids, cw_factor)
            v = gm.min_glucose_pfba(self.model, self.ids, weights)
        failed = v is None
        if failed:
            v = v_ref  # counted by the caller
        feats = [np.sign(v[r]) * np.log2((abs(v[r]) + 1e-6) / (abs(v_ref[r]) + 1e-6)) for r in self.flux_reactions]
        qo2, qco2 = -v[self.ids["o2"]], v[self.ids["co2"]]
        feats += [np.log(qo2), np.log(qco2), qco2 / qo2, cw_factor]
        return np.array(feats, np.float32), failed


FLUX_EXTRA = ["log_qO2_pred", "log_qCO2_pred", "RQ_pred", "cell_wall_factor"]
