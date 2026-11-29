"""GEM-derived tables used by the simulator, with fallbacks for tests.

`scripts/00_fetch_gem.py` writes both tables from Yeast-GEM. Without them the
simulator still runs (synthetic panel, linear O2/CO2 rates) and says so, so
unit tests never need cobra or the model file.
"""
import json
import warnings

import numpy as np

from ..paths import GEM_RATES, GENE_PANEL

# Non-metabolic cell-wall-integrity (CWI) module. Yeast standard names; LRG1
# is the Rho1-GAP whose loss causes the F. venenatum C-variant (LRG1_2025).
CWI_GENES = ["LRG1", "RHO1", "ROM2", "SAC7", "BEM2", "PKC1", "BCK1", "MKK1", "SLT2", "RLM1"]

MODULES = [
    "glycolysis", "tca", "oxphos", "pentose_phosphate", "amino_sugar_chitin",
    "glucan_starch_sucrose", "nitrogen_glutamate", "amino_acid", "fatty_acid",
    "sterol", "purine", "cell_wall_integrity",
]


def load_rates():
    """Specific O2/CO2 rates (mmol/gDW/h) of both strains as functions of D."""
    if GEM_RATES.exists():
        tab = json.loads(GEM_RATES.read_text())
        D = np.array(tab["D"])
        cols = {k: np.array(tab[k]) for k in ("qO2_w", "qCO2_w", "qO2_c", "qCO2_c")}
        return lambda d: {k: np.interp(d, D, v) for k, v in cols.items()}
    warnings.warn("gem_rates.json missing: using linear fallback rates (run scripts/00_fetch_gem.py)")

    def rates(d):
        qo2 = 1.0 + 22.0 * d
        return dict(qO2_w=qo2, qCO2_w=1.05 * qo2, qO2_c=1.04 * qo2, qCO2_c=1.06 * qo2)
    return rates


def load_flux_reactions():
    """Reactions whose fluxes form the fluxomic view (needs the real GEM)."""
    return json.loads(GENE_PANEL.read_text())["flux_reactions"]


def load_panel():
    """Gene panel: list of dicts {gene, name, module, reactions}."""
    if GENE_PANEL.exists():
        return json.loads(GENE_PANEL.read_text())["genes"]
    warnings.warn("gene_panel.json missing: using synthetic gene panel (run scripts/00_fetch_gem.py)")
    panel = []
    for m in MODULES[:-1]:
        for j in range(16):
            panel.append(dict(gene=f"{m}_{j:02d}", name=f"{m}_{j:02d}", module=m, reactions=[]))
    panel += [dict(gene=g, name=g, module="cell_wall_integrity", reactions=[]) for g in CWI_GENES]
    return panel
