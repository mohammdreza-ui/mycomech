"""Download Yeast-GEM, check it, and write the GEM tables the simulator uses.

    python scripts/00_fetch_gem.py

Writes data/external/{yeast-GEM.xml, gem_rates.json, gene_panel.json}.
"""
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycomech import params as P  # noqa: E402
from mycomech.gem import model as gm  # noqa: E402
from mycomech.gem.tables import CWI_GENES  # noqa: E402
from mycomech.paths import EXTERNAL, GEM_RATES, GEM_XML, GENE_PANEL  # noqa: E402
from mycomech.sim.observe_proteome import CELL_WALL_SYNTH, CELL_WALL_SYNTH_IDS  # noqa: E402

TAG = "v9.1.1"
URL = f"https://raw.githubusercontent.com/SysBioChalmers/yeast-GEM/{TAG}/model/yeast-GEM.xml"
GENES_PER_MODULE = 16
FLUX_PER_MODULE = 8
MODULE_KEYWORDS = {
    "glycolysis": ["glycolysis"],
    "tca": ["citrate cycle"],
    "oxphos": ["oxidative phosphorylation"],
    "pentose_phosphate": ["pentose phosphate"],
    "amino_sugar_chitin": ["amino sugar"],
    "glucan_starch_sucrose": ["starch and sucrose"],
    "nitrogen_glutamate": ["alanine, aspartate and glutamate", "nitrogen metabolism"],
    "amino_acid": ["glycine, serine and threonine", "valine, leucine and isoleucine biosynthesis", "lysine biosynthesis"],
    "fatty_acid": ["fatty acid biosynthesis"],
    "sterol": ["steroid biosynthesis"],
    "purine": ["purine metabolism"],
}


def fetch():
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    if not GEM_XML.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, GEM_XML)
    print(f"sha256 {hashlib.sha256(GEM_XML.read_bytes()).hexdigest()}  ({GEM_XML.stat().st_size / 1e6:.1f} MB)")


def build_rates(model, ids):
    grid = np.round(np.arange(0.05, 0.301, 0.01), 3)
    out = {"D": grid.tolist(), "source": f"yeast-GEM {TAG}", "cell_wall_factor_c": P.CELL_WALL_BIOMASS_FACTOR.value}
    for tag, factor in (("w", 1.0), ("c", P.CELL_WALL_BIOMASS_FACTOR.value)):
        rows = [gm.rates(model, ids, D, factor) for D in grid]
        if any(r is None for r in rows):
            raise RuntimeError(f"infeasible FBA for strain {tag}")
        out[f"qO2_{tag}"] = [r["qO2"] for r in rows]
        out[f"qCO2_{tag}"] = [r["qCO2"] for r in rows]
        out[f"qGlc_{tag}"] = [r["qGlc"] for r in rows]
    GEM_RATES.write_text(json.dumps(out, indent=1))
    i = int(np.argmin(abs(grid - 0.18)))
    print(f"D=0.18: qO2 wild {out['qO2_w'][i]:.2f}, C {out['qO2_c'][i]:.2f} mmol/gDW/h; "
          f"RQ wild {out['qCO2_w'][i] / out['qO2_w'][i]:.2f}; qGlc wild {out['qGlc_w'][i]:.2f}")


def build_panel(model, ids):
    name = {g.id: (g.name or CELL_WALL_SYNTH_IDS.get(g.id, g.id)) for g in model.genes}
    with model:
        gm.set_chemostat(model, ids, 0.175)
        v_ref = gm.min_glucose_pfba(model, ids)
    panel, flux_rxns, used = [], [], set()
    for module, kws in MODULE_KEYWORDS.items():
        rxns = [r for r in model.reactions if any(k in (r.subsystem or "").lower() for k in kws)]
        counts = Counter(g.id for r in rxns for g in r.genes)
        named = [g for g in counts if name[g].upper() in CELL_WALL_SYNTH]
        ranked = named + [g for g, _ in counts.most_common() if g not in named]
        genes = [g for g in ranked if g not in used][:GENES_PER_MODULE]
        used.update(genes)
        if len(genes) < 4:
            print(f"WARNING: module {module} has only {len(genes)} genes")
        for g in genes:
            panel.append(dict(gene=g, name=name[g], module=module,
                              reactions=sorted(r.id for r in model.genes.get_by_id(g).reactions)))
        active = [r for r in rxns if abs(v_ref[r.id]) > 1e-6 and {g.id for g in r.genes} & set(genes)]
        # Cell-wall synthesis reactions first, then the largest fluxes.
        active.sort(key=lambda r: (not any(name[g.id].upper() in CELL_WALL_SYNTH for g in r.genes), -abs(v_ref[r.id])))
        flux_rxns += [dict(reaction=r.id, name=r.name, module=module) for r in active[:FLUX_PER_MODULE]]
    # Make sure the named cell-wall synthesis genes are in the panel.
    for g in model.genes:
        if name[g.id].upper() in CELL_WALL_SYNTH and g.id not in used:
            module = "amino_sugar_chitin" if name[g.id].upper().startswith(("CHS", "GFA", "PCM", "QRI")) else "glucan_starch_sucrose"
            panel.append(dict(gene=g.id, name=name[g.id], module=module, reactions=sorted(r.id for r in g.reactions)))
            used.add(g.id)
    panel += [dict(gene=g, name=g, module="cell_wall_integrity", reactions=[]) for g in CWI_GENES]
    GENE_PANEL.write_text(json.dumps({"source": f"yeast-GEM {TAG}", "genes": panel, "flux_reactions": flux_rxns}, indent=1))
    mods = Counter(g["module"] for g in panel)
    cw = sorted(g["name"] for g in panel if g["name"].upper() in CELL_WALL_SYNTH)
    print(f"panel: {len(panel)} genes, {len(flux_rxns)} flux reactions; per module {dict(mods)}")
    print(f"cell-wall synthesis genes found: {cw}")


def main():
    fetch()
    model = gm.load(GEM_XML)
    ids = gm.find_ids(model)
    print(f"{len(model.reactions)} reactions, {len(model.genes)} genes; ids: "
          + ", ".join(f"{k}={v}" for k, v in ids.items() if k != "cell_wall_mets")
          + f"; cell-wall metabolites: {[model.metabolites.get_by_id(m).name for m in ids['cell_wall_mets']]}")
    build_rates(model, ids)
    build_panel(model, ids)


if __name__ == "__main__":
    main()
