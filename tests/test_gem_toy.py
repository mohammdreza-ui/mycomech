"""GEM code paths on a five-reaction toy model (skipped without cobra)."""
import numpy as np
import pytest

cobra = pytest.importorskip("cobra")

from mycomech.gem import model as gm  # noqa: E402
from mycomech.gem.fluxes import FluxEngine  # noqa: E402


@pytest.fixture
def toy():
    m = cobra.Model("toy")
    m.compartments = {"e": "extracellular", "c": "cytoplasm"}
    met ={k: cobra.Metabolite(k, name=n, compartment=c) for k, n, c in [
        ("glc_e", "D-glucose", "e"), ("o2_e", "oxygen", "e"), ("co2_e", "carbon dioxide", "e"),
        ("nh4_e", "ammonium", "e"), ("glc_c", "glucose", "c"), ("atp_c", "ATP", "c"),
        ("glucan_c", "(1->3)-beta-D-glucan", "c"), ("chitin_c", "chitin", "c"), ("carb_c", "carbohydrate", "c")]}
    m.add_metabolites(list(met.values()))
    for k in ("glc_e", "o2_e", "co2_e", "nh4_e"):
        m.add_boundary(met[k], type="exchange", lb=-1000, ub=1000)

    def rxn(rid, name, stoich, rule=""):
        r = cobra.Reaction(rid, name=name, lower_bound=0, upper_bound=1000)
        r.add_metabolites({met[k]: v for k, v in stoich.items()})
        m.add_reactions([r])
        r.gene_reaction_rule = rule
        return r

    rxn("T_GLC", "glucose transport", {"glc_e": -1, "glc_c": 1}, "GT1")
    rxn("RESP", "respiration", {"glc_c": -1, "o2_e": -6, "co2_e": 6, "atp_c": 30}, "R1 and R2")
    rxn("GLUCAN", "glucan synthase", {"glc_c": -1, "atp_c": -2, "glucan_c": 1}, "G_FKS1")
    rxn("CHITIN", "chitin synthase", {"glc_c": -1, "nh4_e": -1, "atp_c": -2, "chitin_c": 1}, "G_CHS3")
    rxn("CARB", "carbohydrate pseudoreaction", {"glucan_c": -0.5, "chitin_c": -0.1, "glc_c": -0.4, "carb_c": 1})
    growth = rxn("GROWTH", "growth", {"carb_c": -1, "atp_c": -20, "nh4_e": -0.5})
    for g, name in (("G_FKS1", "FKS1"), ("G_CHS3", "CHS3")):
        m.genes.get_by_id(g).name = name
    m.objective = growth
    return m


def test_find_ids_and_cell_wall_raises_oxygen_demand(toy):
    ids = gm.find_ids(toy)
    assert ids["growth"] == "GROWTH" and ids["carbohydrate"] == "CARB"
    assert set(ids["cell_wall_mets"]) == {"glucan_c", "chitin_c"}
    w, c = gm.rates(toy, ids, 0.1), gm.rates(toy, ids, 0.1, cell_wall_factor=1.5)
    assert w["qO2"] > 0 and c["qO2"] > w["qO2"]
    # Context manager must undo the biomass change.
    assert toy.reactions.CARB.metabolites[toy.metabolites.glucan_c] == pytest.approx(-0.5)


def test_flux_engine_sample(toy):
    panel = [dict(gene=g, name=n) for g, n in [("R1", "R1"), ("R2", "R2"), ("G_FKS1", "FKS1"), ("G_CHS3", "CHS3")]]
    eng = FluxEngine(toy, panel, ["RESP", "GLUCAN"])
    same, failed = eng.sample(0.1, {})
    assert not failed and np.allclose(same[:2], 0, atol=1e-3)
    up, _ = eng.sample(0.1, {"G_FKS1": 1.0, "G_CHS3": 1.0})   # 2x cell-wall enzymes
    assert up[-1] == pytest.approx(2.0) and up[1] > 0           # more glucan flux
    scarce, failed = eng.sample(0.1, {"R1": -3.0})              # scarce respiration enzyme
    assert not failed and np.all(np.isfinite(scarce))
