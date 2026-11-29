"""Yeast-GEM handling: identifiers, chemostat constraints, cell-wall biomass.

Yeast-GEM is the stand-in for F. venenatum (no public GEM exists; only 2014
CoReCo drafts for F. graminearum). It is also the model family used in
Culley et al. (PNAS 2020). Reaction IDs are found by name and checked, so a
model update fails loudly instead of silently.
"""
import cobra
from optlang.symbolics import Zero

EXCHANGE_NAMES = {
    "glucose": "D-glucose exchange",
    "o2": "oxygen exchange",
    "co2": "carbon dioxide exchange",
    "nh4": "ammonium exchange",
}
CELL_WALL_KEYWORDS = ("glucan", "chitin")


def load(path):
    model = cobra.io.read_sbml_model(str(path))
    model.solver = "glpk"
    return model


def find_ids(model):
    ids = {}
    for key, name in EXCHANGE_NAMES.items():
        hits = [r.id for r in model.exchanges if r.name.lower() == name.lower()]
        if len(hits) != 1:
            raise RuntimeError(f"expected one '{name}' reaction, found {hits}")
        ids[key] = hits[0]
    obj = [r.id for r in model.reactions if r.objective_coefficient != 0]
    if len(obj) != 1:
        raise RuntimeError(f"expected one objective reaction, found {obj}")
    ids["growth"] = obj[0]
    carb = [r for r in model.reactions if "carbohydrate pseudoreaction" in r.name.lower()]
    if len(carb) != 1:
        raise RuntimeError(f"expected one carbohydrate pseudoreaction, found {[r.id for r in carb]}")
    ids["carbohydrate"] = carb[0].id
    ids["cell_wall_mets"] = [m.id for m in carb[0].reactants
                             if any(k in m.name.lower() for k in CELL_WALL_KEYWORDS)]
    if not ids["cell_wall_mets"]:
        raise RuntimeError("no glucan/chitin metabolites in carbohydrate pseudoreaction")
    return ids


def set_chemostat(model, ids, D):
    """Glucose-limited, aerobic, growth fixed to D (steady-state chemostat)."""
    model.reactions.get_by_id(ids["glucose"]).bounds = (-50.0, 0.0)
    model.reactions.get_by_id(ids["o2"]).lower_bound = -1000.0
    model.reactions.get_by_id(ids["nh4"]).lower_bound = -1000.0
    model.reactions.get_by_id(ids["growth"]).bounds = (D, D)


def scale_cell_wall(model, ids, factor):
    """Scale glucan/chitin demand of biomass (C-variant: thicker, branchier wall)."""
    rxn = model.reactions.get_by_id(ids["carbohydrate"])
    delta = {model.metabolites.get_by_id(m): rxn.metabolites[model.metabolites.get_by_id(m)] * (factor - 1)
             for m in ids["cell_wall_mets"]}
    rxn.add_metabolites(delta)


def min_glucose_pfba(model, ids, weights=None):
    """Max biomass yield at fixed growth, then (weighted) parsimonious fluxes.

    weights: reaction id -> cost per unit flux (default 1, i.e. plain pFBA).
    """
    glc = model.reactions.get_by_id(ids["glucose"])
    model.objective = glc            # maximise (least negative) glucose exchange
    model.objective_direction = "max"
    v = model.slim_optimize(error_value=float("nan"))  # error_value=None would raise
    if v != v:
        return None
    # 0.1% slack: an exact bound at the LP optimum can turn pFBA infeasible numerically.
    glc.bounds = (min(v * 1.001, 0.0), 0.0)
    weights = weights or {}
    model.objective = model.problem.Objective(Zero, direction="min", sloppy=True)
    coefs = {}
    for r in model.reactions:
        w = weights.get(r.id, 1.0)
        coefs[r.forward_variable] = w
        coefs[r.reverse_variable] = w
    model.objective.set_linear_coefficients(coefs)
    sol = model.optimize()
    return sol.fluxes if sol.status == "optimal" else None


def rates(model, ids, D, cell_wall_factor=1.0):
    with model:
        set_chemostat(model, ids, D)
        if cell_wall_factor != 1.0:
            scale_cell_wall(model, ids, cell_wall_factor)
        v = min_glucose_pfba(model, ids)
    if v is None:
        return None
    qo2, qco2 = -v[ids["o2"]], v[ids["co2"]]
    return dict(qO2=qo2, qCO2=qco2, qGlc=-v[ids["glucose"]], RQ=qco2 / qo2)
