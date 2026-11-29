"""Single source of truth for every simulator number.

Each parameter carries a tag:
  L  - taken directly from a cited paper
  LD - derived from a cited paper by a stated calculation
  A  - our assumption (chosen to make a balanced benchmark; open to correction)

`parameter_table()` renders the appendix table of the report from this file,
so the report can never drift from the code.
"""
from dataclasses import dataclass

SOURCES = {
    "WIEBE1992": "Wiebe et al. (1992) Biotechnol Bioeng 40:1181. Nutrient-dependent selection of colonial mutants. PMID 18601069",
    "WIEBE1993": "Wiebe et al. (1993) Microbiology 139:2811. Periodic selection in F. graminearum chemostats. PMID 8277261",
    "WIEBE1994A": "Wiebe et al. (1994) Microbiology 140:3015. 'Improved' variants, s = 0.013-0.017 /h at D = 0.18 /h. PMID 7812441",
    "WIEBE1994B": "Wiebe et al. (1994) Microbiology 140:3023. Evolution at D = 0.05 /h; adaptive change every 148 h. PMID 7812442",
    "WIEBE1996": "Wiebe et al. (1996) Biotechnol Bioeng 51:61. pH delays colonial mutants (400 h at pH 5.8; +312 h at pH 4.5; +144 h under 4.8/6.6 oscillation). PMID 18627088",
    "MOORE2000": "Moore et al. (2000), via Banks et al. (2024): Quorn production growth rate 0.17-0.20 /h",
    "BANKS2024": "Banks, Taylor & Guo (2024) Curr Res Food Sci, arXiv 2407.00209. F. venenatum A3/5 biokinetics",
    "LRG1_2025": "(2025) Mutation of the LRG1 Rho-GAP gene causes the C-variant phenotype in F. venenatum A3/5. PMID 40128830",
}


@dataclass(frozen=True)
class P:
    value: object
    unit: str
    tag: str
    source: str = ""
    note: str = ""


# --- campaign and process -------------------------------------------------
HOURS = P(840, "h", "A", note="35-day campaign, hourly grid")
DILUTION_RANGE = P((0.15, 0.20), "1/h", "L", "MOORE2000", "Production growth rate = D at steady state")
PH_SETPOINT_RANGE = P((5.6, 6.2), "-", "A", "WIEBE1996", "Around the pH 5.8 reference condition")
S_IN_RANGE = P((18.0, 22.0), "g/L", "A", note="Feed glucose")
KS_GLUCOSE = P(0.0054, "g/L", "L", "BANKS2024", "Chemostat Ks reported by Wiebe et al. 1992, quoted in Banks 2024")
MU_MAX = P(0.28, "1/h", "A", note="Only sets residual glucose; must exceed max D")
YIELD_XS = P(0.50, "gDW/g", "A", note="Biomass yield on glucose")

# --- C-variant selection --------------------------------------------------
S0_MEDIAN = P(0.018, "1/h", "LD", "WIEBE1996",
              "Tuned so median 1% appearance at pH ~5.8 is ~430 h (ca. 400 h in WIEBE1996); inside measured s of 0.013-0.023 /h (WIEBE1994A/B)")
S0_CV = P(0.25, "-", "A", note="Campaign-to-campaign spread of s0")
F0_LOG10_RANGE = P((-6.0, -4.0), "log10 fraction", "A", note="Fraction at establishment")
TAU_MEAN = P(60.0, "h", "A", note="Mean establishment time (exponential)")
APPEARANCE_REF = P(400.0, "h", "L", "WIEBE1996", "Colonial mutants appear after ca. 400 h at pH 5.8")
PH_SLOPE = P(0.34, "1/pH unit", "LD", "WIEBE1996",
             "+312 h delay at pH 4.5 vs 5.8 gives s(4.5)/s(5.8) = 400/712 = 0.56; (1-0.56)/1.3")
PH_REF = P(5.8, "-", "L", "WIEBE1996")
OSC_FACTOR = P(0.75, "-", "LD", "WIEBE1996", "+144 h delay under 4.8/6.6 oscillation: 400/544 = 0.735")
OSC_PERIOD = P(120.0, "h", "L", "WIEBE1996", "Switch between pH 4.8 and 6.6 every 120 h")
D_SLOPE = P(4.0, "1/(1/h)", "A", "WIEBE1994B",
            "Direction only from literature (selection depends on D); size assumed")
N_SWITCH_FACTOR = P(0.70, "-", "A", "WIEBE1992", "Selection depends on limiting nutrient; size assumed")
S_NOISE = P(0.002, "1/h", "A", note="OU noise on s, 48 h correlation time")
VIOLATION_THRESHOLD = P(0.10, "fraction", "A", note="C-variant biomass fraction that breaks spec; about 70% of campaigns violate by day 35")
PERIODIC_SELECTION_INTERVAL = P(124.0, "h", "L", "WIEBE1996", "Interval between adaptive peaks at constant pH 5.8")

# --- interventions (sampled per campaign) ---------------------------------
P_PH_DROP = P(0.50, "-", "A")
PH_DROP_RANGE = P((4.5, 5.0), "-", "LD", "WIEBE1996", "Low-pH regime studied by Wiebe et al.")
P_N_SWITCH = P(0.35, "-", "A")
P_OSCILLATION = P(0.15, "-", "A")
INTERVENTION_DAY_RANGE = P((5.0, 20.0), "day", "A")

# --- observation models ---------------------------------------------------
IMAGE_EVERY = P(12, "h", "A")
IMAGE_OBJECTS = P(10, "objects/image", "A")
C_COUNT_RATIO = P(3.0, "-", "A", note="C hyphal units are shorter, so more objects per unit biomass")
PROTEOME_EVERY = P(72, "h", "A")
PROTEOME_LAG = P(48, "h", "A", note="Time from sampling to data availability")
PROTEOME_NOISE = P(0.25, "log2", "A")
LRG1_LOG2FC = P(-3.0, "log2", "A", "LRG1_2025", "Loss-of-function allele; assumed transcript/protein loss")
ALLELE_ASSAY_LOD = P(0.001, "fraction", "A", "LRG1_2025",
                     "Omics value map only: hypothetical targeted LRG1 allele-fraction assay (amplicon-sequencing or ddPCR class)")
ALLELE_ASSAY_CV = P(0.2, "log", "A", note="Omics value map only: multiplicative error of that assay")
CWI_LOG2FC = P(1.0, "log2", "A", "LRG1_2025", "Rho1 hyperactivation assumed to raise cell-wall-integrity proteins")
CELL_WALL_BIOMASS_FACTOR = P(1.5, "-", "A", note="C-variant glucan/chitin content in the GEM biomass reaction")
QUALITY_EXPONENT = P(1.5, "-", "A", note="Q = 100 (1 - mean f over days 28-35)^k")


def parameter_table():
    """Rows (name, value, unit, tag, source key, note) for the report appendix."""
    rows = []
    for name, p in globals().items():
        if isinstance(p, P):
            rows.append((name, p.value, p.unit, p.tag, p.source, p.note))
    return rows
