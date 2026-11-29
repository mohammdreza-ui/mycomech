from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
EXTERNAL = DATA / "external"
SIM = DATA / "sim"
FLUX_CACHE = DATA / "flux_cache"
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"

GEM_XML = EXTERNAL / "yeast-GEM.xml"
GEM_RATES = EXTERNAL / "gem_rates.json"
GENE_PANEL = EXTERNAL / "gene_panel.json"
