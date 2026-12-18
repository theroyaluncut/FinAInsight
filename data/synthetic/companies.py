"""Fictional company universe for synthetic data. All names and tickers are invented.

Quarterly revenue is in USD millions. `tone` biases news/transcript language so that
sentiment gold labels are known by construction.
"""
import json
from pathlib import Path

# name, ticker, sector, quarterly revenue ($M, base), annual growth %, gross margin %, op margin %, CEO, CFO, tone
_RAW = [
    ("Nimbus Cloudworks", "NMBZ", "Technology", 1840, 22.0, 71.0, 24.0, "Priya Raman", "Daniel Okafor", 0.7),
    ("Quantora Systems", "QNTZ", "Technology", 960, 9.0, 58.0, 17.0, "Elliot Hargrove", "Mei-Lin Zhao", 0.1),
    ("Helix Semiconductor", "HLXZ", "Technology", 2650, -4.0, 47.0, 14.0, "Tomas Brandt", "Sara Whitfield", -0.6),
    ("Vantage Software", "VNTZ", "Technology", 540, 15.0, 79.0, 21.0, "Grace Lindholm", "Omar Rashid", 0.4),
    ("Meridian Biotherapeutics", "MRDZ", "Healthcare", 410, 31.0, 82.0, 8.0, "Dr. Anika Sorensen", "Paul Detweiler", 0.6),
    ("Corvane Pharma", "CRVZ", "Healthcare", 3120, 2.0, 74.0, 29.0, "Walter Abernathy", "Lucia Ferrante", -0.1),
    ("Lumina Medical Devices", "LUMZ", "Healthcare", 1280, 7.0, 63.0, 19.0, "Hannah Brooks", "Vikram Desai", 0.3),
    ("Apex Health Services", "APXZ", "Healthcare", 4480, -2.0, 21.0, 5.0, "Raymond Teague", "Colleen Murphy", -0.5),
    ("Harborview Bancorp", "HRBZ", "Financials", 1710, 4.0, 100.0, 31.0, "Edmund Castellan", "Joyce Park", 0.0),
    ("Sterling Ridge Capital", "SRCZ", "Financials", 890, 12.0, 100.0, 38.0, "Naomi Feldstein", "Andre Kowalczyk", 0.5),
    ("Ironclad Insurance Group", "IRNZ", "Financials", 3380, -1.0, 100.0, 12.0, "Franklin Odom", "Beatrice Lang", -0.4),
    ("Solstice Renewables", "SLSZ", "Energy", 760, 28.0, 36.0, 12.0, "Camila Duarte", "Ian McAllister", 0.5),
    ("Blackmesa Petroleum", "BLKZ", "Energy", 5240, -9.0, 41.0, 18.0, "Gordon Whitlock", "Tanya Brennan", -0.7),
    ("Gridwell Utilities", "GRDZ", "Energy", 2210, 3.0, 44.0, 22.0, "Marguerite Dalton", "Soren Lindqvist", 0.1),
    ("Maple & Finch Retail", "MPFZ", "Consumer", 3950, 1.0, 34.0, 6.0, "Dennis Hartley", "Alicia Moreno", -0.2),
    ("Brightleaf Foods", "BLFZ", "Consumer", 1520, 5.0, 38.0, 13.0, "Yvonne Castellanos", "Terrence Boyd", 0.2),
    ("Velo Athletics", "VELZ", "Consumer", 2070, 11.0, 52.0, 16.0, "Jasper Quill", "Nadia Petrova", 0.5),
    ("Cobalt Aerospace", "CBLZ", "Industrials", 2890, 8.0, 24.0, 11.0, "Lawrence Mbeki", "Heidi Sandoval", 0.3),
    ("Ironbridge Logistics", "IRBZ", "Industrials", 1960, -6.0, 18.0, 7.0, "Patricia Voss", "Miguel Alvarado", -0.6),
    ("Fabrica Industrial", "FBRZ", "Industrials", 1430, 4.0, 29.0, 12.0, "Stefan Novak", "Rebecca Tanaka", 0.0),
]

KEYS = ("name", "ticker", "sector", "revenue_m", "growth_pct", "gross_margin", "op_margin", "ceo", "cfo", "tone")
COMPANIES = [dict(zip(KEYS, row)) for row in _RAW]

SECTORS = sorted({c["sector"] for c in COMPANIES})

if __name__ == "__main__":
    out = Path(__file__).parent / "companies.json"
    out.write_text(json.dumps(COMPANIES, indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(COMPANIES)} companies)")
