"""Зареждане на картите и данните за държавите."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

DATA = Path(__file__).parent / "data"

MAPS = {
    "europe": "Европа, 33 държави (за състезанието)",
    "balkans": "Южна Европа и Балканите, 11 държави (за уроци и бързо обучение)",
}


def load_countries() -> Dict[str, dict]:
    out = {}
    with open(DATA / "countries.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["id"]] = {
                "id": row["id"],
                "name": row["name"],
                "region": row["region"],
                "lon": float(row["lon"]),
                "lat": float(row["lat"]),
                "population": float(row["population"]),
                "F": float(row["F"]),
                "I": float(row["I"]),
                "S": float(row["S"]),
                "M": float(row["M"]),
                "start": row["start"] == "1",
            }
    return out


def load_map(name: str = "europe") -> dict:
    """Връща {'countries': {...}, 'land': [[a,b],...], 'sea': [[a,b],...]}."""
    if name not in MAPS:
        raise ValueError(f"Непозната карта '{name}'. Има: {', '.join(MAPS)}")
    countries = load_countries()
    with open(DATA / "map_europe.json", encoding="utf-8") as f:
        graph = json.load(f)
    if name == "balkans":
        keep = {k for k, c in countries.items() if c["region"] == "Южна Европа и Балканите"}
        countries = {k: c for k, c in countries.items() if k in keep}
        # по-малката карта има повече стартови места
        for k in ("IT", "HR", "RS", "GR", "BG", "RO", "AL"):
            countries[k]["start"] = True
    land = [e for e in graph["land"] if e[0] in countries and e[1] in countries]
    sea = [e for e in graph["sea"] if e[0] in countries and e[1] in countries]
    return {"name": name, "countries": countries, "land": land, "sea": sea}


def xy(lon: float, lat: float) -> List[float]:
    """Проекция за зрителя (приблизителна, за картинка)."""
    return [round((lon + 22) * 14, 1), round((68 - lat) * 22, 1)]
