"""Наборите от данни от мачовете – за анализ и машинно обучение.

Всеки мач може да запише:
  * matches/<мач>.jsonl.gz – един ред на ход и империя: пълното наблюдение (obs),
    заповедите (orders) и наградата (промяната на рейтинга);
  * turns.csv – една таблица с по едни и същи числа за всички ходове на всички мачове
    (удобно за pandas).

Четене в Python:
    import pandas as pd
    df = pd.read_csv("data/turns.csv")

    from empire.dataset import read_jsonl
    for row in read_jsonl("data/matches/m0001.jsonl.gz"):
        obs, orders = row["obs"], row["orders"]
"""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Iterator, List

from .config import BRANCHES

CSV_FIELDS = [
    "match", "seed", "turn", "empire", "agent", "level",
    "countries", "population", "divisions", "food", "gold", "tech", "science", "recruits",
    "prod_food", "prod_tech", "prod_science", "prod_recruits", "prod_gold",
    *[f"research_{b}" for b in BRANCHES],
    "labour_food", "labour_tech", "labour_science", "labour_army",
    "order_research", "n_upgrades", "n_build", "n_moves", "n_attacks",
    "buy_food", "sell_food", "buy_tech", "sell_tech",
    "price_food", "price_tech",
    "rating", "reward", "rating_after", "final_place",
]


def flatten(row: dict, match_id: str) -> dict:
    obs, orders = row["obs"], row["orders"]
    me = str(obs["me"])
    my = obs["empires"][me]
    own = [obs["countries"][c] for c in my["countries"]]
    pop = sum(c["population"] for c in own) or 1.0
    lab = [0.0, 0.0, 0.0, 0.0]
    for c in own:
        lab_c = orders["labour"].get(c["id"]) or c["labour"] or (0, 0, 0, 0)
        s = sum(lab_c) or 1.0
        for i in range(4):
            lab[i] += c["population"] * lab_c[i] / s
    attacks = sum(1 for m in orders["moves"] if obs["countries"].get(m[1], {}).get("owner") != obs["me"])
    mk = {(g, side): 0.0 for g in ("food", "tech") for side in ("buy", "sell")}
    for g, side, q, _ in orders["market"]:
        if (g, side) in mk:
            mk[(g, side)] += q
    prod = my.get("production") or {}
    out = {
        "match": match_id, "seed": row["match_seed"], "turn": row["turn"], "empire": obs["me"],
        "agent": row["agent"], "level": obs["level"],
        "countries": len(own), "population": round(sum(c["population"] for c in own), 3),
        "divisions": my["divisions"], "food": my["food"], "gold": my["gold"], "tech": my["tech"],
        "science": my["science"], "recruits": my["recruits"],
        "prod_food": prod.get("food"), "prod_tech": prod.get("tech"), "prod_science": prod.get("science"),
        "prod_recruits": prod.get("recruits"), "prod_gold": prod.get("gold"),
        "labour_food": round(lab[0] / pop, 4), "labour_tech": round(lab[1] / pop, 4),
        "labour_science": round(lab[2] / pop, 4), "labour_army": round(lab[3] / pop, 4),
        "order_research": orders["research"], "n_upgrades": len(orders["upgrades"]),
        "n_build": sum(orders["build"].values()), "n_moves": len(orders["moves"]), "n_attacks": attacks,
        "buy_food": mk[("food", "buy")], "sell_food": mk[("food", "sell")],
        "buy_tech": mk[("tech", "buy")], "sell_tech": mk[("tech", "sell")],
        "price_food": obs["prices"]["food"], "price_tech": obs["prices"]["tech"],
        "rating": round(row["rating_before"], 6), "reward": round(row["reward"], 6),
        "rating_after": round(row["rating_after"], 6), "final_place": row.get("final_place"),
    }
    for b in BRANCHES:
        out[f"research_{b}"] = my["research"][b]
    return out


def write_match(folder: str | Path, match_id: str, rows: List[dict]) -> List[dict]:
    """Записва пълните данни за един мач и връща плоските редове за turns.csv."""
    d = Path(folder) / "matches"
    d.mkdir(parents=True, exist_ok=True)
    flat = []
    with gzip.open(d / f"{match_id}.jsonl.gz", "wt", encoding="utf-8") as g:
        for r in rows:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
            flat.append(flatten(r, match_id))
    return flat


class CsvWriter:
    """Добавя редове към <папка>/turns.csv."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "turns.csv"
        new = not self.path.exists()
        self._f = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=CSV_FIELDS)
        if new:
            self._w.writeheader()

    def add(self, flat_rows: List[dict]) -> None:
        self._w.writerows(flat_rows)
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def read_jsonl(path: str | Path) -> Iterator[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
