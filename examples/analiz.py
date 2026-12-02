"""Кой как играе? Прост анализ на turns.csv без външни библиотеки.

    python -m empire.arena --agents bots:balanced bots:militarist bots:scientist bots:trader bots:farmer bots:random --matches 100 --data --out moi_danni
    python examples/analiz.py moi_danni/data/turns.csv
"""
import csv
import sys
from collections import defaultdict
from statistics import mean

path = sys.argv[1] if len(sys.argv) > 1 else "arena_out/data/turns.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8")))
print(f"{len(rows)} реда от {len({r['match'] for r in rows})} мача\n")

by_agent = defaultdict(list)
for r in rows:
    by_agent[r["agent"]].append(r)

cols = ["labour_food", "labour_tech", "labour_science", "labour_army"]
print(f"{'агент':<16}{'място':>6}{'храна':>7}{'техн.':>7}{'наука':>7}{'армия':>7}{'атаки/мач':>11}")
for agent, rs in sorted(by_agent.items(), key=lambda kv: mean(float(r["final_place"]) for r in kv[1])):
    place = mean(float(r["final_place"]) for r in rs)
    lab = [mean(float(r[c]) for r in rs) for c in cols]
    matches = len({r["match"] for r in rs})
    attacks = sum(int(r["n_attacks"]) for r in rs) / matches
    print(f"{agent:<16}{place:>6.2f}" + "".join(f"{x:>7.2f}" for x in lab) + f"{attacks:>11.1f}")

# Колко държави имат победителите на всеки 10 хода?
print("\nСредно държави на победителя по ходове:")
winners = [r for r in rows if r["final_place"] == "1"]
for t in range(10, 111, 10):
    at = [int(r["countries"]) for r in winners if int(r["turn"]) == t]
    if at:
        print(f"  ход {t:>3}: {mean(at):.1f}")
