"""Изиграва един мач и записва страница за зрителя.

Примери (от главната папка на хранилището):
    python -m empire.play agents/template bots:farmer bots:militarist bots:balanced
    python -m empire.play agents/template --level 0
    python -m empire.play --level 2 --seed 7 --out replays/m7.html      (само ботове)
"""
from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from ._cli import fix_console, table
from .bots import BOTS
from .loader import make_agent
from .runner import play_match
from .viewer import write_html, write_json


def main(argv=None) -> int:
    fix_console()
    ap = argparse.ArgumentParser(description="Изиграва един мач PGKNMA World")
    ap.add_argument("agents", nargs="*", help="папки с агенти или bots:<име>; без аргументи – всички ботове")
    ap.add_argument("--level", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--map", default="europe", choices=["europe", "balkans"])
    ap.add_argument("--real", action="store_true", help="реални данни вместо балансиран режим")
    ap.add_argument("--out", default="replays/match.html", help="къде да се запише страницата")
    ap.add_argument("--json", action="store_true", help="запиши и replay.json до страницата")
    ap.add_argument("--open", action="store_true", help="отвори страницата в браузъра")
    a = ap.parse_args(argv)

    specs = a.agents or [f"bots:{k}" for k in BOTS]
    if a.level == 0:
        specs = specs[:1]
    agents, names = [], []
    for s in specs:
        ag, label = make_agent(s)
        agents.append(ag)
        names.append(label)
    r = play_match(agents, seed=a.seed, level=a.level, map_name=a.map, balanced=not a.real,
                   record=True, names=names)

    rows = []
    for eid in r.ranking:
        st = r.stats[eid]
        rows.append([r.places[eid], names[eid], f"{r.ratings[eid]:.3f}", r.points[eid],
                     f"{st.avg_ms:.2f}", f"{1000 * st.max_time:.0f}", st.invalid, st.crashes])
    print(f"Ниво {a.level}, карта {a.map}, seed {a.seed}, {r.turns} хода"
          + (f", хегемония: {names[r.winner_by_hegemony]}" if r.winner_by_hegemony is not None else ""))
    print(table(["Място", "Агент", "Рейтинг", "Точки", "ms/ход", "max ms", "Пропуснати", "Грешки"], rows,
                right=(0, 2, 3, 4, 5, 6, 7)))
    for eid, st in enumerate(r.stats):
        if st.first_error:
            print(f"\nГрешка в {names[eid]}:\n{st.first_error}")
    out = write_html(r.replay, a.out)
    if a.json:
        write_json(r.replay, Path(a.out).with_suffix(".json"))
    print(f"\nЗаписът е в {out} – отворете го в браузър.")
    if a.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
