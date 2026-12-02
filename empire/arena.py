"""Арената: турнир между много агенти и много мачове.

Стенд за групите (сравнете агента си с ботовете):
    python -m empire.arena --agents agents/alpha bots:balanced bots:militarist --matches 50

Турнир на учителя (взима агентите от GitHub по таг):
    python -m empire.arena --teams teams.csv --tag proba-1 --matches 200 --data --replays 5

teams.csv:
    group,repo,folder
    alpha,https://github.com/ученик/pgknma-alpha.git,
    beta,https://github.com/друг/pgknma-beta.git,agent
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from ._cli import fix_console, md_table, table
from .config import GameConfig
from .dataset import CsvWriter, write_match
from .loader import load_agent_class
from .runner import play_match
from .viewer import write_html

FILL_BOTS = ["bots:balanced", "bots:militarist", "bots:scientist", "bots:trader", "bots:farmer", "bots:random"]
SEATS = {"europe": 6, "balkans": 4}


# ------------------------------------------------------------------ GitHub
def git(*args, cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def fetch_teams(teams_csv: str, tag: Optional[str], work: Path) -> Dict[str, str]:
    """Клонира/обновява хранилищата на групите. Връща {група: папка с агента}."""
    out = {}
    with open(teams_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        group = (row.get("group") or "").strip()
        repo = (row.get("repo") or "").strip()
        sub = (row.get("folder") or "").strip()
        if not group or not repo or group.startswith("#"):
            continue
        dest = work / "teams" / group
        if (dest / ".git").exists():
            r = git("fetch", "--quiet", "--tags", "--force", "origin", cwd=dest)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            r = git("clone", "--quiet", repo, str(dest))
        if r.returncode != 0:
            print(f"✗ {group}: не мога да изтегля {repo}\n  {r.stderr.strip()}")
            continue
        ref = f"tags/{tag}" if tag else "origin/HEAD"
        r = git("checkout", "--quiet", "--force", ref, cwd=dest)
        if r.returncode != 0:
            print(f"✗ {group}: няма таг '{tag}' – групата не е подала агент")
            continue
        commit = git("rev-parse", "--short", "HEAD", cwd=dest).stdout.strip()
        folder = dest / sub if sub else dest
        print(f"✓ {group}: {ref} ({commit})")
        out[group] = str(folder)
    return out


# ------------------------------------------------------------------- мачове
_worker_cache = {}


def _run_one(job: dict) -> dict:
    """Изпълнява се в отделен процес: един мач."""
    agents, names = [], []
    for spec, label in zip(job["specs"], job["labels"]):
        if spec not in _worker_cache:
            _worker_cache[spec] = load_agent_class(spec)[0]
        agents.append(_worker_cache[spec]())
        names.append(label)
    cfg = GameConfig(level=job["level"], map_name=job["map"], balanced=job["balanced"])
    r = play_match(agents, seed=job["seed"], config=cfg, names=names,
                   record=job["replay"] is not None, dataset=job["data"] is not None)
    flat = []
    if job["data"] is not None:
        flat = write_match(job["data"], job["match_id"], r.dataset)
    if job["replay"] is not None:
        write_html(r.replay, job["replay"])
    return {
        "match_id": job["match_id"], "seed": job["seed"], "labels": names, "places": r.places,
        "points": r.points, "ratings": r.ratings, "turns": r.turns, "hegemony": r.winner_by_hegemony,
        "stats": [{"avg_ms": s.avg_ms, "max_ms": 1000 * s.max_time, "slow": s.slow, "crashes": s.crashes,
                   "invalid": s.invalid, "discarded": s.discarded, "error": s.first_error} for s in r.stats],
        "flat": flat,
    }


def schedule(participants: List[str], n_matches: int, seats: int, fill: bool, rng: random.Random) -> List[List[str]]:
    """Кой играе във всеки мач. Всеки участник играе приблизително еднакъв брой мачове."""
    plays = {p: 0 for p in participants}
    out = []
    fillers = [b for b in FILL_BOTS if b not in participants]
    for m in range(n_matches):
        if len(participants) <= seats:
            chosen = list(participants)
        else:
            pool = sorted(participants, key=lambda p: (plays[p], rng.random()))
            chosen = pool[:seats]
        if fill and len(chosen) < seats:
            k = seats - len(chosen)
            start = m % max(1, len(fillers))
            extra = [fillers[(start + i) % len(fillers)] for i in range(min(k, len(fillers)))]
            chosen += extra
        for p in chosen:
            if p in plays:
                plays[p] += 1
        rng.shuffle(chosen)
        out.append(chosen)
    return out


def main(argv=None) -> int:
    fix_console()
    ap = argparse.ArgumentParser(description="Турнир PGKNMA World")
    ap.add_argument("--agents", nargs="*", default=[], help="папки с агенти и/или bots:<име>")
    ap.add_argument("--teams", help="CSV с групите (group,repo,folder) – агентите се теглят от GitHub")
    ap.add_argument("--tag", help="кой git таг да се вземе от хранилищата на групите (напр. proba-1)")
    ap.add_argument("--matches", type=int, default=50)
    ap.add_argument("--level", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--map", default="europe", choices=list(SEATS))
    ap.add_argument("--real", action="store_true", help="реални данни вместо балансиран режим")
    ap.add_argument("--no-fill", action="store_true", help="не допълвай с ботове до пълна маса")
    ap.add_argument("--seed", type=int, default=1, help="начален seed; мач i използва seed+i")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="arena_out")
    ap.add_argument("--data", action="store_true", help="запиши набор от данни за всеки мач (out/data)")
    ap.add_argument("--replays", type=int, default=3, help="колко мача да се запишат за зрителя")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    specs: Dict[str, str] = {}   # етикет -> спецификация
    for s in a.agents:
        try:
            _, label = load_agent_class(s)
        except Exception as ex:  # noqa: BLE001
            print(f"✗ {s}: {ex}")
            continue
        while label in specs:
            label += "*"
        specs[label] = s
    if a.teams:
        from .validate import check
        for group, folder in fetch_teams(a.teams, a.tag, out / "work").items():
            res = check(folder, matches=1, level=a.level, verbose=False)
            if not res["ok"]:
                print(f"✗ {group} е изключена: {'; '.join(res['problems'])}")
                continue
            specs[group] = folder
    if not specs:
        print("Няма агенти за турнира.")
        return 1

    seats = 1 if a.level == 0 else SEATS[a.map]
    fill = not a.no_fill and a.level > 0
    rng = random.Random(a.seed)
    tables = schedule(list(specs.values()), a.matches, seats, fill, rng)
    labels_of = {v: k for k, v in specs.items()}
    jobs = []
    for i, specs_i in enumerate(tables):
        mid = f"m{i + 1:04d}"
        labels = [labels_of.get(s) or load_agent_class(s)[1] for s in specs_i]
        jobs.append({
            "match_id": mid, "seed": a.seed + i, "specs": specs_i, "labels": labels, "level": a.level,
            "map": a.map, "balanced": not a.real,
            "data": str(out / "data") if a.data else None,
            "replay": str(out / "replays" / f"{mid}.html") if i < a.replays else None,
        })

    print(f"\n{len(jobs)} мача, ниво {a.level}, карта {a.map}, {a.workers} процеса…")
    t0 = time.time()
    results = []
    csvw = CsvWriter(out / "data") if a.data else None
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for k, res in enumerate(ex.map(_run_one, jobs, chunksize=1)):
                results.append(res)
                if csvw:
                    csvw.add(res["flat"])
                _progress(k + 1, len(jobs))
    else:
        for k, job in enumerate(jobs):
            res = _run_one(job)
            results.append(res)
            if csvw:
                csvw.add(res["flat"])
            _progress(k + 1, len(jobs))
    if csvw:
        csvw.close()
    print(f"\nГотово за {time.time() - t0:.0f} s")
    report(results, out, a)
    return 0


def _progress(k: int, n: int) -> None:
    if k == n or k % max(1, n // 20) == 0:
        print(f"  {k}/{n}", flush=True)


def report(results: List[dict], out: Path, a) -> None:
    per = defaultdict(lambda: {"points": [], "ratings": [], "places": [], "avg_ms": [], "max_ms": 0.0,
                               "slow": 0, "crashes": 0, "invalid": 0, "discarded": 0, "error": None})
    with open(out / "matches.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["match", "seed", "agent", "place", "points", "rating", "turns"])
        for r in results:
            for i, lab in enumerate(r["labels"]):
                d = per[lab]
                d["points"].append(r["points"][i])
                d["ratings"].append(r["ratings"][i])
                d["places"].append(r["places"][i])
                st = r["stats"][i]
                d["avg_ms"].append(st["avg_ms"])
                d["max_ms"] = max(d["max_ms"], st["max_ms"])
                for k in ("slow", "crashes", "invalid", "discarded"):
                    d[k] += st[k]
                d["error"] = d["error"] or st["error"]
                w.writerow([r["match_id"], r["seed"], lab, r["places"][i], r["points"][i], r["ratings"][i], r["turns"]])

    rows = []
    for lab, d in per.items():
        n = len(d["points"])
        mean = statistics.mean(d["points"])
        ci = 1.96 * statistics.stdev(d["points"]) / math.sqrt(n) if n > 1 else 0.0
        rows.append([lab, n, mean, ci, statistics.mean(d["ratings"]), d["places"].count(1),
                     statistics.mean(d["places"]), statistics.mean(d["avg_ms"]), d["max_ms"],
                     d["crashes"], d["invalid"]])
    rows.sort(key=lambda r: -r[2])
    headers = ["#", "Агент", "Мачове", "Точки (ср.)", "±95%", "Рейтинг", "Победи", "Място (ср.)",
               "ms/ход", "max ms", "Грешки", "Пропуснати"]
    pretty = [[k + 1, r[0], r[1], f"{r[2]:.2f}", f"{r[3]:.2f}", f"{r[4]:.3f}", r[5], f"{r[6]:.2f}",
               f"{r[7]:.1f}", f"{r[8]:.0f}", r[9], r[10]] for k, r in enumerate(rows)]
    print()
    print(table(headers, pretty, right=(0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)))
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(pretty)
    title = f"# Резултати – ниво {a.level}, {len(results)} мача" + (f", таг {a.tag}" if a.tag else "")
    (out / "results.md").write_text(title + "\n\n" + md_table(headers, pretty) + "\n", encoding="utf-8")
    for lab, d in per.items():
        if d["error"]:
            print(f"\nПърва грешка на {lab}:\n{d['error']}")
    print(f"\nТаблицата е в {out / 'results.md'}; записите за зрителя са в {out / 'replays'}")
    if a.data:
        print(f"Данните за обучение са в {out / 'data'} (turns.csv и matches/*.jsonl.gz)")


if __name__ == "__main__":
    sys.exit(main())
