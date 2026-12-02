"""Проверява агент, преди да го подадете.

    python -m empire.validate agents/<група>

Същата проверка прави и арената. Ако тук всичко е ✓, агентът ще бъде допуснат.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from ._cli import fix_console
from .bots import BOTS
from .loader import load_agent_class
from .runner import play_match

MAX_SIZE_MB = 50
SOFT_MS = 200
OPPONENTS = ["balanced", "militarist", "scientist", "trader", "farmer"]


def folder_size_mb(folder: Path) -> float:
    total = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".venv", "venv", ".idea")]
        total += sum((Path(root) / f).stat().st_size for f in files)
    return total / 1e6


def check(spec: str, matches: int = 3, level: int = 2, verbose: bool = True) -> dict:
    """Връща {'ok': bool, 'problems': [...], 'warnings': [...], ...}."""
    problems, warnings, info = [], [], {}
    say = print if verbose else (lambda *a, **k: None)
    p = Path(spec)
    folder = p if p.is_dir() else p.parent
    if not (folder / "agent.py").exists():
        problems.append(f"няма файл {folder / 'agent.py'}")
        say(f"✗ {problems[-1]}")
        return {"ok": False, "problems": problems, "warnings": warnings}
    say(f"✓ намерен {folder / 'agent.py'}")

    size = folder_size_mb(folder)
    info["size_mb"] = round(size, 2)
    if size > MAX_SIZE_MB:
        problems.append(f"папката е {size:.1f} MB, а лимитът е {MAX_SIZE_MB} MB")
        say(f"✗ {problems[-1]}")
    else:
        say(f"✓ размер {size:.1f} MB (лимит {MAX_SIZE_MB} MB)")

    try:
        cls, label = load_agent_class(str(folder))
        info["name"] = label
        say(f"✓ класът {cls.__name__} се зарежда (име в таблицата: {label})")
    except Exception as ex:  # noqa: BLE001
        problems.append(f"агентът не се зарежда: {type(ex).__name__}: {ex}")
        say(f"✗ {problems[-1]}")
        return {"ok": False, "problems": problems, "warnings": warnings, **info}

    slow = crashes = invalid = calls = 0
    max_ms = total_ms = 0.0
    places = []
    first_error = None
    for i in range(matches):
        agents = [cls()] + [BOTS[k]() for k in OPPONENTS]
        names = [label] + [BOTS[k].name for k in OPPONENTS]
        r = play_match(agents, seed=9000 + i, level=level, names=names)
        st = r.stats[0]
        slow += st.slow
        crashes += st.crashes
        invalid += st.invalid
        calls += st.calls
        total_ms += 1000 * st.total_time
        max_ms = max(max_ms, 1000 * st.max_time)
        places.append(r.places[0])
        first_error = first_error or st.first_error
    avg_ms = total_ms / calls if calls else 0.0
    info.update(avg_ms=round(avg_ms, 2), max_ms=round(max_ms, 1), places=places)
    say(f"✓ изигра {matches} мача на ниво {level}: места {places} (срещу 5 бота)")

    if crashes:
        problems.append(f"агентът хвърли грешка {crashes} пъти")
        say(f"✗ {problems[-1]}\n{first_error}")
    else:
        say("✓ без грешки")
    if avg_ms > SOFT_MS:
        problems.append(f"средно {avg_ms:.0f} ms на ход, лимитът е {SOFT_MS} ms")
        say(f"✗ {problems[-1]}")
    elif slow:
        warnings.append(f"{slow} хода над {SOFT_MS} ms (най-бавният {max_ms:.0f} ms); над 1000 ms заповедите се отхвърлят")
        say(f"! {warnings[-1]}")
    else:
        say(f"✓ време: средно {avg_ms:.2f} ms, най-много {max_ms:.0f} ms на ход")
    if invalid:
        warnings.append(f"{invalid} пропуснати заповеди – вижте obs.errors в агента")
        say(f"! {warnings[-1]}")
    ok = not problems
    say("\nГОТОВ ЗА ПОДАВАНЕ" if ok else "\nИМА ПРОБЛЕМИ – оправете ги преди подаване")
    return {"ok": ok, "problems": problems, "warnings": warnings, **info}


def main(argv=None) -> int:
    fix_console()
    ap = argparse.ArgumentParser(description="Проверка на агент преди подаване")
    ap.add_argument("agent", help="папката на агента, напр. agents/alpha")
    ap.add_argument("--matches", type=int, default=3)
    ap.add_argument("--level", type=int, default=2, choices=[0, 1, 2])
    a = ap.parse_args(argv)
    res = check(a.agent, matches=a.matches, level=a.level)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
