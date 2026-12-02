"""Изиграване на един мач между агенти."""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import List, Optional

from .agent import Agent
from .config import PLACE_POINTS, GameConfig
from .engine import Game
from .orders import Orders

COLORS = ["#d1495b", "#2e86ab", "#edae49", "#3b8e5a", "#8f5bb5", "#e07a1f", "#4a4e69", "#00a6a6"]


@dataclass
class AgentStats:
    name: str
    total_time: float = 0.0
    max_time: float = 0.0
    calls: int = 0
    slow: int = 0          # ходове над лимита
    discarded: int = 0     # ходове, при които заповедите са отхвърлени (над твърдия лимит)
    crashes: int = 0
    invalid: int = 0       # пропуснати заповеди
    first_error: Optional[str] = None

    @property
    def avg_ms(self) -> float:
        return 1000 * self.total_time / self.calls if self.calls else 0.0


@dataclass
class MatchResult:
    seed: int
    level: int
    map_name: str
    turns: int
    names: List[str]
    ranking: List[int]                 # номерата на империите от 1-во към последно място
    places: List[int]                  # place[i] = място на империя i (1 = първо)
    points: List[int]
    ratings: List[float]
    winner_by_hegemony: Optional[int]
    stats: List[AgentStats]
    replay: Optional[dict] = None
    dataset: Optional[List[dict]] = field(default=None, repr=False)


def play_match(agents: List[Agent], seed: int = 0, level: int = 2, map_name: str = "europe",
               balanced: bool = True, time_limit: float = 0.2, hard_limit: float = 1.0,
               record: bool = False, dataset: bool = False, names: Optional[List[str]] = None,
               config: Optional[GameConfig] = None) -> MatchResult:
    """Изиграва един мач.

    record=True  -> пази запис за зрителя (MatchResult.replay)
    dataset=True -> пази по ход и по империя наблюдение, заповеди и награда (MatchResult.dataset)
    """
    cfg = config or GameConfig(level=level, map_name=map_name, balanced=balanced)
    names = names or [getattr(a, "name", type(a).__name__) for a in agents]
    game = Game(len(agents), seed=seed, config=cfg, names=names)
    stats = [AgentStats(n) for n in names]
    rows: List[dict] = []
    replay_orders: List[dict] = []

    for i, a in enumerate(agents):
        try:
            a.reset(i, cfg)
        except Exception:  # noqa: BLE001
            stats[i].crashes += 1
            stats[i].first_error = stats[i].first_error or traceback.format_exc(limit=3)

    while not game.done:
        orders = {}
        turn_rows = {}
        for i, a in enumerate(agents):
            e = game.empires[i]
            if not e.alive:
                continue
            obs = game.observe(i)
            stats[i].invalid += len(obs.errors)
            t0 = time.perf_counter()
            try:
                o = a.act(obs)
                if not isinstance(o, Orders):
                    raise TypeError(f"act() трябва да върне Orders, а върна {type(o).__name__}")
            except Exception:  # noqa: BLE001
                o = Orders()
                stats[i].crashes += 1
                stats[i].first_error = stats[i].first_error or traceback.format_exc(limit=3)
            dt = time.perf_counter() - t0
            s = stats[i]
            s.calls += 1
            s.total_time += dt
            s.max_time = max(s.max_time, dt)
            if dt > time_limit:
                s.slow += 1
            if dt > hard_limit:
                s.discarded += 1
                o = Orders()
            orders[i] = o
            if dataset:
                turn_rows[i] = {"obs": obs.to_dict(), "orders": o.to_dict(), "rating_before": e.rating}
        if record:
            replay_orders.append({i: o.to_dict() for i, o in orders.items()})
        game.step(orders)
        if dataset:
            for i, r in turn_rows.items():
                r.update(match_seed=seed, turn=game.turn, empire=i, agent=names[i],
                         rating_after=game.empires[i].rating,
                         reward=game.empires[i].rating - r["rating_before"])
                rows.append(r)

    ranking = game.ranking()
    places = [0] * len(agents)
    for pos, eid in enumerate(ranking):
        places[eid] = pos + 1
    points = [PLACE_POINTS[p - 1] if p - 1 < len(PLACE_POINTS) else 0 for p in places]
    if dataset:
        for r in rows:
            r["final_place"] = places[r["empire"]]
    replay = _replay(game, names, ranking, replay_orders) if record else None
    return MatchResult(seed=seed, level=cfg.level, map_name=cfg.map_name, turns=game.turn, names=names,
                       ranking=ranking, places=places, points=points,
                       ratings=[round(e.rating, 5) for e in game.empires],
                       winner_by_hegemony=game.winner, stats=stats, replay=replay,
                       dataset=rows if dataset else None)


def _replay(game: Game, names: List[str], ranking: List[int], orders: List[dict]) -> dict:
    cs = game.countries
    return {
        "version": 1,
        "seed": game.seed,
        "level": game.cfg.level,
        "map": {
            "name": game.map_name,
            "nodes": [{"id": k, "name": cs[k].name, "x": cs[k].x, "y": cs[k].y} for k in game.order],
            "edges": [[a, b, kind] for a, b, kind in game.edges],
        },
        "empires": [{"id": i, "name": n, "color": COLORS[i % len(COLORS)]} for i, n in enumerate(names)],
        "frames": game.history,
        "orders": orders,
        "ranking": ranking,
    }
