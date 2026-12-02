"""Тестове на двигателя:  python -m pytest -q"""
import time
from pathlib import Path

import pytest

from empire import Game, GameConfig, Orders, play_match
from empire.bots import BOTS
from empire.dataset import flatten
from empire.loader import load_agent_class
from empire.market import clear

ROOT = Path(__file__).resolve().parents[1]


def all_bots():
    return [cls() for cls in BOTS.values()]


@pytest.mark.parametrize("level", [0, 1, 2])
def test_levels_run(level):
    agents = all_bots()[:1] if level == 0 else all_bots()
    r = play_match(agents, seed=3, level=level)
    assert 90 <= r.turns <= 110
    assert sorted(r.places) == list(range(1, len(agents) + 1))
    assert all(s.crashes == 0 for s in r.stats)


def test_deterministic():
    a = play_match(all_bots(), seed=11, level=2, record=True)
    b = play_match(all_bots(), seed=11, level=2, record=True)
    assert a.ratings == b.ratings
    assert a.replay["frames"][-1] == b.replay["frames"][-1]


def test_balkans_map():
    r = play_match(all_bots()[:4], seed=2, level=2, map_name="balkans")
    assert r.turns > 0


def test_fast_enough():
    t0 = time.perf_counter()
    play_match(all_bots(), seed=5, level=2)
    assert time.perf_counter() - t0 < 2.0


def test_bad_orders_do_not_crash():
    g = Game(2, seed=1, config=GameConfig(level=2))
    o = Orders()
    o.labour = {"XX": (1, 0, 0, 0), g.empires[0].capital: ("a", 1)}
    o.research = "magic"
    o.upgrades = [("BG", "food"), ("XX",), (g.empires[0].capital, "castle")]
    o.build = {"XX": 3, g.empires[0].capital: "many"}
    o.moves = [("XX", "YY", 1), (g.empires[0].capital, "IS", 1), (1, 2)]
    o.disband = {"XX": 1}
    o.buy("gold", 1, 1).sell("food", -5, 1).buy("food", 1e9, 1e9)
    g.step({0: o, 1: None})
    assert len(g.empires[0].errors) >= 8
    assert g.empires[0].gold >= 0


def test_market_single_price():
    p, buys, sells = clear([(0, 10, 1.5)], [(1, 10, 0.8)], 0.5, 2.0, 1.0)
    assert 0.8 <= p <= 1.5
    assert buys[0] == pytest.approx(10) and sells[1] == pytest.approx(10)
    # само продавач: световният търговец купува на пода
    p, buys, sells = clear([], [(1, 5, 0.1)], 0.5, 2.0, 1.0)
    assert p == 0.5 and sells[1] == pytest.approx(5)
    # само купувач под тавана: няма сделка
    p, buys, sells = clear([(0, 5, 1.0)], [], 0.5, 2.0, 1.0)
    assert not buys


def test_conquest_happens_and_overextension_hurts():
    g = Game(1, seed=4, config=GameConfig(level=2))
    e = g.empires[0]
    cap = g.countries[e.capital]
    target = next(n for n in cap.land if g.countries[n].owner is None)
    cap.divisions = 40
    g.step({0: Orders().move(cap.id, target, 39)})
    assert g.countries[target].owner == 0
    assert g.countries[target].stability < 0.5


def test_history_and_dataset():
    r = play_match(all_bots(), seed=8, level=2, dataset=True)
    assert len(r.dataset) > 300
    flat = flatten(r.dataset[0], "m1")
    assert flat["turn"] == 1 and 0 < flat["labour_food"] <= 1
    g = Game(2, seed=1, config=GameConfig(level=2))
    g.step({})
    obs = g.observe(0)
    assert len(obs.history) == 2 and obs.history[-1]["turn"] == 1


def test_loader_template_and_example():
    cls, label = load_agent_class(str(ROOT / "agents" / "template"))
    r = play_match([cls()] + all_bots()[1:], seed=1, level=2)
    assert r.stats[0].crashes == 0
    cls2, _ = load_agent_class(str(ROOT / "examples" / "agent_s_istoriya"))
    assert cls2 is not cls
