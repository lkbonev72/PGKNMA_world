"""Заповедите, които агентът връща всеки ход."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class MarketOrder:
    good: str        # "food" или "tech"
    side: str        # "buy" или "sell"
    qty: float       # количество
    price: float     # най-висока цена при покупка / най-ниска при продажба


@dataclass
class Orders:
    """Какво прави империята този ход.

    Всичко е по желание: празни заповеди означават „продължавай както досега“.
    """
    # държава -> (храна, технологии, наука, армия); числата се нормират до сума 1
    labour: Dict[str, Tuple[float, float, float, float]] = field(default_factory=dict)
    # клон на науката, в който отиват научните точки: agro, industry, military, governance
    research: Optional[str] = None
    # подобрения: (държава, сектор), сектор е food, tech, science, army или fort
    upgrades: List[Tuple[str, str]] = field(default_factory=list)
    # нови дивизии: държава -> брой
    build: Dict[str, int] = field(default_factory=dict)
    # разпускане на дивизии: държава -> брой (спестява храна и злато)
    disband: Dict[str, int] = field(default_factory=dict)
    # движение и атаки: (от, към, брой дивизии)
    moves: List[Tuple[str, str, int]] = field(default_factory=list)
    # поръчки на пазара
    market: List[MarketOrder] = field(default_factory=list)

    # ---- удобни методи ----
    def set_labour(self, country: str, food: float, tech: float, science: float, army: float = 0.0) -> "Orders":
        self.labour[country] = (food, tech, science, army)
        return self

    def upgrade(self, country: str, sector: str) -> "Orders":
        self.upgrades.append((country, sector))
        return self

    def build_divisions(self, country: str, n: int) -> "Orders":
        self.build[country] = self.build.get(country, 0) + int(n)
        return self

    def disband_divisions(self, country: str, n: int) -> "Orders":
        self.disband[country] = self.disband.get(country, 0) + int(n)
        return self

    def move(self, src: str, dst: str, n: int) -> "Orders":
        self.moves.append((src, dst, int(n)))
        return self

    def buy(self, good: str, qty: float, max_price: float) -> "Orders":
        self.market.append(MarketOrder(good, "buy", qty, max_price))
        return self

    def sell(self, good: str, qty: float, min_price: float) -> "Orders":
        self.market.append(MarketOrder(good, "sell", qty, min_price))
        return self

    # ---- за записите и наборите от данни ----
    def to_dict(self) -> dict:
        return {
            "labour": {k: [round(float(x), 4) for x in v] for k, v in self.labour.items()},
            "research": self.research,
            "upgrades": [list(u) for u in self.upgrades],
            "build": dict(self.build),
            "disband": dict(self.disband),
            "moves": [list(m) for m in self.moves],
            "market": [[m.good, m.side, round(float(m.qty), 3), round(float(m.price), 3)] for m in self.market],
        }

    @staticmethod
    def from_dict(d: dict) -> "Orders":
        o = Orders()
        o.labour = {k: tuple(v) for k, v in (d.get("labour") or {}).items()}
        o.research = d.get("research")
        o.upgrades = [tuple(u) for u in d.get("upgrades") or []]
        o.build = dict(d.get("build") or {})
        o.disband = dict(d.get("disband") or {})
        o.moves = [tuple(m) for m in d.get("moves") or []]
        o.market = [MarketOrder(*m) for m in d.get("market") or []]
        return o
