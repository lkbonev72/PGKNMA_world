"""Какво вижда агентът в началото на всеки ход."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import BRANCHES, GameConfig


@dataclass
class CountryView:
    id: str
    name: str
    region: str
    owner: Optional[int]          # номер на империя или None за неутрална
    population: float
    capacity: float               # K: най-голямото население, което земята изхранва
    F: float                      # плодородие
    I: float                      # индустрия
    S: float                      # наука
    M: float                      # военен потенциал
    stability: float              # 0..1
    divisions: int                # армия в държавата (при неутрални: гарнизон)
    levels: Dict[str, int]        # подобрения: food, tech, science, army (0–5)
    fort: int                     # укрепления (0–3)
    native: bool                  # „родна“: не се брои за управленския капацитет U
    revolt: bool                  # бунт: не произвежда нищо
    land: List[str]               # съседи по суша
    sea: List[str]                # съседи по море
    labour: Optional[tuple] = None  # разпределение на труда (виждате само своето)

    @property
    def neighbors(self) -> List[str]:
        return self.land + self.sea


@dataclass
class EmpireView:
    id: int
    name: str
    alive: bool
    capital: Optional[str]
    countries: List[str]
    population: float
    divisions: int
    research: Dict[str, int]
    rating: float
    # запаси: виждате само своите (за другите са None)
    food: Optional[float] = None
    gold: Optional[float] = None
    tech: Optional[float] = None
    science: Optional[float] = None
    recruits: Optional[float] = None
    production: Optional[dict] = None   # какво е произвела империята миналия ход


@dataclass
class Observation:
    turn: int
    level: int
    me: int
    min_turns: int
    max_turns: int
    countries: Dict[str, CountryView]
    empires: Dict[int, EmpireView]
    prices: Dict[str, float]
    price_history: Dict[str, List[float]]
    events: List[dict]            # битки, превземания, бунтове от миналия ход
    errors: List[str]             # кои ваши заповеди от миналия ход бяха пропуснати и защо
    history: List[dict] = field(repr=False, default_factory=list)  # публични данни за всички минали ходове
    config: GameConfig = field(repr=False, default_factory=GameConfig)

    # ---- удобни методи ----
    @property
    def my(self) -> EmpireView:
        return self.empires[self.me]

    @property
    def my_countries(self) -> List[CountryView]:
        return [self.countries[c] for c in self.my.countries]

    def is_mine(self, cid: str) -> bool:
        return self.countries[cid].owner == self.me

    def neighbors(self, cid: str, sea: bool = True) -> List[CountryView]:
        c = self.countries[cid]
        ids = c.land + (c.sea if sea else [])
        return [self.countries[x] for x in ids]

    def is_sea_link(self, a: str, b: str) -> bool:
        return b in self.countries[a].sea

    def border_targets(self) -> List[CountryView]:
        """Чужди и неутрални държави, които граничат с ваша."""
        seen, out = set(), []
        for c in self.my_countries:
            for n in self.neighbors(c.id):
                if n.owner != self.me and n.id not in seen:
                    seen.add(n.id)
                    out.append(n)
        return out

    def food_need(self, cid: Optional[str] = None) -> float:
        """Колко храна изяждат за един ход държава (или цялата империя)."""
        cfg = self.config
        cs = [self.countries[cid]] if cid else self.my_countries
        return sum(c.population * cfg.food_per_pop + c.divisions * cfg.food_per_division for c in cs)

    def output(self, cid: str, sector: str, share: float = 1.0) -> float:
        """Колко произвежда държавата в сектор при даден дял на труда (без случайност)."""
        cfg, c = self.config, self.countries[cid]
        if c.revolt:
            return 0.0
        coef = {"food": c.F, "tech": c.I, "science": c.S, "army": c.M}[sector]
        r = self.empires[c.owner].research if c.owner is not None else {b: 0 for b in BRANCHES}
        bonus = 1 + cfg.sector_bonus * c.levels[sector]
        if sector == "food":
            bonus *= 1 + cfg.agro_food_bonus * r["agro"]
        elif sector == "tech":
            bonus *= 1 + cfg.industry_tech_bonus * r["industry"]
        return cfg.base_output * c.population * c.stability * share * coef * bonus

    def research_cost(self, branch: str) -> float:
        lvl = self.my.research[branch]
        return self.config.research_cost(lvl + 1)

    def attack_strength(self, n: int, sea: bool = False, empire: Optional[int] = None) -> float:
        """Сила на атака с n дивизии, без случайния множител ε."""
        cfg = self.config
        e = self.me if empire is None else empire
        b = cfg.military_combat_bonus * self.empires[e].research["military"]
        s = n * (1 + b)
        return s * cfg.sea_attack_factor if sea else s

    def defense_strength(self, cid: str) -> float:
        """Сила на защитата на държава, без случайния множител ε."""
        cfg, c = self.config, self.countries[cid]
        b = cfg.military_combat_bonus * self.empires[c.owner].research["military"] if c.owner is not None else 0.0
        return c.divisions * (1 + b + cfg.fort_bonus * c.fort + cfg.defender_bonus)

    def to_dict(self, include_history: bool = False) -> dict:
        from dataclasses import asdict
        d = {
            "turn": self.turn, "level": self.level, "me": self.me,
            "countries": {k: asdict(v) for k, v in self.countries.items()},
            "empires": {str(k): asdict(v) for k, v in self.empires.items()},
            "prices": dict(self.prices),
            "events": list(self.events),
            "errors": list(self.errors),
        }
        if include_history:
            d["history"] = self.history
        return d
