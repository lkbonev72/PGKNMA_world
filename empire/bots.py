"""Базови ботове с отворен код. Четете ги, копирайте ги, бийте ги.

Всеки бот е прост набор от правила. Използвайте ги като опоненти на стенда
и като „учители“ за клониране на поведение.
"""
from __future__ import annotations

import random
from typing import Dict, List

from .agent import Agent
from .config import BRANCHES, UPGRADES
from .observation import CountryView, Observation
from .orders import Orders


# ----------------------------------------------------------------- помощни
def food_share(obs: Observation, c: CountryView, margin: float = 1.1) -> float:
    """Какъв дял от хората трябва да работят на полето, за да се изхрани държавата."""
    full = obs.output(c.id, "food", 1.0)
    if full <= 0:
        return 1.0
    return min(1.0, obs.food_need(c.id) * margin / full)


def set_economy(obs: Observation, o: Orders, tech: float, science: float, army: float,
                margin: float = 1.1, granary_turns: float = 2.0) -> None:
    """Слага храна колкото трябва, а останалото разпределя в дадените пропорции."""
    my = obs.my
    need_total = obs.food_need()
    # ако хамбарът е пълен, може да се работи малко по-малко на полето
    extra = 0.92 if my.food > granary_turns * need_total else 1.0
    rest_w = tech + science + army or 1.0
    for c in obs.my_countries:
        f = min(1.0, food_share(obs, c, margin) * extra)
        rest = 1.0 - f
        o.set_labour(c.id, f, rest * tech / rest_w, rest * science / rest_w, rest * army / rest_w)


def cheapest_research(obs: Observation, order: List[str]) -> str:
    for b in order:
        if obs.my.research[b] < obs.config.max_research_level:
            return b
    return order[0]


def sell_surplus_food(obs: Observation, o: Orders, keep_turns: float = 2.0, price_factor: float = 0.9) -> None:
    if obs.level < 1:
        return
    surplus = obs.my.food - keep_turns * obs.food_need()
    if surplus > 1:
        o.sell("food", surplus, max(obs.config.price_floor["food"], obs.prices["food"] * price_factor))


def buy_food_if_short(obs: Observation, o: Orders, turns: float = 1.0) -> None:
    if obs.level < 1:
        return
    cfg = obs.config
    short = turns * obs.food_need() - obs.my.food
    if short > 0 and obs.my.gold > 1:
        can = obs.my.gold / (cfg.price_ceiling["food"] * (1 + cfg.market_fee))
        o.buy("food", min(short, can), cfg.price_ceiling["food"])


def try_upgrade(obs: Observation, o: Orders, sector: str, budget: float) -> float:
    """Подобрява сектора в най-населената държава, докато има технологични точки."""
    cfg = obs.config
    best = sorted(obs.my_countries, key=lambda c: -c.population)
    for c in best:
        lvl = c.fort if sector == "fort" else c.levels[sector]
        top = cfg.max_fort_level if sector == "fort" else cfg.max_sector_level
        cost = cfg.upgrade_cost(sector, lvl)
        if lvl < top and cost <= budget:
            o.upgrade(c.id, sector)
            return budget - cost
    return budget


def affordable_divisions(obs: Observation) -> int:
    """Колко нови дивизии може да издържа империята със златото си."""
    cfg, my = obs.config, obs.my
    income = my.production["gold"] if my.production and my.production["gold"] > 0 else cfg.tax_per_pop * my.population
    spare = income - cfg.gold_per_division * my.divisions + my.gold / 20
    return max(0, int(spare / cfg.gold_per_division))


def best_target(obs: Observation, margin: float = 1.3, neutral_only: bool = False):
    """Най-ценната съседна държава, която можем да превземем сега.

    Връща (цел, откъде, по_море, защита, можем_ли_сега) или None.
    Ако не можем да превземем нищо, връща най-слабо защитената цел (за да трупаме армия до нея).
    """
    options = []
    for t in obs.border_targets():
        if neutral_only and t.owner is not None:
            continue
        d = obs.defense_strength(t.id)
        sources = [c for c in obs.my_countries if t.id in c.neighbors]
        if not sources:
            continue
        src = max(sources, key=lambda c: (c.divisions, not obs.is_sea_link(c.id, t.id)))
        sea = obs.is_sea_link(src.id, t.id)
        can = src.divisions > 1 and obs.attack_strength(src.divisions - 1, sea) > margin * d
        options.append((t, src, sea, d, can))
    if not options:
        return None
    ready = [x for x in options if x[4]]
    if ready:
        return max(ready, key=lambda x: (x[0].population, x[0].id))
    return min(options, key=lambda x: (x[3] / max(x[0].population, 0.1), x[0].id))


def build_max(obs: Observation, o: Orders, where: str, keep_tech: float = 0.0) -> int:
    cfg = obs.config
    n = int(min(obs.my.recruits // cfg.division_recruits,
                max(0.0, obs.my.tech - keep_tech) // cfg.division_tech,
                affordable_divisions(obs)))
    if n > 0:
        o.build_divisions(where, n)
    return n


def frontier(obs: Observation) -> List[CountryView]:
    """Вашите държави, които граничат с чужда или неутрална."""
    return [c for c in obs.my_countries if any(n.owner != obs.me for n in obs.neighbors(c.id))]


# -------------------------------------------------------------------- ботове
class RandomBot(Agent):
    """Случайни, но валидни заповеди. Долна граница: всеки агент трябва да го бие."""
    name = "Случаен"

    def reset(self, me, config):
        self.rng = random.Random(1000 + me)

    def act(self, obs):
        r, o = self.rng, Orders()
        for c in obs.my_countries:
            o.set_labour(c.id, r.uniform(0.3, 0.8), r.random(), r.random(), r.random())
        o.research = r.choice(BRANCHES)
        if obs.level >= 1 and r.random() < 0.3:
            c = r.choice(obs.my_countries)
            o.upgrade(c.id, r.choice(UPGRADES))
        if obs.level >= 2:
            c = r.choice(obs.my_countries)
            build_max(obs, o, c.id)
            for c in obs.my_countries:
                if c.divisions > 2 and r.random() < 0.2:
                    o.move(c.id, r.choice(c.neighbors), c.divisions - 1)
        return o


class FarmerBot(Agent):
    """Много храна, продава излишъка, расте мирно, пази се със скромна армия."""
    name = "Земеделец"

    def act(self, obs):
        o = Orders()
        set_economy(obs, o, tech=0.6, science=0.3, army=0.1 if obs.level >= 2 else 0.0, margin=1.25)
        o.research = cheapest_research(obs, ["agro", "governance", "agro", "industry", "military"])
        sell_surplus_food(obs, o, keep_turns=1.5)
        if obs.level >= 1:
            budget = obs.my.tech
            if obs.level >= 2:
                budget -= 20
            budget = try_upgrade(obs, o, "food", budget)
            try_upgrade(obs, o, "tech", budget)
        if obs.level >= 2:
            for c in frontier(obs):
                if c.divisions < 3:
                    build_max(obs, o, c.id)
                    break
        return o


class ScientistBot(Agent):
    """Над 30% от хората в науката, силна отбрана с укрепления."""
    name = "Учен"

    def act(self, obs):
        o = Orders()
        set_economy(obs, o, tech=0.35, science=0.55, army=0.1 if obs.level >= 2 else 0.0)
        my = obs.my
        o.research = min(BRANCHES, key=lambda b: (my.research[b], BRANCHES.index(b)))
        buy_food_if_short(obs, o)
        if obs.level >= 1:
            budget = my.tech - (15 if obs.level >= 2 else 0)
            budget = try_upgrade(obs, o, "science", budget)
            if obs.level >= 2:
                try_upgrade(obs, o, "fort", budget)
        if obs.level >= 2:
            fr = frontier(obs)
            if fr:
                weakest = min(fr, key=lambda c: c.divisions)
                build_max(obs, o, weakest.id)
        return o


class MilitaristBot(Agent):
    """Ранна армия, атакува най-слабия съсед, когато е сигурен в победата."""
    name = "Милитарист"

    def act(self, obs):
        o = Orders()
        army = 0.45 if obs.level >= 2 else 0.0
        set_economy(obs, o, tech=0.45, science=0.1, army=army)
        o.research = cheapest_research(obs, ["military", "governance", "military", "agro", "industry"])
        buy_food_if_short(obs, o)
        if obs.level < 2:
            if obs.level >= 1:
                try_upgrade(obs, o, "tech", obs.my.tech)
            return o
        target = best_target(obs, margin=1.3)
        stage = target[1].id if target else obs.my.capital
        build_max(obs, o, stage)
        if target and target[4]:
            t, src, sea, d, _ = target
            o.move(src.id, t.id, src.divisions - 1)
        # стягане на армията от вътрешните държави към фронта
        fr = {c.id for c in frontier(obs)}
        for c in obs.my_countries:
            if c.id not in fr and c.divisions > 1:
                dst = next((n for n in c.neighbors if n in fr), None)
                if dst:
                    o.move(c.id, dst, c.divisions - 1)
        return o


class TraderBot(Agent):
    """Специализира се в най-силния си сектор и купува останалото от пазара."""
    name = "Търговец"

    def act(self, obs):
        o = Orders()
        my = obs.my
        if obs.level < 1:
            set_economy(obs, o, tech=0.5, science=0.5, army=0.0)
            o.research = cheapest_research(obs, ["agro", "industry"])
            return o
        for c in obs.my_countries:
            strengths = {"food": c.F, "tech": c.I, "science": c.S}
            best = max(strengths, key=strengths.get)
            army = 0.08 if obs.level >= 2 else 0.0
            if best == "food":
                o.set_labour(c.id, 0.75, 0.15, 0.10 - army / 2, army)
            else:
                f = food_share(obs, c, 0.95)
                rest = 1 - f - army
                o.set_labour(c.id, f, rest * (0.7 if best == "tech" else 0.3),
                             rest * (0.3 if best == "tech" else 0.7), army)
        o.research = cheapest_research(obs, ["industry", "agro", "governance", "industry", "military"])
        sell_surplus_food(obs, o, keep_turns=1.0, price_factor=1.05)
        buy_food_if_short(obs, o, turns=1.2)
        keep = 20 if obs.level >= 2 else 0
        if my.tech > 60 + keep:
            o.sell("tech", (my.tech - 60 - keep) * 0.5, obs.prices["tech"])
        try_upgrade(obs, o, "tech", my.tech - keep)
        if obs.level >= 2:
            fr = frontier(obs)
            if fr and my.gold > 2:
                build_max(obs, o, min(fr, key=lambda c: c.divisions).id)
        return o


class BalancedBot(Agent):
    """Разширява се само докато има свободен управленски капацитет U."""
    name = "Балансиран"

    def act(self, obs):
        o = Orders()
        cfg = obs.config
        my = obs.my
        army = 0.25 if obs.level >= 2 else 0.0
        set_economy(obs, o, tech=0.4, science=0.35, army=army, margin=1.15)
        o.research = cheapest_research(obs, ["agro", "governance", "industry", "military", "agro",
                                             "governance"])
        if obs.level >= 1:
            sell_surplus_food(obs, o, keep_turns=2)
            buy_food_if_short(obs, o)
            budget = my.tech - (15 if obs.level >= 2 else 0)
            budget = try_upgrade(obs, o, "food", budget)
            try_upgrade(obs, o, "science", budget)
        if obs.level >= 2:
            admin = cfg.base_admin_capacity + my.research["governance"]
            foreign = sum(1 for c in obs.my_countries if not c.native)
            avg_stab = sum(c.stability for c in obs.my_countries) / len(obs.my_countries)
            target = best_target(obs, margin=1.5)
            stage = target[1].id if target else my.capital
            build_max(obs, o, stage, keep_tech=10)
            if target and target[4] and foreign < admin and avg_stab > 0.6:
                t, src, sea, d, _ = target
                o.move(src.id, t.id, src.divisions - 1)
        return o


BOTS: Dict[str, type] = {
    "random": RandomBot,
    "farmer": FarmerBot,
    "scientist": ScientistBot,
    "militarist": MilitaristBot,
    "trader": TraderBot,
    "balanced": BalancedBot,
}
