"""Двигателят на играта PGKNMA World.

Използване:
    game = Game(n_empires=3, seed=1, config=GameConfig(level=2))
    while not game.done:
        orders = {e: agent.act(game.observe(e)) for e, agent in ...}
        game.step(orders)
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import Dict, List, Optional

from . import market
from .config import BRANCHES, DEFAULT_LABOUR, GOODS, SECTORS, UPGRADES, GameConfig
from .maps import load_map, xy
from .observation import CountryView, EmpireView, Observation
from .orders import Orders


class Country:
    def __init__(self, d: dict):
        self.id = d["id"]
        self.name = d["name"]
        self.region = d["region"]
        self.x, self.y = xy(d["lon"], d["lat"])
        self.start = d["start"]
        self.real_population = d["population"]   # милиони души (за справка)
        self.population = d["population"]
        self.capacity_base = d["population"] * 1.25
        self.F, self.I, self.S, self.M = d["F"], d["I"], d["S"], d["M"]
        self.owner: Optional[int] = None
        self.stability = 1.0
        self.divisions = 0
        self.levels = {s: 0 for s in SECTORS}
        self.fort = 0
        self.native = False
        self.native_counter = 0
        self.revolt = False
        self.labour = DEFAULT_LABOUR
        self.land: List[str] = []
        self.sea: List[str] = []
        self.fed = True

    @property
    def neighbors(self) -> List[str]:
        return self.land + self.sea


class Empire:
    def __init__(self, eid: int, name: str):
        self.id = eid
        self.name = name
        self.capital: Optional[str] = None
        self.alive = True
        self.food = 0.0
        self.gold = 0.0
        self.tech = 0.0
        self.science = 0.0
        self.recruits = 0.0
        self.research = {b: 0 for b in BRANCHES}
        self.research_choice: Optional[str] = None
        self.production_history: List[float] = []
        self.last_production = {"food": 0.0, "tech": 0.0, "science": 0.0, "recruits": 0.0, "gold": 0.0}
        self.hegemony_streak = 0
        self.rating = 0.0
        self.eliminated_turn: Optional[int] = None
        self.errors: List[str] = []


class Game:
    def __init__(self, n_empires: int, seed: int = 0, config: Optional[GameConfig] = None,
                 names: Optional[List[str]] = None):
        self.cfg = config or GameConfig()
        self.seed = seed
        self.rng = random.Random(seed)
        cfg = self.cfg
        m = load_map(cfg.map_name)
        self.map_name = m["name"]
        self.countries: Dict[str, Country] = {k: Country(v) for k, v in m["countries"].items()}
        self.edges = [(a, b, "land") for a, b in m["land"]] + [(a, b, "sea") for a, b in m["sea"]]
        for a, b in m["land"]:
            self.countries[a].land.append(b)
            self.countries[b].land.append(a)
        for a, b in m["sea"]:
            self.countries[a].sea.append(b)
            self.countries[b].sea.append(a)
        self.order = sorted(self.countries)  # фиксиран ред за детерминизъм
        self._dist_cache: Dict[str, Dict[str, int]] = {}
        for c in self.countries.values():
            c.population = cfg.pop_scale * math.sqrt(c.real_population)
            c.capacity_base = c.population * cfg.capacity_factor

        if cfg.balanced:
            for c in self.countries.values():
                j = lambda: 1 + self.rng.uniform(-cfg.jitter, cfg.jitter)
                c.population *= j()
                c.F, c.I, c.S, c.M = (round(v * j(), 3) for v in (c.F, c.I, c.S, c.M))
                c.capacity_base = c.population * cfg.capacity_factor

        names = names or [f"Империя {i + 1}" for i in range(n_empires)]
        self.empires: List[Empire] = [Empire(i, names[i]) for i in range(n_empires)]
        starts = self._choose_starts(n_empires)
        for e, cid in zip(self.empires, starts):
            c = self.countries[cid]
            c.owner = e.id
            c.native = True
            e.capital = cid
            if cfg.balanced:
                c.population = cfg.start_population
                c.F = c.I = c.S = c.M = 1.0
            c.capacity_base = c.population * cfg.capacity_factor
            c.divisions = 2 if cfg.has("army") else 0
            e.food = c.population * 2
            e.gold = 5.0
            e.tech = 10.0
        for c in self.countries.values():
            if c.owner is None:
                c.divisions = int(round(cfg.neutral_garrison_base + cfg.neutral_garrison_per_pop * c.population))

        self.turn = 0
        self.n_turns = self.rng.randint(cfg.min_turns, cfg.max_turns)
        self.prices = {g: round((cfg.price_floor[g] + cfg.price_ceiling[g]) / 2, 3) for g in GOODS}
        self.price_history = {g: [] for g in GOODS}
        self.events: List[dict] = []
        self.history: List[dict] = []
        self.winner: Optional[int] = None
        self.europe_population = sum(c.population for c in self.countries.values())
        self._update_ratings()
        self.history.append(self._frame())

    # ------------------------------------------------------------------ старт
    def _distance_ok(self, a: str, chosen: List[str], min_dist: int) -> bool:
        for b in chosen:
            if self._dist(a, b) < min_dist:
                return False
        return True

    def _dist(self, a: str, b: str) -> int:
        # разстоянията от a се смятат веднъж (картата не се променя)
        if a not in self._dist_cache:
            seen, q = {a: 0}, deque([a])
            while q:
                x = q.popleft()
                for y in self.countries[x].neighbors:
                    if y not in seen:
                        seen[y] = seen[x] + 1
                        q.append(y)
            self._dist_cache[a] = seen
        return self._dist_cache[a].get(b, 99)

    def _choose_starts(self, n: int) -> List[str]:
        pool = [k for k in self.order if self.countries[k].start]
        if n > len(pool):
            pool = list(self.order)
        if n > len(pool):
            raise ValueError(f"Картата има място за най-много {len(pool)} империи")
        for min_dist in (3, 2, 1):
            for _ in range(200):
                cand = pool[:]
                self.rng.shuffle(cand)
                chosen: List[str] = []
                for c in cand:
                    if self._distance_ok(c, chosen, min_dist):
                        chosen.append(c)
                    if len(chosen) == n:
                        return chosen
        return pool[:n]

    # ------------------------------------------------------------ наблюдение
    def owned(self, eid: int) -> List[Country]:
        return [self.countries[k] for k in self.order if self.countries[k].owner == eid]

    @property
    def done(self) -> bool:
        if self.winner is not None or self.turn >= self.n_turns:
            return True
        if len(self.empires) > 1 and sum(e.alive for e in self.empires) <= 1:
            return True
        return False

    def observe(self, eid: int) -> Observation:
        countries = {}
        for k in self.order:
            c = self.countries[k]
            countries[k] = CountryView(
                id=c.id, name=c.name, region=c.region, owner=c.owner,
                population=round(c.population, 4), capacity=round(self._capacity(c), 4),
                F=c.F, I=c.I, S=c.S, M=c.M, stability=round(c.stability, 4),
                divisions=c.divisions, levels=dict(c.levels), fort=c.fort, native=c.native,
                revolt=c.revolt, land=list(c.land), sea=list(c.sea),
                labour=tuple(c.labour) if c.owner == eid else None)
        empires = {}
        for e in self.empires:
            mine = e.id == eid
            own = self.owned(e.id)
            empires[e.id] = EmpireView(
                id=e.id, name=e.name, alive=e.alive, capital=e.capital,
                countries=[c.id for c in own], population=round(sum(c.population for c in own), 4),
                divisions=sum(c.divisions for c in own), research=dict(e.research),
                rating=round(e.rating, 5),
                food=round(e.food, 4) if mine else None, gold=round(e.gold, 4) if mine else None,
                tech=round(e.tech, 4) if mine else None, science=round(e.science, 4) if mine else None,
                recruits=round(e.recruits, 4) if mine else None,
                production=dict(e.last_production) if mine else None)
        return Observation(
            turn=self.turn, level=self.cfg.level, me=eid,
            min_turns=self.cfg.min_turns, max_turns=self.cfg.max_turns,
            countries=countries, empires=empires, prices=dict(self.prices),
            price_history={g: list(v) for g, v in self.price_history.items()},
            events=list(self.events), errors=list(self.empires[eid].errors),
            history=self.history, config=self.cfg)

    def _frame(self) -> dict:
        """Публичните данни за един ход (влизат в obs.history и в записа на мача)."""
        return {
            "turn": self.turn,
            "owner": {k: self.countries[k].owner for k in self.order},
            "population": {k: round(self.countries[k].population, 3) for k in self.order},
            "divisions": {k: self.countries[k].divisions for k in self.order},
            "stability": {k: round(self.countries[k].stability, 3) for k in self.order},
            "empires": {
                e.id: {
                    "alive": e.alive,
                    "countries": len(self.owned(e.id)),
                    "population": round(sum(c.population for c in self.owned(e.id)), 3),
                    "divisions": sum(c.divisions for c in self.owned(e.id)),
                    "research": dict(e.research),
                    "rating": round(e.rating, 5),
                } for e in self.empires},
            "prices": dict(self.prices),
            "events": list(self.events),
        }

    # --------------------------------------------------------------- помощни
    def _capacity(self, c: Country) -> float:
        if c.owner is None:
            return c.capacity_base
        agro = self.empires[c.owner].research["agro"]
        return c.capacity_base * (1 + self.cfg.agro_capacity_bonus * agro)

    def _connected(self, e: Empire) -> set:
        """Държавите, свързани със столицата през свои държави (по суша или море)."""
        if e.capital is None:
            return set()
        seen, q = {e.capital}, deque([e.capital])
        while q:
            x = q.popleft()
            for y in self.countries[x].neighbors:
                if y not in seen and self.countries[y].owner == e.id:
                    seen.add(y)
                    q.append(y)
        return seen

    def _neighbor_empires(self, e: Empire) -> set:
        out = set()
        for c in self.owned(e.id):
            for n in c.neighbors:
                o = self.countries[n].owner
                if o is not None and o != e.id:
                    out.add(o)
        return out

    # ------------------------------------------------------------------ ходът
    def step(self, orders: Dict[int, Orders]) -> None:
        cfg = self.cfg
        self.turn += 1
        self.events = []
        alive = [e for e in self.empires if e.alive]
        for e in alive:
            e.errors = []
        olist = {e.id: (orders.get(e.id) or Orders()) for e in alive}

        # 1. заповеди за труда и науката
        for e in alive:
            self._apply_labour(e, olist[e.id])
            r = olist[e.id].research
            if r is not None:
                if r in BRANCHES:
                    e.research_choice = r
                else:
                    e.errors.append(f"research: непознат клон '{r}'")

        # 2. производство
        produced = {}
        for e in alive:
            produced[e.id] = self._produce(e)

        # 3. изхранване и издръжка на армията
        for e in alive:
            self._feed(e, produced[e.id])

        # 4. пазар
        if cfg.has("market"):
            self._market(alive, olist)
        else:
            for e in alive:
                if olist[e.id].market:
                    e.errors.append("market: пазарът е затворен на това ниво")

        # 5. наука, подобрения, нови дивизии
        for e in alive:
            self._research(e)
            if cfg.has("upgrades"):
                self._upgrades(e, olist[e.id])
            elif olist[e.id].upgrades:
                e.errors.append("upgrades: подобренията не са включени на това ниво")
            if cfg.has("army"):
                self._build(e, olist[e.id])
            elif olist[e.id].build or olist[e.id].moves or olist[e.id].disband:
                e.errors.append("army: армията не е включена на това ниво")

        # 6. движение и бой
        if cfg.has("army"):
            self._movement(alive, olist)

        # 7. растеж, стабилност, рейтинг
        self._end_of_turn()
        for g in GOODS:
            self.price_history[g].append(self.prices[g])
        self.history.append(self._frame())

    # 1 ---------------------------------------------------------------------
    def _apply_labour(self, e: Empire, o: Orders) -> None:
        for cid, lab in (o.labour or {}).items():
            c = self.countries.get(cid)
            if c is None or c.owner != e.id:
                e.errors.append(f"labour: {cid} не е ваша държава")
                continue
            try:
                vals = [max(0.0, float(x)) for x in lab]
            except (TypeError, ValueError):
                e.errors.append(f"labour: {cid} трябва да е 4 числа")
                continue
            if len(vals) == 3:
                vals.append(0.0)
            if len(vals) != 4 or sum(vals) <= 0 or any(math.isnan(v) or math.isinf(v) for v in vals):
                e.errors.append(f"labour: {cid} трябва да е 4 неотрицателни числа със сума > 0")
                continue
            s = sum(vals)
            c.labour = tuple(v / s for v in vals)

    # 2 ---------------------------------------------------------------------
    def _produce(self, e: Empire) -> dict:
        cfg = self.cfg
        out = {"food": {}, "tech": 0.0, "science": 0.0, "recruits": 0.0, "gold": 0.0}
        r = e.research
        for c in self.owned(e.id):
            if c.revolt:
                out["food"][c.id] = 0.0
                continue
            eff = cfg.base_output * c.population * c.stability
            f, t, s, m = c.labour
            sb = cfg.sector_bonus
            out["food"][c.id] = eff * f * c.F * (1 + sb * c.levels["food"]) * (1 + cfg.agro_food_bonus * r["agro"])
            out["tech"] += eff * t * c.I * (1 + sb * c.levels["tech"]) * (1 + cfg.industry_tech_bonus * r["industry"])
            out["science"] += eff * s * c.S * (1 + sb * c.levels["science"])
            if cfg.has("army"):
                out["recruits"] += eff * m * c.M * (1 + sb * c.levels["army"])
            out["gold"] += cfg.tax_per_pop * c.population * c.stability * (1 + cfg.governance_gold_bonus * r["governance"])
        e.tech += out["tech"]
        e.science += out["science"]
        e.recruits += out["recruits"]
        e.gold += out["gold"]
        total_food = sum(out["food"].values())
        e.last_production = {"food": round(total_food, 3), "tech": round(out["tech"], 3),
                             "science": round(out["science"], 3), "recruits": round(out["recruits"], 3),
                             "gold": round(out["gold"], 3)}
        # материално производство (храна + технологии + новобранци); науката се брои отделно
        e.production_history.append(total_food + out["tech"] + out["recruits"])
        return out

    # 3 ---------------------------------------------------------------------
    def _feed(self, e: Empire, produced: dict) -> None:
        cfg = self.cfg
        own = self.owned(e.id)
        if cfg.has("army"):
            main = self._connected(e)
        else:
            main = {c.id for c in own}
        need = lambda c: c.population * cfg.food_per_pop + c.divisions * cfg.food_per_division
        main_cs = [c for c in own if c.id in main]
        avail = e.food + sum(produced["food"].get(c.id, 0.0) for c in main_cs)
        req = sum(need(c) for c in main_cs)
        if avail >= req:
            e.food = avail - req
            for c in main_cs:
                c.fed = True
        else:
            short = (req - avail) / req if req > 0 else 0.0
            e.food = 0.0
            for c in main_cs:
                self._famine(c, short)
            self.events.append({"type": "famine", "empire": e.id, "shortage": round(short, 3)})
        for c in own:
            if c.id in main:
                continue
            got, req = produced["food"].get(c.id, 0.0), need(c)
            if got >= req:
                c.fed = True
            else:
                self._famine(c, (req - got) / req if req > 0 else 0.0)
                self.events.append({"type": "isolated_famine", "empire": e.id, "country": c.id})
        upkeep = cfg.gold_per_division * sum(c.divisions for c in own)
        e.gold -= upkeep
        if e.gold < 0:
            deserters = int(math.ceil(-e.gold / cfg.gold_per_division - 1e-9))
            e.gold = 0.0
            left = deserters
            for c in sorted(own, key=lambda c: (-c.divisions, c.id)):
                k = min(left, c.divisions)
                c.divisions -= k
                left -= k
                if left <= 0:
                    break
            for c in own:
                c.stability -= cfg.unpaid_army_stability_loss
            self.events.append({"type": "desertion", "empire": e.id, "divisions": deserters - left})
            e.errors.append(f"gold: няма злато за армията – дезертираха {deserters - left} дивизии")

    def _famine(self, c: Country, short: float) -> None:
        c.fed = False
        c.population -= c.population * self.cfg.famine_pop_loss * short
        c.stability -= self.cfg.famine_stability_loss * short

    # 4 ---------------------------------------------------------------------
    def _market(self, alive: List[Empire], olist: Dict[int, Orders]) -> None:
        cfg = self.cfg
        for g in GOODS:
            bids, asks = [], []
            for e in alive:
                stock = e.food if g == "food" else e.tech
                sell_left = stock
                gold_left = e.gold
                for mo in olist[e.id].market:
                    try:
                        good, side, qty, price = mo.good, mo.side, float(mo.qty), float(mo.price)
                    except (AttributeError, TypeError, ValueError):
                        e.errors.append("market: неправилна поръчка")
                        continue
                    if good != g:
                        if good not in GOODS:
                            e.errors.append(f"market: непозната стока '{good}'")
                        continue
                    if not (qty > 0) or not (price > 0) or math.isinf(qty) or math.isinf(price):
                        e.errors.append("market: количеството и цената трябва да са положителни")
                        continue
                    if side == "sell":
                        q = min(qty, sell_left)
                        if q < qty - 1e-9:
                            e.errors.append(f"market: нямате {qty:.1f} {g} за продажба, пускам {q:.1f}")
                        if q > 1e-9:
                            asks.append((e.id, q, price))
                            sell_left -= q
                    elif side == "buy":
                        lim = min(price, cfg.price_ceiling[g])
                        q = min(qty, gold_left / (lim * (1 + cfg.market_fee)))
                        if q < qty - 1e-9:
                            e.errors.append(f"market: нямате злато за {qty:.1f} {g}, пускам {q:.1f}")
                        if q > 1e-9:
                            bids.append((e.id, q, price))
                            gold_left -= q * lim * (1 + cfg.market_fee)
                    else:
                        e.errors.append(f"market: side трябва да е buy или sell, а е '{side}'")
            p, buys, sells = market.clear(bids, asks, cfg.price_floor[g], cfg.price_ceiling[g], self.prices[g])
            self.prices[g] = round(p, 4)
            for eid, q in buys.items():
                e = self.empires[eid]
                cost = q * p * (1 + cfg.market_fee)
                if cost > e.gold:  # защита от закръгляния
                    q = e.gold / (p * (1 + cfg.market_fee))
                    cost = e.gold
                e.gold -= cost
                if g == "food":
                    e.food += q
                else:
                    e.tech += q
            for eid, q in sells.items():
                e = self.empires[eid]
                if g == "food":
                    q = min(q, e.food)
                    e.food -= q
                else:
                    q = min(q, e.tech)
                    e.tech -= q
                e.gold += q * p * (1 - cfg.market_fee)
            vol = sum(buys.values()) + sum(sells.values())
            if vol > 0:
                self.events.append({"type": "trade", "good": g, "price": round(p, 3),
                                    "bought": {k: round(v, 2) for k, v in buys.items()},
                                    "sold": {k: round(v, 2) for k, v in sells.items()}})

    # 5 ---------------------------------------------------------------------
    def _research(self, e: Empire) -> None:
        cfg = self.cfg
        b = e.research_choice
        if b is None or e.research[b] >= cfg.max_research_level:
            return
        nxt = e.research[b] + 1
        cost = cfg.research_cost(nxt)
        if any(self.empires[o].research[b] >= nxt for o in self._neighbor_empires(e)):
            cost *= 1 - cfg.research_neighbor_discount
        if e.science >= cost:
            e.science -= cost
            e.research[b] = nxt
            self.events.append({"type": "research", "empire": e.id, "branch": b, "level": nxt})

    def _upgrades(self, e: Empire, o: Orders) -> None:
        cfg = self.cfg
        for item in o.upgrades or []:
            try:
                cid, sector = item
            except (TypeError, ValueError):
                e.errors.append("upgrades: очаква се (държава, сектор)")
                continue
            c = self.countries.get(cid)
            if c is None or c.owner != e.id:
                e.errors.append(f"upgrades: {cid} не е ваша държава")
                continue
            if sector not in UPGRADES:
                e.errors.append(f"upgrades: непознат сектор '{sector}'")
                continue
            lvl = c.fort if sector == "fort" else c.levels[sector]
            top = cfg.max_fort_level if sector == "fort" else cfg.max_sector_level
            if lvl >= top:
                e.errors.append(f"upgrades: {cid} {sector} е на максимално ниво")
                continue
            cost = cfg.upgrade_cost(sector, lvl)
            if e.tech < cost:
                e.errors.append(f"upgrades: {cid} {sector} струва {cost:.1f}, имате {e.tech:.1f}")
                continue
            e.tech -= cost
            if sector == "fort":
                c.fort += 1
            else:
                c.levels[sector] += 1

    def _build(self, e: Empire, o: Orders) -> None:
        cfg = self.cfg
        for cid, n in (o.disband or {}).items():
            c = self.countries.get(cid)
            if c is None or c.owner != e.id:
                e.errors.append(f"disband: {cid} не е ваша държава")
                continue
            try:
                n = max(0, min(int(n), c.divisions))
            except (TypeError, ValueError):
                e.errors.append(f"disband: броят за {cid} трябва да е цяло число")
                continue
            c.divisions -= n
        for cid, n in (o.build or {}).items():
            c = self.countries.get(cid)
            if c is None or c.owner != e.id:
                e.errors.append(f"build: {cid} не е ваша държава")
                continue
            try:
                n = int(n)
            except (TypeError, ValueError):
                e.errors.append(f"build: броят за {cid} трябва да е цяло число")
                continue
            can = int(min(e.recruits // cfg.division_recruits, e.tech // cfg.division_tech, max(n, 0)))
            if can < n:
                e.errors.append(f"build: можете да построите само {can} от {n} дивизии в {cid}")
            if can > 0:
                e.recruits -= can * cfg.division_recruits
                e.tech -= can * cfg.division_tech
                c.divisions += can

    # 6 ---------------------------------------------------------------------
    def _movement(self, alive: List[Empire], olist: Dict[int, Orders]) -> None:
        cfg = self.cfg
        attacks: Dict[str, Dict[int, list]] = {}   # цел -> империя -> [(произход, n, море)]
        transfers = []
        for e in alive:
            for item in olist[e.id].moves or []:
                try:
                    src, dst, n = item
                    n = int(n)
                except (TypeError, ValueError):
                    e.errors.append("moves: очаква се (от, към, брой)")
                    continue
                a, b = self.countries.get(src), self.countries.get(dst)
                if a is None or b is None:
                    e.errors.append(f"moves: непозната държава {src} или {dst}")
                    continue
                if a.owner != e.id:
                    e.errors.append(f"moves: {src} не е ваша")
                    continue
                if dst not in a.neighbors:
                    e.errors.append(f"moves: {src} и {dst} не са съседи")
                    continue
                n = min(n, a.divisions)
                if n <= 0:
                    e.errors.append(f"moves: няма свободни дивизии в {src}")
                    continue
                a.divisions -= n
                sea = dst in a.sea
                if b.owner == e.id:
                    transfers.append((b, n))
                else:
                    attacks.setdefault(dst, {}).setdefault(e.id, []).append((src, n, sea))
        for b, n in transfers:
            b.divisions += n

        captures = []      # (държава, нов собственик, оцелели)
        returns = []       # (произход, собственик, n)
        for dst in sorted(attacks):
            target = self.countries[dst]
            by_emp = attacks[dst]
            strength = {}
            for eid, parts in by_emp.items():
                b = cfg.military_combat_bonus * self.empires[eid].research["military"]
                raw = sum(n * (cfg.sea_attack_factor if sea else 1.0) for _, n, sea in parts)
                strength[eid] = raw * (1 + b)
            ranked = sorted(strength.items(), key=lambda kv: (-kv[1], kv[0]))
            top = ranked[0]
            tie = len(ranked) > 1 and abs(ranked[1][1] - top[1]) < 1e-9
            for eid, parts in by_emp.items():
                if tie or eid != top[0]:
                    for src, n, _ in parts:
                        returns.append((src, eid, n))
            if tie:
                self.events.append({"type": "bounce", "country": dst, "empires": [k for k, _ in ranked[:2]]})
                continue
            eid = top[0]
            parts = by_emp[eid]
            n_att = sum(n for _, n, _ in parts)
            noise = cfg.combat_noise
            A = top[1] * self.rng.uniform(1 - noise, 1 + noise)
            d_b = cfg.military_combat_bonus * self.empires[target.owner].research["military"] if target.owner is not None else 0.0
            n_def = target.divisions
            D = n_def * (1 + d_b + cfg.fort_bonus * target.fort + cfg.defender_bonus) * self.rng.uniform(1 - noise, 1 + noise)
            ev = {"type": "battle", "country": dst, "attacker": eid, "defender": target.owner,
                  "from": [p[0] for p in parts], "attack": n_att, "defense": n_def,
                  "A": round(A, 2), "D": round(D, 2)}
            if A > D:
                lost = int(round(n_att * cfg.winner_loss_factor * (D / A if A > 0 else 0)))
                survivors = max(1, n_att - lost)
                ev.update(result="captured", attacker_lost=n_att - survivors, defender_lost=n_def)
                target.divisions = 0
                captures.append((target, eid, survivors))
            else:
                lost_a = int(round(n_att * cfg.loser_attacker_loss))
                lost_d = int(round(n_def * cfg.loser_defender_loss * (A / D if D > 0 else 0)))
                target.divisions = max(0, n_def - lost_d)
                ev.update(result="repelled", attacker_lost=lost_a, defender_lost=lost_d)
                left = n_att - lost_a
                for src, k in self._split(parts, left):
                    returns.append((src, eid, k))
            self.events.append(ev)

        for target, eid, survivors in captures:
            self._capture(target, eid)
            target.divisions = survivors
        for src, eid, n in returns:
            c = self.countries[src]
            if c.owner == eid:
                c.divisions += n
            elif n > 0:
                self.events.append({"type": "lost_retreat", "empire": eid, "country": src, "divisions": n})

    @staticmethod
    def _split(parts, total: int):
        """Разпределя оцелелите обратно по държавите, от които са тръгнали."""
        n_all = sum(n for _, n, _ in parts)
        if n_all == 0 or total <= 0:
            return []
        shares = [(src, total * n / n_all) for src, n, _ in parts]
        base = [(src, int(math.floor(s))) for src, s in shares]
        rest = total - sum(k for _, k in base)
        order = sorted(range(len(shares)), key=lambda i: -(shares[i][1] - base[i][1]))
        base = [list(x) for x in base]
        for i in order[:rest]:
            base[i][1] += 1
        return [(s, k) for s, k in base if k > 0]

    def _capture(self, c: Country, eid: int) -> None:
        cfg = self.cfg
        old = c.owner
        winner = self.empires[eid]
        winner.gold += cfg.tax_per_pop * c.population * cfg.capture_tax_turns
        c.population *= 1 - cfg.capture_pop_loss
        for s in SECTORS:
            c.levels[s] = max(0, c.levels[s] - 1)
        c.fort = max(0, c.fort - 1)
        c.owner = eid
        c.stability = cfg.capture_stability
        c.native = False
        c.native_counter = 0
        c.revolt = False
        c.labour = DEFAULT_LABOUR
        self.events.append({"type": "capture", "country": c.id, "by": eid, "from": old})
        if old is not None:
            self._after_loss(self.empires[old], c.id)

    def _after_loss(self, e: Empire, cid: str) -> None:
        cfg = self.cfg
        own = self.owned(e.id)
        if not own:
            e.alive = False
            e.capital = None
            e.eliminated_turn = self.turn
            self.events.append({"type": "eliminated", "empire": e.id})
            return
        if e.capital == cid:
            e.capital = max(own, key=lambda c: (c.population, c.id)).id
            for c in own:
                c.stability -= cfg.capital_loss_stability
            self.events.append({"type": "capital_moved", "empire": e.id, "to": e.capital})

    # 7 ---------------------------------------------------------------------
    def _end_of_turn(self) -> None:
        cfg = self.cfg
        for e in self.empires:
            if not e.alive:
                continue
            own = self.owned(e.id)
            gov = e.research["governance"]
            admin = cfg.base_admin_capacity + gov
            foreign = sum(1 for c in own if not c.native)
            over = max(0, foreign - admin) if cfg.has("army") else 0
            for c in own:
                if c.fed:
                    K = self._capacity(c)
                    c.population += cfg.growth_rate * c.population * (1 - c.population / K)
                c.population = max(0.05, c.population)
                c.stability += cfg.stability_recovery + cfg.governance_stability_bonus * gov
                c.stability += min(cfg.max_garrison_stability, cfg.stability_per_division * c.divisions)
                c.stability -= cfg.overextension_penalty * over
                c.stability = min(1.0, max(0.0, c.stability))
                if c.id == e.capital:
                    c.stability = max(cfg.capital_min_stability, c.stability)
                c.revolt = c.stability < cfg.revolt_threshold and c.id != e.capital
                if c.stability > cfg.native_stability and not c.native:
                    c.native_counter += 1
                    if c.native_counter >= cfg.native_after_turns:
                        c.native = True
                        self.events.append({"type": "native", "country": c.id, "empire": e.id})
            if cfg.has("army"):
                for c in list(own):
                    if c.revolt and c.id != e.capital and self.rng.random() < cfg.revolt_chance:
                        c.owner = None
                        c.divisions = int(round(1 + 0.05 * c.population))
                        c.stability = 1.0
                        c.native = False
                        c.revolt = False
                        self.events.append({"type": "independence", "country": c.id, "from": e.id})
                if not self.owned(e.id):
                    e.alive = False
                    e.eliminated_turn = self.turn
            e.food *= 1 - cfg.spoilage
        self.europe_population = sum(c.population for c in self.countries.values())
        self._update_ratings()
        if cfg.has("army"):
            for e in self.empires:
                pop = sum(c.population for c in self.owned(e.id))
                if e.alive and pop >= cfg.hegemony_share * self.europe_population:
                    e.hegemony_streak += 1
                    if e.hegemony_streak >= cfg.hegemony_turns:
                        self.winner = e.id
                        self.events.append({"type": "hegemony", "empire": e.id})
                else:
                    e.hegemony_streak = 0

    def _update_ratings(self) -> None:
        """Рейтинг = 0,40·население + 0,25·наука + 0,20·производство + 0,15·държави.

        При няколко империи всеки дял е спрямо сбора на всички империи (неутралните не влизат).
        При една империя (ниво 0) дяловете са спрямо най-доброто възможно.
        """
        cfg = self.cfg
        w = cfg.production_window
        prods, pops, scis, cnts = {}, {}, {}, {}
        for e in self.empires:
            own = self.owned(e.id)
            hist = e.production_history[-w:]
            prods[e.id] = sum(hist) / len(hist) if hist else 0.0
            pops[e.id] = sum(c.population for c in own)
            scis[e.id] = sum(e.research.values()) if e.alive else 0
            cnts[e.id] = len(own)
        if len(self.empires) == 1:
            e = self.empires[0]
            cap = self.countries[e.capital].capacity_base if e.capital else 1.0
            pop_max = cap * (1 + cfg.agro_capacity_bonus * cfg.max_research_level)
            prod_ref = cfg.base_output * pop_max
            e.rating = (cfg.weight_population * min(1.0, pops[0] / pop_max)
                        + cfg.weight_science * scis[0] / (len(BRANCHES) * cfg.max_research_level)
                        + cfg.weight_production * min(1.0, prods[0] / prod_ref)
                        + cfg.weight_countries * (1.0 if cnts[0] else 0.0))
            return
        share = lambda d, k: d[k] / sum(d.values()) if sum(d.values()) > 0 else 0.0
        for e in self.empires:
            e.rating = (cfg.weight_population * share(pops, e.id)
                        + cfg.weight_science * share(scis, e.id)
                        + cfg.weight_production * share(prods, e.id)
                        + cfg.weight_countries * share(cnts, e.id))

    # -------------------------------------------------------------- резултат
    def ranking(self) -> List[int]:
        """Номерата на империите от първо към последно място."""
        def key(e: Empire):
            if self.winner == e.id:
                return (2, 0, 0)
            if e.alive:
                return (1, e.rating, 0)
            return (0, e.eliminated_turn or 0, e.rating)
        return [e.id for e in sorted(self.empires, key=key, reverse=True)]
