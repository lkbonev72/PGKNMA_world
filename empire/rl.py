"""Обучение с подсилване: наблюдението като вектор, опростени действия и маска.

Модулът ползва само стандартната библиотека. Средата за Gymnasium е в
`empire/gym_env.py`, а обученият модел играе в арената чрез `PolicyAgent`.

Действието е 6 цели числа (MultiDiscrete):

    0 икономика   – как се дели трудът, след като храната е осигурена (ECONOMY)
    1 наука       – клон: agro, industry, military, governance
    2 подобрение  – нищо или сектор (food, tech, science, army, fort) в най-подходящата държава
    3 пазар       – нищо, продай храна, купи храна, продай технологии, купи технологии
    4 дивизии     – нищо, половината от възможните, всички възможни
    5 атака       – нищо или държава (номерът ѝ в `country_ids(obs)` плюс 1)

Маската казва кои стойности са позволени в момента: например на ниво 0 няма армия,
а без технологични точки няма подобрения. Подробности има в docs/RL.md.
"""
from __future__ import annotations

import random
from collections import deque
from typing import Callable, List, Optional, Sequence, Tuple

from .agent import Agent
from .bots import affordable_divisions, frontier, set_economy
from .config import BRANCHES, UPGRADES
from .observation import Observation
from .orders import Orders

# (име, запас при храната, технологии, наука, армия): храната се смята автоматично,
# а останалият труд се дели в тези пропорции. Под ниво 2 армията е 0.
ECONOMY = (
    ("баланс", 1.10, 0.40, 0.35, 0.25),
    ("технологии", 1.10, 0.70, 0.15, 0.15),
    ("наука", 1.10, 0.25, 0.65, 0.10),
    ("армия", 1.10, 0.30, 0.10, 0.60),
    ("храна", 1.50, 0.40, 0.35, 0.25),
)
MARKET = ("нищо", "продай храна", "купи храна", "продай технологии", "купи технологии")
BUILD = ("нищо", "половината", "всички")
ACTION_PARTS = ("икономика", "наука", "подобрение", "пазар", "дивизии", "атака")

MAX_OPPONENTS = 5        # колко опонента влизат в наблюдението (масата е до 6 империи)
GLOBAL_FEATURES = 24
OPPONENT_FEATURES = 5
COUNTRY_FEATURES = 18
RATING_SCALE = 10.0      # наградата за ход е 10 × промяната на рейтинга
ATTACK_MIN_RATIO = 1.0   # атака се позволява, ако силата ѝ (без случайността) е поне колкото защитата

Policy = Callable[[List[float], List[bool]], Sequence[int]]


# ------------------------------------------------------------------ размери
def country_ids(obs: Observation) -> List[str]:
    """Държавите в реда, в който влизат в наблюдението и в действието „атака“."""
    return sorted(obs.countries)


def action_sizes(n_countries: int) -> List[int]:
    """Колко възможни стойности има всяка от 6-те части на действието."""
    return [len(ECONOMY), len(BRANCHES), 1 + len(UPGRADES), len(MARKET), len(BUILD), 1 + n_countries]


def obs_size(n_countries: int) -> int:
    return GLOBAL_FEATURES + MAX_OPPONENTS * OPPONENT_FEATURES + n_countries * COUNTRY_FEATURES


def split_mask(mask: Sequence[bool]) -> List[List[bool]]:
    """Разделя плоската маска на 6 части, по една за всяка част на действието."""
    n = len(mask) - sum(action_sizes(0))
    out, i = [], 0
    for size in action_sizes(n):
        out.append(list(mask[i:i + size]))
        i += size
    return out


# -------------------------------------------------------------- наблюдение
def _c(x: float) -> float:
    """Отрязва до [0, 1] (и NaN става 0)."""
    return 0.0 if not x > 0 else 1.0 if x > 1 else float(x)


def encode(obs: Observation) -> List[float]:
    """Наблюдението като списък от числа между 0 и 1 (дължина `obs_size`)."""
    cfg, my, me = obs.config, obs.my, obs.me
    ids = country_ids(obs)
    n = len(ids)
    need = max(obs.food_need(), 1e-6)
    prod = my.production or {}
    total_pop = sum(c.population for c in obs.countries.values()) or 1.0
    admin = cfg.base_admin_capacity + my.research["governance"]
    foreign = sum(1 for c in obs.my_countries if not c.native)
    open_levels = [lvl for lvl in my.research.values() if lvl < cfg.max_research_level]
    next_cost = cfg.research_cost(min(open_levels) + 1) if open_levels else 1.0
    price = lambda g: (obs.prices[g] - cfg.price_floor[g]) / (cfg.price_ceiling[g] - cfg.price_floor[g])
    threats = {c.id: threat(obs, c.id) for c in obs.my_countries}

    v = [
        obs.turn / obs.max_turns,
        obs.level / 2,
        my.food / need / 5,                 # за колко хода стига храната (до 5)
        my.gold / 50,
        my.tech / 100,
        my.science / next_cost,             # 1 = стига за следващото ниво в науката
        my.recruits / (5 * cfg.division_recruits),
        prod.get("food", 0.0) / need / 2,
        prod.get("tech", 0.0) / 20,
        prod.get("science", 0.0) / 20,
        prod.get("recruits", 0.0) / 20,
        prod.get("gold", 0.0) / 20,
        my.rating,
        len(my.countries) / n,
        my.population / total_pop,
        my.divisions / 50,
        (admin - foreign + 5) / 10,         # свободен управленски капацитет U
        max(threats.values(), default=0.0) / 3,   # най-голямата заплаха за ваша държава
        price("food"),
        price("tech"),
    ] + [my.research[b] / cfg.max_research_level for b in BRANCHES]

    # опонентите в ред след вас: me+1, me+2, …
    m = len(obs.empires)
    for k in range(1, MAX_OPPONENTS + 1):
        if k < m:
            e = obs.empires[(me + k) % m]
            v += [float(e.alive), e.rating, len(e.countries) / n, e.divisions / 50,
                  sum(e.research.values()) / (len(BRANCHES) * cfg.max_research_level)]
        else:
            v += [0.0] * OPPONENT_FEATURES

    for cid in ids:
        c = obs.countries[cid]
        mine = c.owner == me
        near_mine = any(obs.countries[x].owner == me for x in c.neighbors)
        near_other = any(obs.countries[x].owner != me for x in c.neighbors)
        src = None if mine else attack_source(obs, cid)
        ratio = src[2] / max(obs.defense_strength(cid), 0.5) if src else 0.0
        v += [
            float(mine),
            float(c.owner is None),
            float(not mine and c.owner is not None),
            c.population / 25,
            c.stability,
            c.divisions / 20,
            c.fort / cfg.max_fort_level,
            sum(c.levels.values()) / (len(c.levels) * cfg.max_sector_level),
            c.F / 2, c.I / 2, c.S / 2, c.M / 2,
            float(not mine and near_mine),  # цел по границата
            float(mine and near_other),     # ваша гранична държава
            float(c.revolt),
            float(cid == my.capital),
            ratio / 3,                      # сила на атаката / защитата (1 = три пъти по-силни)
            threats.get(cid, 0.0) / 3,      # вражеска атака / вашата защита
        ]
    return [_c(x) for x in v]


# ------------------------------------------------------- помощни за действието
def attack_source(obs: Observation, target: str) -> Optional[Tuple[str, bool, float]]:
    """Откъде е най-силната атака към `target`: (ваша държава, по море, сила) или None."""
    t = obs.countries[target]
    if t.owner == obs.me:
        return None
    best, best_key = None, None
    for nid in t.neighbors:
        c = obs.countries[nid]
        if c.owner != obs.me or c.divisions < 2:
            continue
        sea = nid in t.sea
        s = obs.attack_strength(c.divisions - 1, sea)
        key = (s, not sea, nid)
        if best_key is None or key > best_key:
            best, best_key = (nid, sea, s), key
    return best


def can_attack(obs: Observation, target: str) -> Optional[Tuple[str, bool, float]]:
    """Като `attack_source`, но само ако атаката има шанс (сила ≥ ATTACK_MIN_RATIO × защита)."""
    src = attack_source(obs, target)
    if src is None or src[2] < ATTACK_MIN_RATIO * obs.defense_strength(target):
        return None
    return src


def threat(obs: Observation, cid: str) -> float:
    """Колко пъти най-силната вражеска атака към ваша държава надвишава защитата ѝ."""
    c = obs.countries[cid]
    best = 0.0
    for nid in c.neighbors:
        n = obs.countries[nid]
        if n.owner is None or n.owner == obs.me or n.divisions < 2:
            continue
        best = max(best, obs.attack_strength(n.divisions - 1, nid in c.sea, empire=n.owner))
    return best / max(obs.defense_strength(cid), 0.5)


def defense_country(obs: Observation) -> str:
    """Къде да застанат новите дивизии, ако няма атака: най-застрашената гранична държава."""
    me = obs.me
    fr = frontier(obs)
    if not fr:
        return obs.my.capital
    worst = max(fr, key=lambda c: (threat(obs, c.id), c.id))
    if threat(obs, worst.id) > 0:
        return worst.id
    near_enemy = [c for c in fr if any(n.owner not in (None, me) for n in obs.neighbors(c.id))]
    return min(near_enemy or fr, key=lambda c: (c.divisions, c.id)).id


def upgrade_country(obs: Observation, sector: str, tech: float) -> Optional[str]:
    """Държавата, в която подобрението в `sector` носи най-много, ако стигат точките."""
    cfg, me = obs.config, obs.me
    coef = {"food": "F", "tech": "I", "science": "S", "army": "M"}
    if sector == "fort":
        # укрепления само на границата с други империи (неутралните не нападат)
        cands = [c for c in frontier(obs)
                 if any(n.owner not in (None, me) for n in obs.neighbors(c.id))]
    else:
        cands = [c for c in obs.my_countries if not c.revolt]
    best, best_key = None, None
    for c in cands:
        lvl = c.fort if sector == "fort" else c.levels[sector]
        top = cfg.max_fort_level if sector == "fort" else cfg.max_sector_level
        if lvl >= top or cfg.upgrade_cost(sector, lvl) > tech:
            continue
        score = c.population * (1.0 if sector == "fort" else getattr(c, coef[sector]))
        key = (score, c.id)
        if best_key is None or key > best_key:
            best, best_key = c.id, key
    return best


def build_count(obs: Observation, tech: float) -> int:
    """Колко дивизии може да построи и издържа империята."""
    cfg, my = obs.config, obs.my
    return int(max(0, min(my.recruits // cfg.division_recruits, tech // cfg.division_tech,
                          affordable_divisions(obs))))


def _consolidate(obs: Observation, o: Orders, skip: Optional[str]) -> None:
    """Дивизиите от вътрешните държави тръгват към границата (по една стъпка на ход)."""
    me = obs.me
    border = {c.id for c in frontier(obs)}
    dist = {cid: 0 for cid in border}
    q = deque(border)
    while q:
        x = q.popleft()
        for y in obs.countries[x].neighbors:
            if y not in dist and obs.countries[y].owner == me:
                dist[y] = dist[x] + 1
                q.append(y)
    for c in obs.my_countries:
        if c.id == skip or c.id in border or c.divisions < 2 or c.id not in dist:
            continue
        nxt = min((n for n in c.neighbors if dist.get(n, 99) < dist[c.id]), key=lambda n: (dist[n], n))
        o.move(c.id, nxt, c.divisions - 1)


# ------------------------------------------------------------------- маска
def action_masks(obs: Observation) -> List[List[bool]]:
    """Позволените стойности за всяка от 6-те части на действието."""
    cfg, my = obs.config, obs.my
    army = cfg.has("army")
    economy = [army or name != "армия" for name, *_ in ECONOMY]
    research = [my.research[b] < cfg.max_research_level for b in BRANCHES]
    if not any(research):
        research = [True] * len(BRANCHES)
    upgrade = [True] + [cfg.has("upgrades") and (army or s not in ("army", "fort"))
                        and upgrade_country(obs, s, my.tech) is not None for s in UPGRADES]
    if cfg.has("market"):
        need = obs.food_need()
        market = [True, my.food - 2 * need > 1, my.gold >= 1, my.tech >= 10, my.gold >= 2]
    else:
        market = [True] + [False] * (len(MARKET) - 1)
    build = [True] + [army and build_count(obs, my.tech) > 0] * (len(BUILD) - 1)
    attack = [True] + [army and can_attack(obs, cid) is not None for cid in country_ids(obs)]
    return [economy, research, upgrade, market, build, attack]


def action_mask(obs: Observation) -> List[bool]:
    """Маската като един плосък списък (така я иска MaskablePPO)."""
    return [x for part in action_masks(obs) for x in part]


# ----------------------------------------------------------------- действие
def decode(obs: Observation, action: Sequence[int]) -> Orders:
    """Превръща действието (6 цели числа) в заповеди.

    Непозволените стойности не чупят нищо: съответната част просто се пропуска.
    """
    cfg, my = obs.config, obs.my
    ids = country_ids(obs)
    sizes = action_sizes(len(ids))
    a = [int(x) for x in action]
    if len(a) != len(sizes):
        raise ValueError(f"действието трябва да е {len(sizes)} числа, а е {len(a)}")
    a = [x if 0 <= x < size else 0 for x, size in zip(a, sizes)]
    army = cfg.has("army")
    o = Orders()

    # 0 икономика: първо храна, останалото в пропорциите на избрания профил
    _, margin, tech, science, soldiers = ECONOMY[a[0]]
    set_economy(obs, o, tech, science, soldiers if army else 0.0, margin=margin)

    # 1 наука
    o.research = BRANCHES[a[1]]

    # 2 подобрение (фаза 5, след пазара)
    tech_left = my.tech
    if a[2] > 0 and cfg.has("upgrades"):
        sector = UPGRADES[a[2] - 1]
        cid = upgrade_country(obs, sector, tech_left)
        if cid is not None and (army or sector not in ("army", "fort")):
            c = obs.countries[cid]
            o.upgrade(cid, sector)
            tech_left -= cfg.upgrade_cost(sector, c.fort if sector == "fort" else c.levels[sector])

    # 3 пазар
    if cfg.has("market") and a[3] > 0:
        need = obs.food_need()
        fee = 1 + cfg.market_fee
        if a[3] == 1 and my.food - 2 * need > 1:
            o.sell("food", my.food - 2 * need, max(cfg.price_floor["food"], obs.prices["food"] * 0.9))
        elif a[3] == 2 and my.gold >= 1:
            o.buy("food", min(need, 0.5 * my.gold / (cfg.price_ceiling["food"] * fee)), cfg.price_ceiling["food"])
        elif a[3] == 3 and tech_left >= 10:
            o.sell("tech", tech_left / 2, max(cfg.price_floor["tech"], obs.prices["tech"] * 0.95))
            tech_left /= 2
        elif a[3] == 4 and my.gold >= 2:
            p = min(cfg.price_ceiling["tech"], obs.prices["tech"] * 1.1)
            o.buy("tech", 0.5 * my.gold / (p * fee), p)

    if not army:
        return o

    # 4 дивизии и 5 атака
    target = ids[a[5] - 1] if a[5] > 0 else None
    src = can_attack(obs, target) if target else None
    n_max = build_count(obs, max(0.0, tech_left))
    n = (0, max(1, n_max // 2) if n_max else 0, n_max)[a[4]]
    built_at = None
    if n > 0:
        built_at = src[0] if src else defense_country(obs)
        o.build_divisions(built_at, n)
    if src:
        k = obs.countries[src[0]].divisions - 1 + (n if built_at == src[0] else 0)
        o.move(src[0], target, k)
    _consolidate(obs, o, skip=src[0] if src else None)
    return o


def describe(obs: Observation, action: Sequence[int]) -> str:
    """Действието с думи, например за отпечатване по време на мач."""
    a = [int(x) for x in action]
    ids = country_ids(obs)
    up = "нищо" if a[2] == 0 else UPGRADES[a[2] - 1]
    att = "нищо" if a[5] == 0 else ids[a[5] - 1]
    return (f"икономика={ECONOMY[a[0]][0]}, наука={BRANCHES[a[1]]}, подобрение={up}, "
            f"пазар={MARKET[a[3]]}, дивизии={BUILD[a[4]]}, атака={att}")


# --------------------------------------------------------------- политики
def random_policy(seed: int = 0) -> Policy:
    """Случайно, но позволено действие. Долна граница за всеки обучен модел."""
    rng = random.Random(seed)

    def policy(vector: List[float], mask: List[bool]) -> List[int]:
        return [rng.choice([i for i, ok in enumerate(part) if ok]) for part in split_mask(mask)]
    return policy


class PolicyAgent(Agent):
    """Агент, който играе с обучена политика.

    Политиката е функция `policy(vector, mask)`: получава наблюдението като списък
    от числа (`encode`) и маската (`action_mask`) и връща 6 цели числа (действието).
    Подайте я в конструктора или наследете класа и напишете `load_policy`.
    Пример: examples/agent_ppo/agent.py.
    """
    name = "Политика"

    def __init__(self, policy: Optional[Policy] = None):
        self.policy = policy

    def load_policy(self) -> Policy:
        """Връща политиката. Вика се в `reset`, ако не е подадена в конструктора."""
        raise NotImplementedError("Подайте policy=... или напишете метода load_policy")

    def reset(self, me: int, config) -> None:
        # Моделът се зарежда тук, а не при първия ход: времето на reset не се мери.
        # Ако пишете свой reset, извикайте super().reset(me, config).
        if self.policy is None:
            self.policy = self.load_policy()

    def act(self, obs: Observation) -> Orders:
        if self.policy is None:
            self.policy = self.load_policy()
        return decode(obs, self.policy(encode(obs), action_mask(obs)))
