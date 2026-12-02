"""Среди за обучение с подсилване: Gymnasium (един агент) и PettingZoo (всички империи).

Нужни са допълнителни библиотеки:

    pip install gymnasium stable-baselines3 sb3-contrib      # PPO с маска
    pip install pettingzoo                                   # само за EmpireParallelEnv

Пример:

    from sb3_contrib import MaskablePPO
    from empire.gym_env import EmpireEnv

    env = EmpireEnv(level=2)                  # вие срещу 5 бота
    model = MaskablePPO("MlpPolicy", env, verbose=1)
    model.learn(100_000)
    model.save("model.zip")

Наблюдението, действията и маската са описани в `empire/rl.py` и docs/RL.md.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .agent import Agent
from .config import PLACE_POINTS, GameConfig
from .engine import Game
from .loader import make_agent
from .orders import Orders
from .rl import RATING_SCALE, Policy, action_mask, action_masks, action_sizes, decode, encode, obs_size

try:
    from pettingzoo import ParallelEnv
except ImportError:  # PettingZoo е нужен само за EmpireParallelEnv
    ParallelEnv = object

DEFAULT_OPPONENTS = ("bots:balanced", "bots:militarist", "bots:scientist", "bots:trader", "bots:farmer")
REWARDS = ("rating", "place", "both")

Opponent = Union[str, Agent, type]


def _make_opponent(spec: Opponent) -> Agent:
    """Бот или агент от низ ("bots:farmer", "agents/alpha"), от клас или готов обект."""
    if isinstance(spec, str):
        return make_agent(spec)[0]
    if isinstance(spec, type):
        return spec()
    return spec


def _place_reward(game: Game, eid: int) -> float:
    """Точките в лигата за мястото, делени на 10: 1,0 за първо място … 0,1 за шесто."""
    place = game.ranking().index(eid) + 1
    return PLACE_POINTS[place - 1] / 10 if place <= len(PLACE_POINTS) else 0.0


def _spaces(cfg: GameConfig):
    n = len(Game(1, seed=0, config=cfg).countries)
    box = spaces.Box(0.0, 1.0, (obs_size(n),), dtype=np.float32)
    return box, spaces.MultiDiscrete(action_sizes(n))


class EmpireEnv(gym.Env):
    """Една империя се учи, останалите се управляват от ботове или от готови агенти.

    opponents – ботове ("bots:balanced"), папки с агенти ("agents/alpha"), класове или обекти;
                по подразбиране 5-те бота без Случайния (на ниво 0 сте сами)
    reward    – "rating": 10 × промяната на рейтинга всеки ход;
                "place": точките за мястото / 10 в края на мача;
                "both": и двете (по подразбиране)
    random_seat – на кое място на масата сте: случайно или винаги 0

    За MaskablePPO средата има метод `action_masks()`.
    В `reset(options={"game_seed": 7})` може да зададете точен мач (за сравнения).
    """
    metadata = {"render_modes": []}

    def __init__(self, opponents: Optional[Sequence[Opponent]] = None, level: int = 2,
                 map_name: str = "europe", balanced: bool = True, reward: str = "both",
                 random_seat: bool = True, config: Optional[GameConfig] = None):
        if reward not in REWARDS:
            raise ValueError(f"reward трябва да е едно от {REWARDS}")
        self.cfg = config or GameConfig(level=level, map_name=map_name, balanced=balanced)
        if opponents is None:
            opponents = () if self.cfg.level == 0 else DEFAULT_OPPONENTS
        self.opponent_specs = list(opponents)
        self.reward_mode = reward
        self.random_seat = random_seat
        self.observation_space, self.action_space = _spaces(self.cfg)
        self.game: Optional[Game] = None
        self.me = 0
        self.agents: List[Optional[Agent]] = []
        self.opponent_crashes = 0
        self._obs = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        game_seed = options.get("game_seed")
        if game_seed is None:
            game_seed = int(self.np_random.integers(0, 2 ** 31 - 1))
        opps = [_make_opponent(s) for s in self.opponent_specs]
        n = len(opps) + 1
        self.me = int(self.np_random.integers(n)) if self.random_seat else 0
        self.agents = opps[:self.me] + [None] + opps[self.me:]
        names = ["Обучаван" if a is None else getattr(a, "name", type(a).__name__) for a in self.agents]
        self.game = Game(n, seed=int(game_seed), config=self.cfg, names=names)
        for i, a in enumerate(self.agents):
            if a is not None:
                a.reset(i, self.cfg)
        self._obs = self.game.observe(self.me)
        return self._vector(), self._info()

    def step(self, action):
        g = self.game
        if g is None:
            raise RuntimeError("Извикайте reset() преди step()")
        orders: Dict[int, Orders] = {self.me: decode(self._obs, action)}
        for i, a in enumerate(self.agents):
            if a is None or not g.empires[i].alive:
                continue
            try:
                orders[i] = a.act(g.observe(i))
            except Exception:  # noqa: BLE001 – както в арената: грешка = празни заповеди
                self.opponent_crashes += 1
                orders[i] = Orders()
        e = g.empires[self.me]
        before = e.rating
        g.step(orders)
        terminated = g.done or not e.alive
        reward = 0.0
        if self.reward_mode in ("rating", "both"):
            reward += RATING_SCALE * (e.rating - before)
        if terminated and self.reward_mode in ("place", "both"):
            reward += _place_reward(g, self.me)
        self._obs = g.observe(self.me)
        info = self._info()
        if terminated:
            info["place"] = g.ranking().index(self.me) + 1
        return self._vector(), float(reward), terminated, False, info

    def action_masks(self) -> np.ndarray:
        return np.array(action_mask(self._obs), dtype=bool)

    def observation(self):
        """Наблюдението на обучаваната империя като Observation (за отпечатване и проверки)."""
        return self._obs

    def _vector(self) -> np.ndarray:
        return np.array(encode(self._obs), dtype=np.float32)

    def _info(self) -> dict:
        e = self.game.empires[self.me]
        return {"turn": self.game.turn, "seat": self.me, "rating": e.rating, "errors": list(self._obs.errors)}


class EmpireParallelEnv(ParallelEnv):
    """Всички империи се управляват отвън: за самоигра (self-play) и за обучение на няколко агента.

    Агентите са "empire_0", "empire_1", … Наблюдението на всеки е речник
    {"observation": вектор, "action_mask": маска}, както е прието в PettingZoo.
    Маската е кортеж от 6 масива (по един за всяка част на действието);
    плоска става с np.concatenate(obs["action_mask"]).
    """
    metadata = {"name": "pgknma_world_v0", "render_modes": []}

    def __init__(self, n_empires: int = 6, level: int = 2, map_name: str = "europe",
                 balanced: bool = True, reward: str = "both", config: Optional[GameConfig] = None):
        if ParallelEnv is object:
            raise ImportError("EmpireParallelEnv иска PettingZoo:  pip install pettingzoo")
        if reward not in REWARDS:
            raise ValueError(f"reward трябва да е едно от {REWARDS}")
        self.cfg = config or GameConfig(level=level, map_name=map_name, balanced=balanced)
        self.n_empires = n_empires
        self.reward_mode = reward
        self.possible_agents = [f"empire_{i}" for i in range(n_empires)]
        self.agents: List[str] = []
        box, act = _spaces(self.cfg)
        # маската е по един масив за всяка от 6-те части: така я приема action_space.sample(mask=...)
        mask = spaces.Tuple([spaces.Box(0, 1, (int(k),), dtype=np.int8) for k in act.nvec])
        self._obs_space = spaces.Dict({"observation": box, "action_mask": mask})
        self._act_space = act
        self._rng = np.random.default_rng()
        self.game: Optional[Game] = None
        self._obs = {}

    def observation_space(self, agent: str):
        return self._obs_space

    def action_space(self, agent: str):
        return self._act_space

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        game_seed = (options or {}).get("game_seed")
        if game_seed is None:
            game_seed = int(self._rng.integers(0, 2 ** 31 - 1))
        self.game = Game(self.n_empires, seed=int(game_seed), config=self.cfg)
        self.agents = list(self.possible_agents)
        self._observe()
        return {a: self._pack(a) for a in self.agents}, {a: self._info(a) for a in self.agents}

    def step(self, actions: dict):
        g = self.game
        acting = list(self.agents)
        orders = {self._eid(a): decode(self._obs[a], actions[a]) for a in acting if a in actions}
        before = {a: g.empires[self._eid(a)].rating for a in acting}
        g.step(orders)
        self._observe()
        rewards, terms, truncs, infos, obs = {}, {}, {}, {}, {}
        for a in acting:
            e = g.empires[self._eid(a)]
            done = g.done or not e.alive
            r = RATING_SCALE * (e.rating - before[a]) if self.reward_mode in ("rating", "both") else 0.0
            if done and self.reward_mode in ("place", "both"):
                r += _place_reward(g, e.id)
            rewards[a], terms[a], truncs[a] = float(r), done, False
            obs[a], infos[a] = self._pack(a), self._info(a)
            if done:
                infos[a]["place"] = g.ranking().index(e.id) + 1
        self.agents = [a for a in acting if not terms[a]]
        return obs, rewards, terms, truncs, infos

    def _eid(self, agent: str) -> int:
        return int(agent.rsplit("_", 1)[1])

    def _observe(self) -> None:
        self._obs = {a: self.game.observe(self._eid(a)) for a in self.possible_agents}

    def _pack(self, agent: str) -> dict:
        o = self._obs[agent]
        return {"observation": np.array(encode(o), dtype=np.float32),
                "action_mask": tuple(np.array(p, dtype=np.int8) for p in action_masks(o))}

    def _info(self, agent: str) -> dict:
        e = self.game.empires[self._eid(agent)]
        return {"turn": self.game.turn, "rating": e.rating}


# ------------------------------------------------- обучен модел като агент
def sb3_policy(model, deterministic: bool = True) -> Policy:
    """Политика policy(vector, mask) от модел на Stable-Baselines3 (MaskablePPO или PPO).

    deterministic=True винаги избира най-вероятното действие и мачът се повтаря точно.
    deterministic=False тегли действието според вероятностите на модела.
    """
    expected = model.observation_space.shape[0]

    def policy(vector: List[float], mask: List[bool]) -> List[int]:
        if len(vector) != expected:
            raise ValueError(f"Моделът очаква {expected} числа, а наблюдението е {len(vector)}: "
                             "обучен е за друга карта или за друга версия на empire/rl.py")
        x = np.asarray(vector, dtype=np.float32)
        try:
            a, _ = model.predict(x, action_masks=np.asarray(mask, dtype=bool), deterministic=deterministic)
        except TypeError:  # обикновеният PPO не приема маска
            a, _ = model.predict(x, deterministic=deterministic)
        return [int(v) for v in np.asarray(a).reshape(-1)]
    return policy


def load_policy(path: Union[str, Path], algo=None, deterministic: bool = True) -> Policy:
    """Зарежда модел (по подразбиране MaskablePPO) от .zip и връща политика за PolicyAgent."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Няма модел {path}. Обучете го: python examples/ppo_trenirovka.py --out {path}")
    import torch
    torch.set_num_threads(1)   # малката мрежа е най-бърза на една нишка; арената пуска много процеси
    if algo is None:
        from sb3_contrib import MaskablePPO as algo
    return sb3_policy(algo.load(str(path), device="cpu"), deterministic)
