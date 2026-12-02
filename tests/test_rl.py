"""Тестове на обучението с подсилване:  python -m pytest -q

Тестовете с Gymnasium, PettingZoo и Stable-Baselines3 се пропускат, ако библиотеките липсват.
"""
from pathlib import Path

import pytest

from empire import Game, GameConfig, play_match
from empire.bots import BOTS
from empire.loader import load_agent_class
from empire.rl import (ECONOMY, PolicyAgent, action_mask, action_masks, action_sizes, country_ids,
                       decode, encode, obs_size, random_policy, split_mask)

ROOT = Path(__file__).resolve().parents[1]
OPPONENTS = ["balanced", "militarist", "scientist", "trader", "farmer"]


@pytest.mark.parametrize("level", [0, 1, 2])
def test_random_policy_gives_valid_orders(level):
    n = 0 if level == 0 else len(OPPONENTS)
    agents = [PolicyAgent(random_policy(1))] + [BOTS[k]() for k in OPPONENTS[:n]]
    r = play_match(agents, seed=4, level=level)
    assert r.stats[0].crashes == 0
    assert r.stats[0].invalid == 0


def test_vector_and_mask():
    g = Game(6, seed=2, config=GameConfig(level=2))
    policy = random_policy(3)
    for _ in range(40):
        obs = g.observe(0)
        v, m = encode(obs), action_mask(obs)
        n = len(obs.countries)
        assert len(v) == obs_size(n) and all(0.0 <= x <= 1.0 for x in v)
        assert len(m) == sum(action_sizes(n))
        assert all(any(part) for part in split_mask(m))
        g.step({0: decode(obs, policy(v, m))})


def test_level0_mask_has_no_army_market_upgrades():
    obs = Game(1, seed=1, config=GameConfig(level=0)).observe(0)
    economy, _, upgrade, market, build, attack = action_masks(obs)
    assert not economy[[name for name, *_ in ECONOMY].index("армия")]
    assert upgrade == [True] + [False] * 5
    assert market == [True] + [False] * 4
    assert build == [True, False, False]
    assert attack == [True] + [False] * len(obs.countries)


def test_masked_actions_are_skipped():
    g = Game(2, seed=1, config=GameConfig(level=2))
    obs = g.observe(0)
    own = country_ids(obs).index(obs.my.capital) + 1
    o = decode(obs, [0, 0, 5, 0, 0, own])   # укрепление без граница с империя, атака към себе си
    assert not o.moves and not o.upgrades
    g.step({0: o})
    assert g.empires[0].errors == []


def test_attack_action_captures():
    g = Game(1, seed=4, config=GameConfig(level=2))
    cap = g.countries[g.empires[0].capital]
    target = next(n for n in cap.land if g.countries[n].owner is None)
    cap.divisions = 40
    obs = g.observe(0)
    assert action_masks(obs)[5][country_ids(obs).index(target) + 1]
    g.step({0: decode(obs, [0, 0, 0, 0, 0, country_ids(obs).index(target) + 1])})
    assert g.countries[target].owner == 0


def test_policy_agent_deterministic_and_loadable():
    a = play_match([PolicyAgent(random_policy(5))] + [BOTS[k]() for k in OPPONENTS], seed=7)
    b = play_match([PolicyAgent(random_policy(5))] + [BOTS[k]() for k in OPPONENTS], seed=7)
    assert a.ratings == b.ratings
    cls, label = load_agent_class(str(ROOT / "examples" / "agent_ppo"))   # без модел и без gymnasium
    assert issubclass(cls, PolicyAgent) and label == "PPO"


def test_policy_loaded_in_reset():
    class Loaded(PolicyAgent):
        def load_policy(self):
            return random_policy(0)

    agent = Loaded()
    agent.reset(0, GameConfig())          # моделът се зарежда преди първия ход, а не по време на него
    assert agent.policy is not None


# ------------------------------------------------ с външни библиотеки
def test_gym_env():
    pytest.importorskip("gymnasium")
    import numpy as np
    from gymnasium.utils.env_checker import check_env
    from empire.gym_env import EmpireEnv

    env = EmpireEnv(level=2, map_name="balkans", opponents=["bots:balanced", "bots:militarist", "bots:farmer"])
    check_env(env, skip_render_check=True)

    def episode(seed):
        obs, info = env.reset(seed=seed)
        rng = np.random.default_rng(0)
        rewards, done = [], False
        while not done:
            parts = np.split(env.action_masks(), np.cumsum(env.action_space.nvec)[:-1])
            obs, r, done, truncated, info = env.step([rng.choice(np.flatnonzero(p)) for p in parts])
            rewards.append(r)
        return rewards, info

    r1, info = episode(3)
    r2, _ = episode(3)
    assert r1 == r2
    assert 1 <= info["place"] <= 4 and not info["errors"]


def test_pettingzoo_env():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_api_test
    from empire.gym_env import EmpireParallelEnv

    parallel_api_test(EmpireParallelEnv(n_empires=4, map_name="balkans"), num_cycles=50)


def test_maskable_ppo_trains_and_plays(tmp_path):
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO
    from empire.gym_env import EmpireEnv, load_policy

    env = EmpireEnv(map_name="balkans", opponents=["bots:farmer", "bots:militarist"])
    model = MaskablePPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=1, seed=0, device="cpu")
    model.learn(128)
    path = tmp_path / "model.zip"
    model.save(str(path))
    agent = PolicyAgent(load_policy(path))
    r = play_match([agent, BOTS["farmer"](), BOTS["militarist"]()], seed=1, map_name="balkans")
    assert r.stats[0].crashes == 0 and r.stats[0].invalid == 0
    with pytest.raises(FileNotFoundError):
        load_policy(tmp_path / "missing.zip")
