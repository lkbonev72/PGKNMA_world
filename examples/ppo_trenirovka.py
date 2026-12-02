"""Обучение с подсилване: PPO с маска на действията (седмица 5).

Нужни са:  pip install gymnasium stable-baselines3 sb3-contrib

    python examples/ppo_trenirovka.py --steps 100000 --out agents/alpha/model.zip
    python examples/ppo_trenirovka.py --steps 100000 --out agents/alpha/model.zip --more

Агентът се учи срещу ботовете. С --more продължава обучението на вече записан модел.
Накрая скриптът сравнява модела със случайна политика в едни и същи мачове.
В арената моделът играе чрез examples/agent_ppo/agent.py. Подробности: docs/RL.md.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # за да се намира empire от всяка папка

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from empire import play_match
from empire._cli import fix_console
from empire.config import PLACE_POINTS
from empire.gym_env import DEFAULT_OPPONENTS, EmpireEnv, sb3_policy
from empire.loader import make_agent
from empire.rl import PolicyAgent, random_policy


class Progress(BaseCallback):
    """Печата докъде е стигнало обучението и как се справя агентът."""

    def __init__(self, every: int):
        super().__init__()
        self.every, self.next = every, every
        self.places, self.rewards = [], []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "place" in info:
                self.places.append(info["place"])
            if "episode" in info:
                self.rewards.append(info["episode"]["r"])
        if self.num_timesteps >= self.next:
            self.next += self.every
            p, r = self.places[-50:], self.rewards[-50:]
            if p:
                print(f"{self.num_timesteps:>9} хода   мачове: {len(self.places):>5}   "
                      f"последните {len(p)}: средно място {sum(p) / len(p):.2f}, награда {sum(r) / len(r):.2f}")
        return True


def evaluate(policy, opponents, level, map_name, matches, seed0=50_000):
    """Мачове с фиксирани seed-ове: всеки модел играе едни и същи мачове."""
    places = []
    for i in range(matches):
        agents = [PolicyAgent(policy)] + [make_agent(s)[0] for s in opponents]
        places.append(play_match(agents, seed=seed0 + i, level=level, map_name=map_name).places[0])
    return places


def summary(label, places):
    points = sum(PLACE_POINTS[p - 1] for p in places) / len(places)
    wins = sum(p == 1 for p in places)
    print(f"  {label:<22} средно място {sum(places) / len(places):.2f}   точки {points:.2f}   победи {wins}/{len(places)}")


def main():
    fix_console()
    ap = argparse.ArgumentParser(description="Обучение на агент с MaskablePPO срещу ботовете")
    ap.add_argument("--steps", type=int, default=100_000, help="колко хода да играе по време на обучението")
    ap.add_argument("--out", default="examples/agent_ppo/model.zip", help="къде да запише модела")
    ap.add_argument("--more", action="store_true", help="продължава обучението на модела в --out")
    ap.add_argument("--level", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--map", default="europe", choices=["europe", "balkans"])
    ap.add_argument("--opponents", nargs="*", default=None,
                    help="опонентите, напр. bots:balanced agents/beta (по подразбиране 5-те бота)")
    ap.add_argument("--reward", default="both", choices=["rating", "place", "both"])
    ap.add_argument("--ent", type=float, default=0.0, help="награда за разнообразие (ent_coef), напр. 0.01")
    ap.add_argument("--envs", type=int, default=4, help="колко мача вървят едновременно")
    ap.add_argument("--procs", action="store_true", help="всеки мач в отделен процес (по-бързо при 4+ ядра)")
    ap.add_argument("--eval", type=int, default=30, help="колко мача за проверка накрая (0 = без)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)   # мрежата е малка: с много нишки torch губи време в изчакване
    torch.distributions.Distribution.set_default_validate_args(False)   # без излишни проверки на всеки ход

    opponents =a.opponents if a.opponents is not None else ([] if a.level == 0 else list(DEFAULT_OPPONENTS))
    env = make_vec_env(EmpireEnv, n_envs=a.envs, seed=a.seed,
                       env_kwargs=dict(opponents=opponents, level=a.level, map_name=a.map, reward=a.reward),
                       vec_env_cls=SubprocVecEnv if a.procs else DummyVecEnv)
    out = Path(a.out)
    if a.more:
        model = MaskablePPO.load(str(out), env=env, device="cpu")
        print(f"Продължавам обучението на {out}")
    else:
        model = MaskablePPO("MlpPolicy", env, n_steps=512, batch_size=256, ent_coef=a.ent,
                            policy_kwargs=dict(net_arch=[128, 128]), seed=a.seed, device="cpu")
    print(f"Обучение: {a.steps} хода, ниво {a.level}, карта {a.map}, опоненти: {' '.join(opponents) or 'няма'}")
    t0 = time.time()
    model.learn(a.steps, callback=Progress(every=max(a.steps // 20, 2048)), reset_num_timesteps=not a.more)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    env.close()
    print(f"\nМоделът е записан в {out} ({time.time() - t0:.0f} s)")

    if a.eval:
        print(f"\nПроверка в {a.eval} мача срещу същите опоненти:")
        summary("случайна политика", evaluate(random_policy(0), opponents, a.level, a.map, a.eval))
        summary("модел (най-вероятно)", evaluate(sb3_policy(model), opponents, a.level, a.map, a.eval))
        summary("модел (по вероятност)", evaluate(sb3_policy(model, deterministic=False),
                                                  opponents, a.level, a.map, a.eval))


if __name__ == "__main__":
    main()
