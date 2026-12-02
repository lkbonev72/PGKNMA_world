"""Агент, който играе с модел, обучен с PPO (вижте docs/RL.md).

1. Копирайте тази папка в хранилището на групата, например agents/alpha.
2. Обучете модел:   python examples/ppo_trenirovka.py --out agents/alpha/model.zip
3. Пробвайте:       python -m empire.play agents/alpha bots:balanced bots:militarist --open
4. Подайте и model.zip заедно с agent.py.

Нужни са gymnasium, stable-baselines3 и sb3-contrib и на компютъра, на който върви арената.
"""
from functools import lru_cache
from pathlib import Path

from empire.rl import PolicyAgent

MODEL = Path(__file__).with_name("model.zip")


@lru_cache(maxsize=1)
def _policy():
    # Моделът се зарежда веднъж за целия турнир, а не за всеки мач.
    from empire.gym_env import load_policy
    return load_policy(MODEL)


class MyAgent(PolicyAgent):
    name = "PPO"              # <- името на групата ви в таблицата

    def load_policy(self):
        return _policy()

    # Може да промените решението на модела, преди да стане заповеди, например:
    # def act(self, obs):
    #     orders = super().act(obs)
    #     ...
    #     return orders
