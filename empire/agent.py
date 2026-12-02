"""Базов клас за всички агенти."""
from __future__ import annotations

from .observation import Observation
from .orders import Orders


class Agent:
    """Наследете този клас и напишете метода `act`.

    `act` се извиква веднъж на ход. Трябва да върне `Orders` за под 200 ms.
    """

    name: str = "Агент"

    def reset(self, me: int, config) -> None:
        """Извиква се в началото на всеки мач. Тук нулирайте паметта на агента."""

    def act(self, obs: Observation) -> Orders:
        raise NotImplementedError
