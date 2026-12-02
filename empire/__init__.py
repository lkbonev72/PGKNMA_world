"""PGKNMA World – игра за агенти върху картата на Европа."""
from .agent import Agent
from .config import BRANCHES, GOODS, SECTORS, UPGRADES, GameConfig
from .engine import Game
from .observation import CountryView, EmpireView, Observation
from .orders import MarketOrder, Orders
from .runner import MatchResult, play_match

__version__ = "0.1.0"

__all__ = [
    "Agent", "Orders", "MarketOrder", "Observation", "CountryView", "EmpireView",
    "Game", "GameConfig", "play_match", "MatchResult",
    "SECTORS", "UPGRADES", "BRANCHES", "GOODS",
]
