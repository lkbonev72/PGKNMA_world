"""Зареждане на агент от папка, файл или по име на бот.

Спецификации:
    bots:farmer          – вграден бот (random, farmer, scientist, militarist, trader, balanced)
    agents/alpha         – папка с agent.py
    agents/alpha/agent.py
"""
from __future__ import annotations

import importlib.util
import inspect
import itertools
import sys
from pathlib import Path
from typing import Tuple, Type

from .agent import Agent
from .bots import BOTS

_counter = itertools.count()
_cache = {}


def _agent_file(spec: str) -> Path:
    p = Path(spec)
    if p.is_dir():
        p = p / "agent.py"
    if not p.exists():
        raise FileNotFoundError(f"Няма агент в '{spec}' (очаква се папка с agent.py)")
    return p.resolve()


def load_agent_class(spec: str) -> Tuple[Type[Agent], str]:
    """Връща (клас на агента, име за таблицата)."""
    if spec in _cache:
        return _cache[spec]
    if spec.startswith("bots:"):
        key = spec.split(":", 1)[1]
        if key not in BOTS:
            raise ValueError(f"Няма бот '{key}'. Има: {', '.join(BOTS)}")
        out = (BOTS[key], f"бот:{BOTS[key].name}")
        _cache[spec] = out
        return out

    path = _agent_file(spec)
    folder = str(path.parent)
    uid = next(_counter)
    mod_name = f"_pgknma_agent_{uid}"
    before = set(sys.modules)
    sys.path.insert(0, folder)
    try:
        s = importlib.util.spec_from_file_location(mod_name, path)
        module = importlib.util.module_from_spec(s)
        sys.modules[mod_name] = module
        s.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
    # Помощните модули на агента (напр. utils.py) се преименуват, за да не се
    # бъркат с едноименните модули на друга група в същата арена.
    for name in set(sys.modules) - before:
        m = sys.modules.get(name)
        f = getattr(m, "__file__", None) or ""
        if name != mod_name and f and str(Path(f).resolve()).startswith(folder):
            sys.modules[f"_pgknma_{uid}_{name}"] = sys.modules.pop(name)

    classes = [c for _, c in inspect.getmembers(module, inspect.isclass)
               if issubclass(c, Agent) and c is not Agent and c.__module__ == mod_name]
    if not classes:
        raise TypeError(f"{path}: не намирам клас, който наследява empire.Agent")
    if len(classes) > 1:
        named = [c for c in classes if c.__name__ == "MyAgent"]
        classes = named or classes
    cls = classes[0]
    label = getattr(cls, "name", None)
    if not label or label == Agent.name:
        label = path.parent.name
    out = (cls, label)
    _cache[spec] = out
    return out


def make_agent(spec: str) -> Tuple[Agent, str]:
    cls, label = load_agent_class(spec)
    return cls(), label
