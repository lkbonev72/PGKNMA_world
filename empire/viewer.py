"""Записва мача като самостоятелна HTML страница (отваря се с двоен клик)."""
from __future__ import annotations

import json
from pathlib import Path

TEMPLATE = Path(__file__).parent / "data" / "viewer.html"


def write_html(replay: dict, path: str | Path) -> Path:
    data = json.dumps(replay, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__REPLAY_JSON__", data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def write_json(replay: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(replay, ensure_ascii=False), encoding="utf-8")
    return path
