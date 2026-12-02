"""Пазарът: една обща цена на ход за всяка стока (двойно аукционно търгуване).

Всички поръчки се събират. Търси се цената, при която се търгува най-голямо
количество. Купувачите с лимит ≥ цената и продавачите с лимит ≤ цената търгуват
по тази цена. „Световният търговец“ винаги купува на пода и продава на тавана,
но агентите имат предимство пред него.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

EPS = 1e-9
BIG = 1e12


def _pro_rata(orders: List[Tuple[int, float, float]], total: float) -> Dict[int, float]:
    want = sum(q for _, q, _ in orders)
    fills: Dict[int, float] = {}
    if want <= EPS or total <= EPS:
        return fills
    k = min(1.0, total / want)
    for owner, q, _ in orders:
        fills[owner] = fills.get(owner, 0.0) + q * k
    return fills


def clear(bids: List[Tuple[int, float, float]], asks: List[Tuple[int, float, float]],
          floor: float, ceiling: float, ref: float):
    """bids/asks: (собственик, количество, лимит). Връща (цена, покупки, продажби)."""
    prices = {floor, ceiling}
    for _, _, p in bids + asks:
        prices.add(min(max(p, floor), ceiling))
    best_key, best = None, None
    for p in sorted(prices):
        d = sum(q for _, q, l in bids if l >= p - EPS)
        s = sum(q for _, q, l in asks if l <= p + EPS)
        world_buys = p <= floor + EPS
        world_sells = p >= ceiling - EPS
        dd = d + (BIG if world_buys else 0.0)
        ss = s + (BIG if world_sells else 0.0)
        vol = min(dd, ss)
        key = (round(vol, 9), -round(abs(dd - ss), 9) if not (world_buys or world_sells) else -BIG, -abs(p - ref))
        if best_key is None or key > best_key:
            best_key, best = key, (p, d, s, world_buys, world_sells, vol)
    p, d, s, world_buys, world_sells, vol = best
    if vol <= EPS:
        return ref, {}, {}
    buy_total = min(d, s + (BIG if world_sells else 0.0))
    sell_total = min(s, d + (BIG if world_buys else 0.0))
    buys = _pro_rata([b for b in bids if b[2] >= p - EPS], buy_total)
    sells = _pro_rata([a for a in asks if a[2] <= p + EPS], sell_total)
    return p, buys, sells
