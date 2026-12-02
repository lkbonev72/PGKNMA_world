"""Всички числа в правилата на едно място.

Учениците могат да четат тези стойности от `obs.config`, например
`obs.config.food_per_pop`. Пълното обяснение е в RULES.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Сектори, в които работят хората в една държава (дяловете f, t, s, m).
SECTORS = ("food", "tech", "science", "army")
# Подобрения, които се купуват с технологични точки в една държава.
UPGRADES = SECTORS + ("fort",)
# Клонове на научното дърво (бонуси за цялата империя).
BRANCHES = ("agro", "industry", "military", "governance")
# Стоки на пазара (срещу злато).
GOODS = ("food", "tech")

# Какво е включено на всяко ниво.
LEVEL_FEATURES = {
    0: {"labour", "research"},
    1: {"labour", "research", "upgrades", "market"},
    2: {"labour", "research", "upgrades", "market", "army"},
}

DEFAULT_LABOUR = (0.60, 0.25, 0.10, 0.05)


@dataclass
class GameConfig:
    level: int = 2
    map_name: str = "europe"
    balanced: bool = True          # балансиран режим: случайни ±20% и еднакви стартове
    jitter: float = 0.20
    start_population: float = 8.0  # население на стартовата държава в балансиран режим
    # Игрово население = pop_scale × √(реално население в милиони).
    # Така Германия (84 млн.) е ≈ 23, а България (6,4 млн.) ≈ 6,3: големите са по-ценни,
    # но не смачкват играта.
    pop_scale: float = 2.5

    min_turns: int = 90
    max_turns: int = 110

    # Производство: продукт = base_output * P * σ * дял * коефициент * бонуси
    base_output: float = 2.0
    sector_bonus: float = 0.15     # +15% на ниво подобрение (0–5)
    max_sector_level: int = 5
    max_fort_level: int = 3

    # Храна, растеж, глад
    food_per_pop: float = 1.0
    food_per_division: float = 0.5
    spoilage: float = 0.10
    growth_rate: float = 0.03
    capacity_factor: float = 1.25   # K = 1,25 × началното население
    famine_pop_loss: float = 0.10
    famine_stability_loss: float = 0.20

    # Злато
    tax_per_pop: float = 0.2
    gold_per_division: float = 0.2
    unpaid_army_stability_loss: float = 0.02   # и неплатените дивизии дезертират
    capital_min_stability: float = 0.3

    # Пазар
    market_fee: float = 0.05
    price_floor: dict = field(default_factory=lambda: {"food": 0.5, "tech": 1.0})
    price_ceiling: dict = field(default_factory=lambda: {"food": 2.0, "tech": 4.0})

    # Армия и бой
    division_recruits: float = 10.0
    division_tech: float = 5.0
    defender_bonus: float = 0.25
    fort_bonus: float = 0.20
    sea_attack_factor: float = 0.75
    combat_noise: float = 0.10       # ε е между 0,9 и 1,1
    winner_loss_factor: float = 0.5  # губи 0,5 × защита/атака от силите си
    loser_attacker_loss: float = 0.7
    loser_defender_loss: float = 0.3
    neutral_garrison_base: float = 1.0
    neutral_garrison_per_pop: float = 0.4

    # Превземане и стабилност
    capture_pop_loss: float = 0.10
    capture_stability: float = 0.3
    capture_tax_turns: float = 1.0    # еднократно данъци за 1 ход
    capital_loss_stability: float = 0.3
    base_admin_capacity: int = 3      # U
    overextension_penalty: float = 0.05
    stability_recovery: float = 0.02
    stability_per_division: float = 0.02
    max_garrison_stability: float = 0.06
    revolt_threshold: float = 0.3
    revolt_chance: float = 0.10
    native_after_turns: int = 20
    native_stability: float = 0.7

    # Наука
    research_base_cost: float = 50.0  # ниво k струва 50 × 2^(k−1)
    max_research_level: int = 5
    research_neighbor_discount: float = 0.25
    agro_food_bonus: float = 0.12
    agro_capacity_bonus: float = 0.10
    industry_tech_bonus: float = 0.12
    military_combat_bonus: float = 0.10
    governance_gold_bonus: float = 0.05
    governance_stability_bonus: float = 0.01

    # Подобрения (технологични точки)
    upgrade_cost_base: float = 20.0   # 20 × (ниво+1)^1,5
    fort_cost_base: float = 15.0      # 15 × (ниво+1)

    # Рейтинг
    weight_population: float = 0.40
    weight_science: float = 0.25
    weight_production: float = 0.20
    weight_countries: float = 0.15
    production_window: int = 10

    # Хегемония (само ниво 2+)
    hegemony_share: float = 0.5
    hegemony_turns: int = 5

    def has(self, feature: str) -> bool:
        return feature in LEVEL_FEATURES.get(self.level, LEVEL_FEATURES[2])

    # ---- цени, които агентите често смятат ----
    def research_cost(self, next_level: int) -> float:
        return self.research_base_cost * 2 ** (next_level - 1)

    def upgrade_cost(self, sector: str, current_level: int) -> float:
        if sector == "fort":
            return self.fort_cost_base * (current_level + 1)
        return self.upgrade_cost_base * (current_level + 1) ** 1.5


# Точки в лигата за места 1–6.
PLACE_POINTS = (10, 6, 4, 3, 2, 1)
