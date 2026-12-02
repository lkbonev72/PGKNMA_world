"""Шаблон за агент на група.

1. Копирайте тази папка в своето хранилище (вижте docs/PODAVANE.md).
2. Сменете името в `name`.
3. Пипайте метода `act`. Той се вика веднъж на ход и трябва да върне Orders.

Пробвайте:
    python -m empire.play agents/<група> bots:balanced bots:militarist bots:scientist
    python -m empire.validate agents/<група>
"""
from empire import Agent, Orders


class MyAgent(Agent):
    name = "Шаблон"          # <- името на групата ви в таблицата

    def reset(self, me, config):
        # Извиква се в началото на всеки мач. Тук нулирайте всичко, което агентът помни.
        self.me = me
        self.memory = []

    def act(self, obs):
        o = Orders()
        cfg = obs.config
        my = obs.my

        # Ако някоя заповед от миналия ход е пропусната, тук пише защо.
        # print(obs.errors)

        # ---------- 1. Труд: първо храна, после останалото ----------
        for c in obs.my_countries:
            need = obs.food_need(c.id)                 # колко храна изяжда държавата
            full = obs.output(c.id, "food", 1.0)       # колко храна дава, ако всички са на полето
            food = min(1.0, 1.15 * need / full) if full > 0 else 1.0
            rest = 1.0 - food
            army = 0.25 if obs.level >= 2 else 0.0
            o.set_labour(c.id, food, rest * 0.45, rest * 0.30, rest * army)

        # ---------- 2. Наука ----------
        # Най-евтиният клон, който още не е на ниво 5.
        o.research = min(my.research, key=lambda b: my.research[b])

        # ---------- 3. Пазар (от ниво 1) ----------
        if obs.level >= 1:
            surplus = my.food - 2 * obs.food_need()
            if surplus > 0:
                o.sell("food", surplus, obs.prices["food"] * 0.9)
            if my.food < obs.food_need() and my.gold > 1:
                price = cfg.price_ceiling["food"] * (1 + cfg.market_fee)
                o.buy("food", min(obs.food_need() - my.food, my.gold / price), cfg.price_ceiling["food"])

        # ---------- 4. Подобрения (от ниво 1) ----------
        if obs.level >= 1:
            capital = obs.countries[my.capital]
            cost = cfg.upgrade_cost("food", capital.levels["food"])
            if my.tech > cost + 20 and capital.levels["food"] < cfg.max_sector_level:
                o.upgrade(capital.id, "food")

        # ---------- 5. Армия (от ниво 2) ----------
        if obs.level >= 2:
            # Всяка дивизия иска злато всеки ход. Строим само толкова, колкото можем да издържаме.
            spare_gold = my.production["gold"] - cfg.gold_per_division * my.divisions
            affordable = int(spare_gold / cfg.gold_per_division)
            n = int(min(my.recruits // cfg.division_recruits, my.tech // cfg.division_tech, affordable))
            if n > 0:
                o.build_divisions(my.capital, n)
            elif affordable < 0 and my.gold < 1:
                # Няма злато за армията: разпускаме излишните дивизии в най-голямата си армия.
                biggest = max(obs.my_countries, key=lambda c: c.divisions)
                o.disband_divisions(biggest.id, min(-affordable, biggest.divisions - 1))

            # Атакуваме най-слабата съседна държава, ако сме поне 1,5 пъти по-силни.
            for c in obs.my_countries:
                if c.divisions < 2:
                    continue
                for t in obs.neighbors(c.id):
                    if t.owner == obs.me:
                        continue
                    attack = obs.attack_strength(c.divisions - 1, sea=obs.is_sea_link(c.id, t.id))
                    if attack > 1.5 * obs.defense_strength(t.id):
                        o.move(c.id, t.id, c.divisions - 1)
                        break

        return o
