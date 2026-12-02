# Какво вижда агентът и какво може да заповяда

## Агентът

```python
from empire import Agent, Orders

class MyAgent(Agent):
    name = "Алфа"                 # име в таблицата

    def reset(self, me, config):  # в началото на всеки мач
        ...

    def act(self, obs) -> Orders: # всеки ход, под 200 ms
        ...
```

Арената създава нов обект от класа ви за всеки мач. `reset` се вика преди първия ход.

## Наблюдението `obs`

| Поле | Тип | Какво е |
| --- | --- | --- |
| `obs.turn` | int | номер на хода (0 преди първия) |
| `obs.level` | int | нивото на играта (0, 1, 2) |
| `obs.me` | int | номерът на вашата империя |
| `obs.min_turns`, `obs.max_turns` | int | мачът свършва случайно между тях |
| `obs.my` | EmpireView | вашата империя (виж по-долу) |
| `obs.my_countries` | list[CountryView] | вашите държави |
| `obs.countries` | dict[str, CountryView] | всички 33 държави по код (`"BG"`, `"DE"`…) |
| `obs.empires` | dict[int, EmpireView] | всички империи |
| `obs.prices` | dict | цените на пазара от миналия ход: `{"food": 1.2, "tech": 2.5}` |
| `obs.price_history` | dict[str, list] | цените за всички минали ходове |
| `obs.events` | list[dict] | битки, превземания, глад, наука, търговия от миналия ход |
| `obs.errors` | list[str] | кои ваши заповеди от миналия ход са пропуснати и защо |
| `obs.history` | list[dict] | публичните данни за всеки минал ход (виж docs/DANNI.md) |
| `obs.config` | GameConfig | всички числа от правилата |

### CountryView – една държава

`id`, `name`, `region`, `owner` (номер на империя или `None`), `population`, `capacity`, `F`, `I`, `S`, `M`, `stability`, `divisions`, `levels` (речник food/tech/science/army → ниво), `fort`, `native`, `revolt`, `land` (съседи по суша), `sea` (съседи по море), `neighbors` (всички съседи), `labour` (само за вашите).

### EmpireView – една империя

`id`, `name`, `alive`, `capital`, `countries` (списък с кодове), `population`, `divisions`, `research` (речник agro/industry/military/governance → ниво), `rating`.

Само за вашата империя са попълнени и `food`, `gold`, `tech`, `science`, `recruits` (запаси), както и `production` (какво сте произвели миналия ход).

### Помощни методи

| Метод | Връща |
| --- | --- |
| `obs.is_mine(cid)` | дали държавата е ваша |
| `obs.neighbors(cid, sea=True)` | съседите като CountryView |
| `obs.is_sea_link(a, b)` | дали връзката е морска |
| `obs.border_targets()` | чужди и неутрални държави, които граничат с ваши |
| `obs.food_need(cid=None)` | колко храна изяжда държавата (или цялата империя) за ход |
| `obs.output(cid, sector, share)` | колко ще произведе държавата в сектор при даден дял |
| `obs.research_cost(branch)` | цената на следващото ниво в клона |
| `obs.attack_strength(n, sea=False)` | сила на атака с n дивизии (без случайността) |
| `obs.defense_strength(cid)` | сила на защитата на държава (без случайността) |
| `obs.config.upgrade_cost(sector, level)` | цена на подобрение |

## Заповедите `Orders`

```python
o = Orders()
o.set_labour("BG", food=0.55, tech=0.2, science=0.15, army=0.1)  # дялове на труда
o.research = "agro"                       # agro, industry, military, governance
o.upgrade("BG", "food")                   # food, tech, science, army, fort
o.build_divisions("BG", 2)                # нови дивизии
o.disband_divisions("BG", 1)              # разпускане
o.move("BG", "RO", 3)                     # към своя държава – преместване; към чужда – атака
o.buy("food", 10, 1.5)                    # купи до 10 храна, ако цената е ≤ 1,5
o.sell("tech", 5, 2.0)                    # продай до 5 технологии, ако цената е ≥ 2,0
return o
```

Всичко е по желание. Дяловете на труда и научният клон остават, докато не ги смените.

## Събития в `obs.events`

| `type` | Полета |
| --- | --- |
| `battle` | `country`, `attacker`, `defender`, `from`, `attack`, `defense`, `A`, `D`, `result` (`captured`/`repelled`), `attacker_lost`, `defender_lost` |
| `capture` | `country`, `by`, `from` |
| `famine` | `empire`, `shortage` |
| `trade` | `good`, `price`, `bought`, `sold` |
| `research` | `empire`, `branch`, `level` |
| `desertion` | `empire`, `divisions` |
| `independence` | `country`, `from` |
| `native`, `capital_moved`, `eliminated`, `hegemony`, `bounce`, `lost_retreat`, `isolated_famine` | вижте кода в `empire/engine.py` |
