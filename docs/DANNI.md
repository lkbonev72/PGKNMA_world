# Данни от мачовете

Играта дава данни на два места: по време на мача (`obs.history`) и след мачовете (набор от данни от арената). Първите служат на агента да следи опонентите си, а вторите – за анализ и обучение на модели.

## 1. По време на мача: `obs.history`

`obs.history` е списък с по един запис за всеки минал ход. Записът е публичен: всички агенти виждат едно и също.

```python
frame = obs.history[-1]          # последният ход
frame["turn"]                    # номер на хода
frame["owner"]["DE"]             # чия е Германия (номер на империя или None)
frame["population"]["DE"]
frame["divisions"]["DE"]
frame["stability"]["DE"]
frame["empires"][2]["rating"]    # рейтинг на империя 2
frame["empires"][2]["divisions"] # общо дивизии на империя 2
frame["empires"][2]["research"]  # нива в науката
frame["prices"]["food"]
frame["events"]                  # битки, превземания, глад, търговия
```

Не променяйте `obs.history`: това е същият списък, който ползва двигателят.

**Идеи:**
- Колко бързо расте армията на съседа? Ако за 5 хода е удвоил дивизиите си на границата ви, вероятно ще атакува.
- Коя империя атакува най-често и кого?
- Цените на храната растат ли? Тогава е по-изгодно да я произвеждате, отколкото да я купувате.

## 2. След мачовете: набор от данни

```
python -m empire.arena --agents bots:balanced bots:militarist bots:scientist bots:trader bots:farmer bots:random --matches 200 --data --out moi_danni
```

След всяка пробна битка учителят ще ви дава същите данни от истинските мачове.

### `data/turns.csv` – една таблица за всичко

Един ред е един ход на една империя в един мач. Отваря се с Excel или с pandas.

| Колони | Какво е |
| --- | --- |
| `match`, `seed`, `turn`, `empire`, `agent`, `level` | кой, кога, къде |
| `countries`, `population`, `divisions` | състояние в началото на хода |
| `food`, `gold`, `tech`, `science`, `recruits` | запаси |
| `prod_food` … `prod_gold` | какво е произвела империята в миналия ход |
| `research_agro` … `research_governance` | нива в науката |
| `labour_food` … `labour_army` | средни дялове на труда (претеглени с населението) |
| `order_research`, `n_upgrades`, `n_build`, `n_moves`, `n_attacks` | какви заповеди е дал агентът |
| `buy_food`, `sell_food`, `buy_tech`, `sell_tech` | поръчки на пазара |
| `price_food`, `price_tech` | цените |
| `rating`, `rating_after`, `reward` | рейтинг преди и след хода; наградата е разликата |
| `final_place` | на кое място е завършила империята в мача |

```python
import pandas as pd
df = pd.read_csv("moi_danni/data/turns.csv")
winners = df[df.final_place == 1]
print(winners.groupby("agent")[["labour_food", "labour_tech", "labour_science", "labour_army"]].mean())
```

### `data/matches/<мач>.jsonl.gz` – всичко за всеки ход

Всеки ред съдържа:
- `obs`: пълното наблюдение, което агентът е видял (без history);
- `orders`: заповедите, които е дал;
- `reward`: промяната на рейтинга;
- `final_place`: мястото в края.

С тези данни може да обучите модел, който имитира агент: по `obs` предсказва `orders`.

```python
from empire.dataset import read_jsonl
for row in read_jsonl("moi_danni/data/matches/m0001.jsonl.gz"):
    obs, orders = row["obs"], row["orders"]
```

## Задачи за машинно обучение

| Задача | Вход | Изход | Модел |
| --- | --- | --- | --- |
| Ще спечелим ли? | състояние на ход 30 | `final_place` | логистична регресия, дърво |
| Ще ни атакуват ли? | армиите на съседите за последните 5 хода | атака в следващия ход (от `events`) | дърво, случайна гора |
| Каква ще е цената? | история на цените | цена в следващия ход | линейна регресия |
| Клониране на победител | `obs` на победителите | дялове на труда, научен клон | регресия или невронна мрежа |
| Обучение с подсилване | `obs` | заповеди; наградата е `reward` | PPO (седмица 5, [RL.md](RL.md)) |

Примерите са в папка `examples/`.
