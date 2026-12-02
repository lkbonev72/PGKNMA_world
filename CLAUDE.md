# PGKNMA World – контекст за Claude Code

Отговаряй на български. Документацията и съобщенията към учениците са на български.

## Какво е проектът

Походова игра за агенти върху картата на Европа (33 държави) за 11. клас, специалност „Програмиране на ИИ“ в ПГКНМА „Проф. М. Балкански“. Има 5 групи по 3–4 ученици и 2 часа седмично за 8 седмици. Учителят е lkbonev72 (Людмил Бонев). Идеята идва от хакатона на Шварц (retail-simulator arena): агенти, лига, клониране на поведение, PPO.

- Главно хранилище: https://github.com/lkbonev72/PGKNMA_world (публично)
- Хранилищата на групите са частни, клонирани в `agents/<група>/`, и са извън главния git
- Подаването е с git тагове `proba-1`, `proba-2`, `final`
- Концепцията е в claude.ai: https://claude.ai/artifact/MM9gvUXnqrb847mUqbLG5S

## Структура

| Път | Какво е |
| --- | --- |
| `empire/config.py` | всички числа в правилата (GameConfig) |
| `empire/engine.py` | Game: ходът в 7 фази |
| `empire/observation.py`, `orders.py`, `agent.py` | API за агентите |
| `empire/market.py` | един клиринг на ход за всяка стока |
| `empire/bots.py` | 6 бота: random, farmer, scientist, militarist, trader, balanced |
| `empire/runner.py` | play_match: време, грешки, запис, набор от данни |
| `empire/arena.py`, `validate.py`, `play.py` | командите в терминала |
| `empire/dataset.py` | turns.csv и matches/*.jsonl.gz |
| `empire/rl.py` | само стандартната библиотека: наблюдение → вектор, 6 опростени действия, маска, PolicyAgent |
| `empire/gym_env.py` | EmpireEnv (Gymnasium) и EmpireParallelEnv (PettingZoo), load_policy за SB3 |
| `examples/ppo_trenirovka.py`, `examples/agent_ppo/` | обучение с MaskablePPO и агент с model.zip |
| `empire/data/` | countries.csv, map_europe.json, viewer.html |
| `agents/template/` | шаблон за групите |
| `RULES.md`, `docs/` | правила и указания на български |

## Правила за промени

- `empire/` ползва само стандартната библиотека, защото учениците са на училищни компютри. Външни библиотеки (gymnasium, numpy, sb3) са позволени само в незадължителни модули с импорт вътре в тях.
- Мачът е детерминиран при даден seed. Всяка случайност минава през `self.rng`.
- Всяко число в правилата е в `GameConfig`. При промяна обнови `RULES.md` и `CHANGELOG.md` и вдигни `__version__`.
- Не чупи API-то на агентите (`Observation`, `Orders`, `Agent`), защото агентите на групите зависят от него. Добавяй, не преименувай.
- Минимална версия: Python 3.9.
- Промяна в `encode` или в действията прави старите модели неизползваеми. Отбележи я в CHANGELOG.
- Преди commit:
  - `python -m pytest -q` (с `.venv/Scripts/python` минават и тестовете с gymnasium, pettingzoo и sb3; без тях се пропускат);
  - турнир между ботовете: `python -m empire.arena --agents bots:balanced bots:militarist bots:scientist bots:trader bots:farmer bots:random --matches 60 --replays 0`.

## Състояние (2 декември 2026, версия 0.2)

- Нивата 0–2 работят. Ниво 3 (дипломация) е следващ етап, извън основното състезание.
- Има среда за обучение с подсилване (`empire/gym_env.py`, `docs/RL.md`). Локално `.venv` (Python 3.13) има gymnasium, pettingzoo, SB3, sb3-contrib и torch за процесор. В Anaconda (Python 3.11) има pytest, но няма тези библиотеки.
- Мерено в 60 мача срещу 5-те бота (средно място):
  - случайна политика с маската: 2,42;
  - MaskablePPO след 300 000 хода (`ent_coef=0`): 2,10;
  - прости правила в 6-те действия: 1,78;
  - Балансираният на същото място: 2,38.
- Без прага `ATTACK_MIN_RATIO` PPO не се учеше: 4,08 срещу 4,05 за случайната политика. Моделът от 300 000 хода е локално в `examples/agent_ppo/model.zip` (извън git).
- В Windows SubprocVecEnv не тръгва от скрипт, подаден през stdin. Пускай обучението от файл с `if __name__ == "__main__"`.
- Балансът на ниво 2 (60 мача между ботовете) не е готов: Балансираният печели около 70%, Милитаристът около 17%, Ученият около 13%. Целта е никой бот да не печели над 40%.
- На ниво 1 Ученият печели винаги. Това не е състезателно ниво, но е добре да има компромиси.

## Следващи задачи

1. Пример за клониране на поведение от данните на арената (`examples/`). Може да ползва `empire.rl.encode` и действията от `rl.py`, за да стане начален модел за PPO.
2. Баланс на ниво 2 с цел под 40% победи за всеки бот.
3. Реални данни за държавите от Евростат, Световната банка и FAO. Сега F, I, S, M са груби оценки. Това може да е задача за ученици доброволци.
