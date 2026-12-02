# Как групата работи и подава агент

Всяка група има собствено **частно** хранилище в GitHub. Само групата и учителят го виждат. Хранилището живее в папка `agents/<група>` вътре в това главно хранилище. Тази папка е изключена от главния git, така че двете хранилища не си пречат.

## Веднъж в началото (един човек от групата)

1. В GitHub създайте ново **Private** хранилище с име `pgknma-<група>`, например `pgknma-alpha`. Оставете го празно, без README.
2. Отидете в **Settings → Collaborators** и поканете съотборниците си и учителя (`lkbonev72`).
3. В PyCharm, в терминала на главното хранилище, пуснете:

   ```
   git clone https://github.com/<акаунт>/pgknma-alpha.git agents/alpha
   ```

4. Копирайте шаблона в новата папка. В Windows:

   ```
   copy agents\template\agent.py agents\alpha\
   ```

   В macOS и Linux:

   ```
   cp agents/template/agent.py agents/alpha/
   ```

5. В `agents/alpha/agent.py` сменете `name = "Шаблон"` с името на групата.
6. Качете първата версия:

   ```
   cd agents/alpha
   git add .
   git commit -m "Първа версия"
   git push
   cd ../..
   ```

## Всеки от групата

Клонирайте главното хранилище, а след това хранилището на групата в `agents/<група>`:

```
git clone https://github.com/<акаунт>/pgknma-alpha.git agents/alpha
```

PyCharm показва двете хранилища поотделно в **Git → Branches**. Когато правите commit, проверете, че е в правилното.

## Работа

- Тествайте от главната папка:

  ```
  python -m empire.play agents/alpha bots:balanced bots:militarist bots:scientist --open
  python -m empire.arena --agents agents/alpha bots:balanced bots:militarist --matches 50
  ```

- Взимайте промените на съотборниците: `git pull` в `agents/alpha`.
- Взимайте новите версии на играта: `git pull` в главната папка.

## Подаване

Подаването е **git таг** върху версията, която искате да играе. Арената взима точно нея, дори ако след това качите още промени.

1. Проверете агента:

   ```
   python -m empire.validate agents/alpha
   ```

2. Ако пише **ГОТОВ ЗА ПОДАВАНЕ**, поставете тага и го качете:

   ```
   cd agents/alpha
   git tag proba-1
   git push origin proba-1
   ```

3. Ако искате да подадете нова версия преди крайния срок, преместете тага:

   ```
   git tag -f proba-1
   git push -f origin proba-1
   ```

| Таг | Кога |
| --- | --- |
| `proba-1` | пробна битка 1 (края на седмица 4) |
| `proba-2` | пробна битка 2 (края на седмица 6) |
| `final` | финалният турнир (седмица 8) |

## Правила за папката

- `agent.py` е в корена на хранилището. В него има клас, наследник на `empire.Agent`.
- Помощните модули и моделите (например `model.zip`, `weights.npz`) са до `agent.py`. Зареждайте ги чрез `Path(__file__).parent / "model.zip"`.
- Цялата папка е до 50 MB.
- Агентът не ползва мрежа и не пише файлове по време на мача.
- Ако ползвате външни библиотеки (numpy, torch, stable-baselines3), напишете ги в `requirements.txt` до `agent.py` и кажете на учителя навреме.
