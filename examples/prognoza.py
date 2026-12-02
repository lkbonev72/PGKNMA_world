"""Машинно обучение: можем ли по хода 30 да познаем кой ще спечели?

Нужни са pandas и scikit-learn:  pip install pandas scikit-learn

    python examples/prognoza.py moi_danni/data/turns.csv
"""
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

path = sys.argv[1] if len(sys.argv) > 1 else "arena_out/data/turns.csv"
TURN = 30
df = pd.read_csv(path)
df = df[df.turn == TURN].copy()

features = ["countries", "population", "divisions", "food", "gold", "tech", "science",
            "research_agro", "research_industry", "research_military", "research_governance",
            "labour_food", "labour_tech", "labour_science", "labour_army", "rating"]
X = df[features].fillna(0)
y = (df.final_place == 1).astype(int)

# Делим по мачове: един мач е или само за обучение, или само за тест.
split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
train, test = next(split.split(X, y, groups=df.match))

model = RandomForestClassifier(n_estimators=200, random_state=0)
model.fit(X.iloc[train], y.iloc[train])

# За всеки тестов мач избираме империята с най-голям шанс и проверяваме дали е победителят.
t = df.iloc[test].copy()
t["p"] = model.predict_proba(X.iloc[test])[:, 1]
picked = t.loc[t.groupby("match").p.idxmax()]
hit = (picked.final_place == 1).mean()
by_rating = t.loc[t.groupby("match").rating.idxmax()]
print(f"Тестови мачове: {t.match.nunique()}")
print(f"Моделът познава победителя в {hit:.0%} от мачовете")
print(f"Само „който води по рейтинг на ход {TURN}“: {(by_rating.final_place == 1).mean():.0%}")
print(f"Случайно познаване: {1 / t.groupby('match').size().mean():.0%}\n")

print("Кое е най-важно на ход 30:")
for name, imp in sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])[:8]:
    print(f"  {name:<22}{imp:.3f}")
