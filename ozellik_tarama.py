"""Özellik seçimi sızıntısı: sütun sayısı arttıkça şişme nasıl büyüyor?

Veri saf gürültü: 100 satır, p sütun, etiket rastgele. Doğru cevap %50.
"""
import sys

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

sys.stdout.reconfigure(encoding="utf-8")
print(f"{'sütun':>6} {'sızıntılı CV':>13} {'Pipeline CV':>12}")
for p in [20, 50, 100, 500, 1000, 5000, 10000]:
    sizan, durust = [], []
    for tohum in range(20):
        rng = np.random.default_rng(tohum)
        X = rng.normal(size=(100, p))
        y = rng.integers(0, 2, size=100)
        cv = StratifiedKFold(5, shuffle=True, random_state=tohum)
        k = min(20, p)
        Xsec = SelectKBest(f_classif, k=k).fit_transform(X, y)
        sizan.append(cross_val_score(LogisticRegression(max_iter=1000), Xsec, y,
                                     cv=cv).mean())
        boru = make_pipeline(SelectKBest(f_classif, k=k),
                             LogisticRegression(max_iter=1000))
        durust.append(cross_val_score(boru, X, y, cv=cv).mean())
    print(f"{p:>6} {np.mean(sizan):>13.3f} {np.mean(durust):>12.3f}")
