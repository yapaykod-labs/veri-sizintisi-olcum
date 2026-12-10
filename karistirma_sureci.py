"""Etiketleri karıştırıp BÜTÜN süreci (dışarıdaki sütun seçimi dahil) baştan çalıştırmak."""
import sys

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(7)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, size=100)


def sizintili_surec(X, y):
    X_secili = SelectKBest(f_classif, k=20).fit_transform(X, y)
    return cross_val_score(LogisticRegression(max_iter=1000), X_secili, y, cv=5).mean()


def durust_surec(X, y):
    model = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
    return cross_val_score(model, X, y, cv=5).mean()


karistirma = np.random.default_rng(0)
for ad, surec in [("sızıntılı süreç", sizintili_surec), ("dürüst süreç   ", durust_surec)]:
    skorlar = [surec(X, karistirma.permutation(y)) for _ in range(10)]
    print(f"{ad}: karıştırılmış etiketlerle ortalama {np.mean(skorlar):.2f} "
          f"(en düşük {min(skorlar):.2f}, en yüksek {max(skorlar):.2f})")
