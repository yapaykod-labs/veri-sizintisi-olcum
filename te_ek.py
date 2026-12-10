"""Target encoding: fit_transform'u (çapraz uydurmalı) CV'den ÖNCE bütün veriye uygulamak."""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import TargetEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olcum import kategorili_veri, skv

sys.stdout.reconfigure(encoding="utf-8")
skorlar = []
for s in range(20):
    Xd, yd, _, _ = kategorili_veri(s)
    kod = TargetEncoder(cv=skv(s)).fit_transform(Xd[:, [0]], yd)
    Xk = np.column_stack([kod, Xd[:, 1:]])
    skorlar.append(cross_val_score(LogisticRegression(max_iter=1000), Xk, yd,
                                   cv=skv(s), scoring="roc_auc").mean())
print(f"fit_transform CV öncesi, ortalama ROC AUC: {np.mean(skorlar):.3f}")
