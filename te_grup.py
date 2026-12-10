"""Şablondaki TargetEncoder'ın iç çapraz uydurması müşteri gruplarını görmüyor.
Etiket ve kategori müşteri düzeyinde sabitken bunun etkisi ne? (scikit-learn >= 1.9)"""
import sys
import numpy as np, sklearn
sys.stdout.reconfigure(encoding="utf-8")
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

def veri(n_mus, tohum):
    rng = np.random.default_rng(tohum)
    mus = np.repeat(np.arange(n_mus), 3)
    z = rng.normal(size=n_mus)                          # müşteri eğilimi
    etiket = (z + rng.normal(scale=1.5, size=n_mus) > 0.8).astype(int)[mus]
    x = z[mus] + rng.normal(scale=1.0, size=len(mus))   # zayıf ama gerçek özellik
    kod = rng.integers(0, 400, n_mus)[mus]              # hedefle ilgisiz, 400 kategori, iki kümede aynı evren
    return np.column_stack([kod, x]), etiket, mus

def model(ic_cv):
    ct = ColumnTransformer([("te", TargetEncoder(cv=ic_cv), [0])], remainder="passthrough")
    return Pipeline([("ct", ct), ("lr", LogisticRegression())])

sonuc = {"satir": [], "grup": []}
for t in range(20):
    X, y, g = veri(800, t); Xt, yt, _ = veri(3000, t + 999)
    dis = StratifiedGroupKFold(5, shuffle=True, random_state=t)
    m = model(StratifiedKFold(5, shuffle=True, random_state=t))
    cvs = cross_val_score(m, X, y, groups=g, cv=dis, scoring="roc_auc").mean()
    sonuc["satir"].append((cvs, roc_auc_score(yt, m.fit(X, y).predict_proba(Xt)[:, 1])))
    with sklearn.config_context(enable_metadata_routing=True):
        m = model(GroupKFold(5))
        cvs = cross_val_score(m, X, y, cv=dis, scoring="roc_auc", params={"groups": g}).mean()
        sonuc["grup"].append((cvs, roc_auc_score(yt, m.fit(X, y, groups=g).predict_proba(Xt)[:, 1])))
for ad, r in sonuc.items():
    r = np.array(r); print(f"iç çapraz uydurma={ad:5s}  grup-CV AUC={r[:,0].mean():.3f}  yeni müşteri test AUC={r[:,1].mean():.3f}")
