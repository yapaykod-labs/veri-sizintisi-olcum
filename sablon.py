import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit,
                                     StratifiedGroupKFold, cross_validate)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder


def ornek_veri(n_musteri=800, tohum=0):
    rng = np.random.default_rng(tohum)
    musteri = np.repeat(np.arange(n_musteri), 3)          # her müşteriden 3 ay
    egilim = rng.normal(size=n_musteri)                   # müşterinin gizli eğilimi
    ayrildi = (egilim + rng.normal(scale=1.0, size=n_musteri) > 0.8).astype(int)
    il = rng.integers(1, 82, n_musteri)[musteri]
    paket = rng.choice(["temel", "standart", "aile"], n_musteri)[musteri]
    saat = rng.gamma(2.0, 6.0, len(musteri)) - 4 * egilim[musteri]
    saat[rng.random(len(musteri)) < 0.1] = np.nan          # %10 eksik
    destek = rng.poisson(np.exp(0.3 * egilim[musteri]))
    return pd.DataFrame({"musteri_id": musteri, "il_kodu": il, "paket": paket,
                         "aylik_saat": saat, "destek_talebi": destek,
                         "ayrildi": ayrildi[musteri]})


df = ornek_veri()
X = df.drop(columns=["ayrildi", "musteri_id"])
y = df["ayrildi"]
gruplar = df["musteri_id"]

# 1) Son test setini müşteri bazında en başta ayır ve kenara koy
bolucu = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
egt_idx, test_idx = next(bolucu.split(X, y, groups=gruplar))
X_egt, y_egt, g_egt = X.iloc[egt_idx], y.iloc[egt_idx], gruplar.iloc[egt_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
if set(g_egt) & set(gruplar.iloc[test_idx]):
    raise ValueError("aynı müşteri hem eğitimde hem testte")

# 2) Veriden bir şey öğrenen her adım Pipeline'ın içinde
on_isleme = ColumnTransformer([
    ("sayisal", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
     ["aylik_saat", "destek_talebi"]),
    ("paket", OneHotEncoder(handle_unknown="ignore"), ["paket"]),
    # iç çapraz uydurma da müşteri bazında olsun
    ("il", TargetEncoder(cv=GroupKFold(n_splits=5)), ["il_kodu"]),
])
model = Pipeline([("on_isleme", on_isleme),
                  ("siniflandirici", LogisticRegression(max_iter=1000))])

# 3) Model seçimi: aynı müşteri iki kata bölünmesin. groups bilgisinin
#    TargetEncoder'ın iç bölücüsüne kadar iletilmesi için metadata routing
#    yalnızca bu blokta açık.
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
with config_context(enable_metadata_routing=True):
    sonuc = cross_validate(model, X_egt, y_egt, cv=cv, scoring="roc_auc",
                           params={"groups": g_egt})
    model.fit(X_egt, y_egt, groups=g_egt)
print(f"Doğrulama katları AUC: {sonuc['test_score'].mean():.3f} "
      f"(± {sonuc['test_score'].std():.3f})  [müşteri-ay satırları üzerinde]")

# 4) Son test setine yalnızca bir kez bak
print(f"Son test AUC         : {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.3f}")
