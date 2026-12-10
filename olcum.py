"""Veri sızıntısı ölçümü: dokuz sızıntı türü, her biri 20 tohumla.

Her deneyde üç sayı var:
  sizintili_cv : hatalı kurguyla hesaplanan çapraz doğrulama skoru
  durust_cv    : aynı verinin doğru kurguyla (Pipeline / doğru bölme) skoru
  gercek       : modelin hiç görmediği, ayrı üretilmiş test setindeki skoru
Bütün veri sentetiktir, tohumla üretilir.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold,
                                     StratifiedKFold, TimeSeriesSplit,
                                     cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.svm import SVC

TOHUMLAR = range(20)
CIKTI = Path(__file__).parent / "sonuclar"


def skv(seed):
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


# 1) Ölçekleme bölmeden önce -------------------------------------------------
def olcekli_veri(seed, n_dev=300, n_test=2000):
    X, y = make_classification(n_samples=n_dev + n_test, n_features=20,
                               n_informative=5, n_redundant=0,
                               class_sep=0.8, random_state=seed)
    rng = np.random.default_rng(seed)
    X = X * 10 ** rng.uniform(-2, 3, size=X.shape[1])  # sütun ölçekleri çok farklı
    return X[:n_dev], y[:n_dev], X[n_dev:], y[n_dev:]


def d1_olcekleme(seed):
    Xd, yd, Xt, yt = olcekli_veri(seed)
    knn = KNeighborsClassifier(n_neighbors=15)
    Xs = StandardScaler().fit_transform(Xd)  # HATA: bütün geliştirme verisiyle
    sizintili = cross_val_score(knn, Xs, yd, cv=skv(seed)).mean()
    boru = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
    durust = cross_val_score(boru, Xd, yd, cv=skv(seed)).mean()
    gercek = boru.fit(Xd, yd).score(Xt, yt)
    return sizintili, durust, gercek


# 2) Eksik değer doldurma bölmeden önce --------------------------------------
def d2_doldurma(seed):
    Xd, yd, Xt, yt = olcekli_veri(seed)
    rng = np.random.default_rng(seed + 1000)
    Xd = Xd.copy(); Xt = Xt.copy()
    Xd[rng.random(Xd.shape) < 0.3] = np.nan
    Xt[rng.random(Xt.shape) < 0.3] = np.nan
    on = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler())
    Xh = on.fit_transform(Xd)  # HATA
    sizintili = cross_val_score(LogisticRegression(max_iter=1000), Xh, yd,
                                cv=skv(seed)).mean()
    boru = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                         LogisticRegression(max_iter=1000))
    durust = cross_val_score(boru, Xd, yd, cv=skv(seed)).mean()
    gercek = boru.fit(Xd, yd).score(Xt, yt)
    return sizintili, durust, gercek


# 3) Özellik seçimi bölmeden önce (saf gürültü) -----------------------------
def d3_ozellik_secimi(seed, p=1000, n_dev=100, n_test=1000):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_dev + n_test, p))
    y = rng.integers(0, 2, size=n_dev + n_test)  # X ile hiçbir ilişkisi yok
    Xd, yd, Xt, yt = X[:n_dev], y[:n_dev], X[n_dev:], y[n_dev:]
    secici = SelectKBest(f_classif, k=20)
    Xsec = secici.fit_transform(Xd, yd)  # HATA: etiketlere bakarak seçti
    sizintili = cross_val_score(LogisticRegression(max_iter=1000), Xsec, yd,
                                cv=skv(seed)).mean()
    boru = make_pipeline(SelectKBest(f_classif, k=20),
                         LogisticRegression(max_iter=1000))
    durust = cross_val_score(boru, Xd, yd, cv=skv(seed)).mean()
    gercek = boru.fit(Xd, yd).score(Xt, yt)
    return sizintili, durust, gercek


# 4) Azınlık sınıfını çoğaltmak bölmeden önce --------------------------------
def cogalt(X, y, rng):
    """Yalnızca 0/1 etiketli, 1'in azınlık olduğu veri için: 1'leri rastgele kopyalar."""
    if set(np.unique(y)) != {0, 1} or (y == 1).sum() >= (y == 0).sum():
        raise ValueError("cogalt: iki sınıflı ve 1'in azınlık olduğu etiket bekleniyor")
    az = np.flatnonzero(y == 1)
    cok = np.flatnonzero(y == 0)
    ek = rng.choice(az, size=len(cok) - len(az), replace=True)
    sira = np.concatenate([cok, az, ek])
    return X[sira], y[sira]


def d4_cogaltma(seed, n_dev=1000, n_test=5000):
    X, y = make_classification(n_samples=n_dev + n_test, n_features=20,
                               n_informative=4, weights=[0.9], flip_y=0.05,
                               class_sep=0.7, random_state=seed)
    Xd, yd, Xt, yt = X[:n_dev], y[:n_dev], X[n_dev:], y[n_dev:]
    rng = np.random.default_rng(seed)

    def model():
        return RandomForestClassifier(n_estimators=200, random_state=seed,
                                      n_jobs=-1)

    Xc, yc = cogalt(Xd, yd, rng)  # HATA: kopyalar her iki tarafa da düşecek
    sizintili = cross_val_score(model(), Xc, yc, cv=skv(seed),
                                scoring="f1").mean()
    skorlar = []
    for egt, dog in skv(seed).split(Xd, yd):
        Xe, ye = cogalt(Xd[egt], yd[egt], rng)  # yalnızca eğitim katında
        m = model().fit(Xe, ye)
        skorlar.append(f1_score(yd[dog], m.predict(Xd[dog])))
    durust = float(np.mean(skorlar))
    Xe, ye = cogalt(Xd, yd, rng)
    gercek = f1_score(yt, model().fit(Xe, ye).predict(Xt))
    return sizintili, durust, gercek


# 5) Aynı müşterinin satırları iki tarafa dağılınca -------------------------
def musteri_verisi(seed, n_musteri, satir=5, kayma=0):
    rng = np.random.default_rng(seed + kayma)
    # gerçek ilişki her iki kümede aynı, ama müşterilerden ayrı bir rastgele akıştan
    w = np.random.default_rng(seed + 100_000).normal(size=10)
    c = rng.normal(size=(n_musteri, 10))
    etiket = (c @ w + rng.normal(scale=6.0, size=n_musteri) > 0).astype(int)
    X = np.repeat(c, satir, axis=0) + rng.normal(scale=0.3,
                                                  size=(n_musteri * satir, 10))
    y = np.repeat(etiket, satir)
    grup = np.repeat(np.arange(n_musteri), satir)
    return X, y, grup


def d5_grup(seed):
    Xd, yd, gd = musteri_verisi(seed, 200)
    Xt, yt, _ = musteri_verisi(seed, 1000, kayma=5000)  # yeni müşteriler
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    sizintili = cross_val_score(rf, Xd, yd,
                                cv=KFold(5, shuffle=True, random_state=seed)).mean()
    durust = cross_val_score(rf, Xd, yd, groups=gd,
                             cv=GroupKFold(n_splits=5)).mean()
    gercek = rf.fit(Xd, yd).score(Xt, yt)
    return sizintili, durust, gercek


# 6) Zaman sırasını karıştırmak ---------------------------------------------
def ar1(rng, n, phi=0.995):
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = phi * z[t - 1] + rng.normal()
    return z


def d6_zaman(seed, n_dev=1500, n_test=500):
    rng = np.random.default_rng(seed)
    n = n_dev + n_test
    talep = ar1(rng, n)
    y = (talep > 0).astype(int)  # günün talebi yüksek mi
    # özellikler: gün numarası ve hedefle ilgisiz, yavaş değişen 5 seri
    X = np.column_stack([np.arange(n)] + [ar1(rng, n) for _ in range(5)])
    Xd, yd, Xt, yt = X[:n_dev], y[:n_dev], X[n_dev:], y[n_dev:]
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    sizintili = cross_val_score(rf, Xd, yd,
                                cv=KFold(5, shuffle=True, random_state=seed)).mean()
    durust = cross_val_score(rf, Xd, yd, cv=TimeSeriesSplit(n_splits=5)).mean()
    gercek = rf.fit(Xd, yd).score(Xt, yt)  # gelecekteki 500 gün
    return sizintili, durust, gercek


# 7) Hedef sızıntısı: sonuçtan sonra oluşan sütun ---------------------------
SUTUNLAR = ["abonelik_ay", "aylik_saat", "destek_talebi", "geciken_odeme",
            "paket", "iptal_anketi"]


def abonelik_verisi(seed, n, kayma=0):
    rng = np.random.default_rng(seed + kayma)
    ay = rng.integers(1, 61, n)
    saat = rng.gamma(2.0, 6.0, n)
    destek = rng.poisson(1.0, n)
    geciken = rng.binomial(1, 0.15, n)
    paket = rng.integers(0, 3, n)
    logit = (0.6 - 0.035 * ay - 0.06 * saat + 0.35 * destek + 0.9 * geciken
             - 0.25 * paket)
    ayrildi = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    # iptal anketi ancak müşteri ayrılma sürecine girince dolduruluyor
    anket = np.where(ayrildi == 1, rng.random(n) < 0.9, rng.random(n) < 0.02)
    X = np.column_stack([ay, saat, destek, geciken, paket, anket.astype(int)])
    return X.astype(float), ayrildi


def d7_hedef(seed):
    Xd, yd = abonelik_verisi(seed, 2000)
    Xt, yt = abonelik_verisi(seed, 5000, kayma=7000)
    Xt_canli = Xt.copy()
    Xt_canli[:, 5] = 0  # tahmin anında henüz kimse anketi doldurmadı

    def model():
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                      random_state=seed, n_jobs=-1)

    sizintili = cross_val_score(model(), Xd, yd, cv=skv(seed),
                                scoring="roc_auc").mean()
    durust = cross_val_score(model(), Xd[:, :5], yd, cv=skv(seed),
                             scoring="roc_auc").mean()
    m_sizan = model().fit(Xd, yd)
    m_durust = model().fit(Xd[:, :5], yd)
    gercek = roc_auc_score(yt, m_durust.predict_proba(Xt[:, :5])[:, 1])
    sizan_canli = roc_auc_score(yt, m_sizan.predict_proba(Xt_canli)[:, 1])
    return sizintili, durust, gercek, sizan_canli


# 8) Target encoding bölmeden önce ------------------------------------------
def kategorili_veri(seed, n_dev=1000, n_test=5000, n_kat=300):
    X, y = make_classification(n_samples=n_dev + n_test, n_features=5,
                               n_informative=3, n_redundant=0, flip_y=0.1,
                               class_sep=0.6, random_state=seed)
    rng = np.random.default_rng(seed)
    kat = rng.integers(0, n_kat, n_dev + n_test)  # hedefle ilgisi yok
    X = np.column_stack([kat, X])
    return X[:n_dev], y[:n_dev], X[n_dev:], y[n_dev:]


def te_boru(seed):
    ct = ColumnTransformer([("te", TargetEncoder(cv=skv(seed)), [0])],
                           remainder="passthrough")
    return make_pipeline(ct, LogisticRegression(max_iter=1000))


def d8_target_encoding(seed):
    Xd, yd, Xt, yt = kategorili_veri(seed)
    te = TargetEncoder(cv=skv(seed)).fit(Xd[:, [0]], yd)
    Xk = np.column_stack([te.transform(Xd[:, [0]]), Xd[:, 1:]])  # HATA
    sizintili = cross_val_score(LogisticRegression(max_iter=1000), Xk, yd,
                                cv=skv(seed), scoring="roc_auc").mean()
    boru = te_boru(seed)
    durust = cross_val_score(boru, Xd, yd, cv=skv(seed),
                             scoring="roc_auc").mean()
    gercek = roc_auc_score(yt, boru.fit(Xd, yd).predict_proba(Xt)[:, 1])
    # ek: eğitimde fit().transform kullanılırsa (çapraz uydurma yok)
    te2 = TargetEncoder(cv=skv(seed)).fit(Xd[:, [0]], yd)
    lr = LogisticRegression(max_iter=1000).fit(
        np.column_stack([te2.transform(Xd[:, [0]]), Xd[:, 1:]]), yd)
    ham = roc_auc_score(yt, lr.predict_proba(
        np.column_stack([te2.transform(Xt[:, [0]]), Xt[:, 1:]]))[:, 1])
    return sizintili, durust, gercek, ham


# 9) Hiperparametreyi aynı CV ile seçip aynı skoru raporlamak ---------------
def d9_hiperparametre(seed, n_dev=120, n_test=3000):
    X, y = make_classification(n_samples=n_dev + n_test, n_features=30,
                               n_informative=3, n_redundant=0, flip_y=0.2,
                               class_sep=0.5, random_state=seed)
    Xd, yd, Xt, yt = X[:n_dev], y[:n_dev], X[n_dev:], y[n_dev:]
    izgara = {"svc__C": np.logspace(-2, 3, 6), "svc__gamma": np.logspace(-4, 1, 6)}
    boru = make_pipeline(StandardScaler(), SVC())
    ara = GridSearchCV(boru, izgara, cv=skv(seed)).fit(Xd, yd)
    sizintili = ara.best_score_  # HATA: seçimi yapan skorun kendisi
    dis = StratifiedKFold(5, shuffle=True, random_state=seed + 1)
    durust = cross_val_score(GridSearchCV(boru, izgara, cv=skv(seed)), Xd, yd,
                             cv=dis).mean()
    gercek = ara.score(Xt, yt)
    return sizintili, durust, gercek


DENEYLER = [
    ("1_olcekleme", "Ölçekleme bölmeden önce", "doğruluk", d1_olcekleme),
    ("2_doldurma", "Eksik değer doldurma bölmeden önce", "doğruluk", d2_doldurma),
    ("3_ozellik_secimi", "Özellik seçimi bölmeden önce (p=1000, n=100)",
     "doğruluk", d3_ozellik_secimi),
    ("4_cogaltma", "Azınlık sınıfını bölmeden önce çoğaltmak", "F1", d4_cogaltma),
    ("5_grup", "Aynı müşterinin satırları iki tarafta", "doğruluk", d5_grup),
    ("6_zaman", "Zaman sırasını karıştırmak", "doğruluk", d6_zaman),
    ("7_hedef", "Sonuçtan sonra oluşan sütun", "ROC AUC", d7_hedef),
    ("8_target_encoding", "Target encoding bölmeden önce", "ROC AUC",
     d8_target_encoding),
    ("9_hiperparametre", "best_score_ değerini raporlamak", "doğruluk",
     d9_hiperparametre),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    secim = sys.argv[1:]  # istenirse yalnızca bazı deneyler
    CIKTI.mkdir(exist_ok=True)
    ham, ozet = [], []
    for kod, ad, metrik, fn in DENEYLER:
        if secim and kod not in secim:
            continue
        t0 = time.perf_counter()
        satirlar = []
        for s in TOHUMLAR:
            r = fn(s)
            kayit = {"deney": kod, "tohum": s, "metrik": metrik,
                     "sizintili_cv": round(float(r[0]), 4),
                     "durust_cv": round(float(r[1]), 4),
                     "gercek": round(float(r[2]), 4)}
            if len(r) > 3:
                kayit["ek"] = round(float(r[3]), 4)
            satirlar.append(kayit)
        ham += satirlar
        ort = {k: float(np.mean([x[k] for x in satirlar]))
               for k in ("sizintili_cv", "durust_cv", "gercek")}
        sd = {k: float(np.std([x[k] for x in satirlar]))
              for k in ("sizintili_cv", "durust_cv", "gercek")}
        o = {"deney": kod, "ad": ad, "metrik": metrik,
             **{k: round(v, 3) for k, v in ort.items()},
             **{k + "_std": round(v, 3) for k, v in sd.items()},
             "sisme": round(ort["sizintili_cv"] - ort["gercek"], 3),
             "sure_sn": round(time.perf_counter() - t0, 1)}
        if "ek" in satirlar[0]:
            o["ek"] = round(float(np.mean([x["ek"] for x in satirlar])), 3)
        ozet.append(o)
        print(f"{ad:48s} {metrik:9s} sızıntılı={o['sizintili_cv']:.3f}"
              f" dürüst={o['durust_cv']:.3f} gerçek={o['gercek']:.3f}"
              f" şişme={o['sisme']:+.3f}" + (f" ek={o['ek']:.3f}" if "ek" in o else "")
              + f"  ({o['sure_sn']} sn)", flush=True)
    ek = "_" + "_".join(secim) if secim else ""
    with open(CIKTI / f"ham{ek}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["deney", "tohum", "metrik", "sizintili_cv",
                                          "durust_cv", "gercek", "ek"])
        w.writeheader(); w.writerows(ham)
    (CIKTI / f"ham{ek}.json").write_text(json.dumps(ham, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    (CIKTI / f"ozet{ek}.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(f"scikit-learn {sklearn.__version__}, numpy {np.__version__}")


if __name__ == "__main__":
    main()
