"""Çoğaltma deneyinde iki etkiyi ayır: (a) kopya satırın iki tarafa düşmesi, (b) doğrulama katının
sınıf oranının %10'dan %50'ye çıkması (F1 sınıf oranına duyarlıdır)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from sklearn.metrics import f1_score
from olcum import cogalt, skv, make_classification, RandomForestClassifier

dengeli = []
for seed in range(20):
    X, y = make_classification(n_samples=6000, n_features=20, n_informative=4, weights=[0.9],
                               flip_y=0.05, class_sep=0.7, random_state=seed)
    Xd, yd = X[:1000], y[:1000]
    rng = np.random.default_rng(seed)
    a = []
    # (b) yalnızca oran etkisi: dürüst eğitim, doğrulama katı ağırlıkla %50/%50 yapılır (kopya yok)
    for egt, dog in skv(seed).split(Xd, yd):
        Xe, ye = cogalt(Xd[egt], yd[egt], rng)
        m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xe, ye)
        yv = yd[dog]; w = np.where(yv == 1, (yv == 0).sum() / max((yv == 1).sum(), 1), 1.0)
        a.append(f1_score(yv, m.predict(Xd[dog]), sample_weight=w))
    dengeli.append(np.mean(a))
print(f"Dürüst eğitim, doğrulama %50/%50'ye ağırlıklı F1  : {np.mean(dengeli):.3f}")
