"""Etiket karıştırma testi hedef sızıntısını ve grup sızıntısını yakalıyor mu?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, permutation_test_score
from olcum import abonelik_verisi, musteri_verisi, skv

X, y = abonelik_verisi(0, 2000)   # iptal_anketi sütunu içeride
s, k, p = permutation_test_score(RandomForestClassifier(100, min_samples_leaf=20, random_state=0, n_jobs=-1),
                                 X, y, cv=skv(0), scoring="roc_auc", n_permutations=30, random_state=0)
print(f"Hedef sızıntısı (anket sütunu içeride): skor={s:.3f} karışık ort.={k.mean():.3f} p={p:.3f}")
X, y, g = musteri_verisi(0, 200)   # rastgele KFold, müşteriler iki tarafta
s, k, p = permutation_test_score(RandomForestClassifier(100, random_state=0, n_jobs=-1),
                                 X, y, cv=KFold(5, shuffle=True, random_state=0), n_permutations=30, random_state=0)
print(f"Grup sızıntısı (rastgele KFold)        : skor={s:.3f} karışık ort.={k.mean():.3f} p={p:.3f}")
