import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olcum import SUTUNLAR, abonelik_verisi  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
X, y = abonelik_verisi(seed=0, n=2000)
X_egt, X_dog, y_egt, y_dog = train_test_split(X, y, test_size=0.25,
                                              stratify=y, random_state=0)
model = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                               random_state=0, n_jobs=-1).fit(X_egt, y_egt)
print(f"Doğrulama ROC AUC: {roc_auc_score(y_dog, model.predict_proba(X_dog)[:, 1]):.3f}\n")

onem = permutation_importance(model, X_dog, y_dog, scoring="roc_auc",
                              n_repeats=10, random_state=0)
print("Permütasyon önemi (AUC düşüşü):")
for i in np.argsort(-onem.importances_mean):
    print(f"  {SUTUNLAR[i]:15s} {onem.importances_mean[i]:.3f}")

print("\nTek başına sütunun ham sıralama AUC'si (iki yönden büyüğü):")
for i, ad in enumerate(SUTUNLAR):
    auc = roc_auc_score(y_dog, X_dog[:, i])
    print(f"  {ad:15s} {max(auc, 1 - auc):.3f}")
