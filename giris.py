import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(7)
X = rng.normal(size=(100, 5000))   # 100 satır, 5000 sütun saf gürültü
y = rng.integers(0, 2, size=100)   # etiketler yazı tura

X_secili = SelectKBest(f_classif, k=20).fit_transform(X, y)
skor = cross_val_score(LogisticRegression(max_iter=1000), X_secili, y, cv=5)
print(f"Çapraz doğrulama doğruluğu: {skor.mean():.2f}")
