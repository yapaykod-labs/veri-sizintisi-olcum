import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(7)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, size=100)

model = make_pipeline(SelectKBest(f_classif, k=20),
                      LogisticRegression(max_iter=1000))
skor = cross_val_score(model, X, y, cv=5)
print(f"Çapraz doğrulama doğruluğu: {skor.mean():.2f}")
