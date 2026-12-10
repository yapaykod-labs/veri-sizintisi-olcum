import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import permutation_test_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(7)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, size=100)

X_secili = SelectKBest(f_classif, k=20).fit_transform(X, y)   # HATA: dışarıda
skor, karisik, p = permutation_test_score(
    LogisticRegression(max_iter=1000), X_secili, y, cv=5,
    n_permutations=100, random_state=0)
print(f"Dışarıda seçim : skor={skor:.2f}  karışık ort.={karisik.mean():.2f}  p={p:.3f}")

model = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
skor, karisik, p = permutation_test_score(model, X, y, cv=5,
                                          n_permutations=100, random_state=0)
print(f"Pipeline içinde: skor={skor:.2f}  karışık ort.={karisik.mean():.2f}  p={p:.3f}")
