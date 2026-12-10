import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

rng = np.random.default_rng(3)
magaza = rng.integers(0, 200, size=(600, 1))   # 200 mağaza kodu
y = rng.integers(0, 2, size=600)                # mağazayla ilgisiz hedef

cv = StratifiedKFold(5, shuffle=True, random_state=0)
a = TargetEncoder(cv=cv).fit_transform(magaza, y)
b = TargetEncoder(cv=cv).fit(magaza, y).transform(magaza)

print("fit_transform    :", a[:5, 0].round(3))
print("fit().transform  :", b[:5, 0].round(3))
print("hedefle korelasyon, fit_transform  :", round(np.corrcoef(a[:, 0], y)[0, 1], 3))
print("hedefle korelasyon, fit().transform:", round(np.corrcoef(b[:, 0], y)[0, 1], 3))
