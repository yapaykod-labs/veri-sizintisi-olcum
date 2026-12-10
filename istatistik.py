"""Ham sonuçlardan şişmenin (sızıntılı CV - gerçek) standart hatasını hesaplar."""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ham = json.loads((Path(__file__).resolve().parent / "sonuclar" / "ham.json")
                 .read_text(encoding="utf-8"))
for deney in dict.fromkeys(x["deney"] for x in ham):
    r = [x for x in ham if x["deney"] == deney]
    fark = np.array([x["sizintili_cv"] - x["gercek"] for x in r])
    gercek = np.array([x["gercek"] for x in r])
    d_g = np.array([x["durust_cv"] - x["gercek"] for x in r])
    print(f"{deney:18s} şişme={fark.mean():+.3f} ± {fark.std(ddof=1)/np.sqrt(len(r)):.3f} (std. hata)"
          f"  gerçek min-maks={gercek.min():.3f}-{gercek.max():.3f}"
          f"  dürüst-gerçek={d_g.mean():+.3f} ± {d_g.std(ddof=1)/np.sqrt(len(r)):.3f}")
