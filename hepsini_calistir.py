"""Bütün betikleri sırayla çalıştırır, çıktıları sonuclar/<betik>.txt dosyalarına yazar.

Toplam süre 16 çekirdekli bir masaüstü işlemcide yaklaşık 8 dakika.
olcum.py bütün çekirdekleri kullanır (n_jobs=-1) ve sonuclar/ içindeki
ham.csv, ham.json, ozet.json dosyalarının üzerine yazar.
"""
import subprocess
import sys
from pathlib import Path

KLASOR = Path(__file__).resolve().parent
BETIKLER = ["olcum", "istatistik", "ozellik_tarama", "giris", "giris_dogru",
            "te_fark", "te_ek", "te_grup", "hedef_tespit", "perm_test",
            "perm_sinir", "karistirma_sureci", "cogaltma_oran", "sablon"]

(KLASOR / "sonuclar").mkdir(exist_ok=True)
for ad in BETIKLER:
    print(f"== {ad}.py", flush=True)
    sonuc = subprocess.run([sys.executable, "-I", "-X", "utf8", str(KLASOR / f"{ad}.py")],
                           capture_output=True, text=True, encoding="utf-8",
                           cwd=KLASOR, check=True)
    (KLASOR / "sonuclar" / f"{ad}.txt").write_text(sonuc.stdout, encoding="utf-8")
    print(sonuc.stdout, end="", flush=True)
