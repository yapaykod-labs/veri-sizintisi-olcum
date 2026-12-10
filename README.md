# Veri sızıntısı ölçümü (scikit-learn)

Makine öğrenmesinde dokuz farklı veri sızıntısını (data leakage) aynı ölçüm düzeneğinde, her birini 20 farklı rastgele veri setiyle ölçtük: hatalı kurgunun çapraz doğrulama skoru, aynı verinin doğru kurguyla (Pipeline / doğru bölücü) skoru ve modelin hiç görmediği ayrı bir test setindeki gerçek skoru yan yana. Ayrıca özellik seçimi sızıntısının sütun sayısıyla nasıl büyüdüğünü, `TargetEncoder`'ın `fit_transform` ile `fit().transform` farkını ve etiket karıştırma testinin neyi yakalayıp neyi yakalamadığını denedik. Ölçümlerin anlatımı ve yorumları YapayKod'daki makalede:
Makale: https://yapaykod.com/t/81

**Bütün veri sentetiktir.** Her deney kendi veri üreticisiyle, sabit tohumlarla üretilir; gerçek bir şirkete, müşteriye ya da kişiye ait veri yoktur. Abonelik/müşteri kaybı senaryosu ve sütun adları (`iptal_anketi`, `il_kodu` gibi) kurgudur.

## Sonuçlar

Ortam: AMD Ryzen 9 7950X, Windows 11, Python 3.12.10, scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1.

Her satır 20 tohumun ortalaması. Şişme = sızıntılı CV − gerçek skor, yani raporlanacak sayı ile canlıdakinin farkı; ± değeri 20 tohum üzerinden standart hata (`sonuclar/istatistik.txt`). Bu fark sızıntının saf etkisinden biraz geniştir: CV modelleri verinin 4/5'iyle eğitilir, gerçek skordaki model tamamıyla; hedef sızıntısı satırında gerçek skor sütunsuz eğitilen modele aittir. Sızıntının tek başına etkisi için aynı veride, aynı katlarla ölçülen sızıntılı ve dürüst CV sütunlarını karşılaştır.

| Sızıntı | Metrik | Sızıntılı CV | Dürüst CV | Gerçek | Şişme |
|---|---|---|---|---|---|
| Ölçekleme bölmeden önce (kNN, 300 satır) | doğruluk | 0.733 | 0.732 | 0.738 | -0.005 ± 0.007 |
| Eksik değer doldurma bölmeden önce (%30 boş) | doğruluk | 0.692 | 0.691 | 0.690 | +0.002 ± 0.006 |
| Özellik seçimi bölmeden önce (100 satır, 1000 gürültü sütunu) | doğruluk | 0.814 | 0.500 | 0.502 | +0.311 ± 0.008 |
| Azınlık sınıfını bölmeden önce çoğaltmak (%10 pozitif) | F1 | 0.992 | 0.337 | 0.371 | +0.621 ± 0.035 |
| Aynı müşterinin satırları iki tarafta (KFold vs GroupKFold) | doğruluk | 0.879 | 0.594 | 0.589 | +0.290 ± 0.007 |
| Zaman sırasını karıştırmak (KFold vs TimeSeriesSplit) | doğruluk | 0.960 | 0.699 | 0.628 | +0.332 ± 0.053 |
| Sonuçtan sonra oluşan sütun (`iptal_anketi`) | ROC AUC | 0.966 | 0.715 | 0.713 | +0.253 ± 0.002 |
| Target encoding bölmeden önce (300 kategorili gürültü sütunu) | ROC AUC | 0.875 | 0.761 | 0.761 | +0.114 ± 0.013 |
| `GridSearchCV.best_score_` raporlamak (dürüst = iç içe CV) | doğruluk | 0.626 | 0.598 | 0.566 | +0.060 ± 0.011 |

Ek sayılar:

- Hedef sızıntısı: anket sütunuyla eğitilen model, canlıdaki gibi sütun herkes için 0 iken 0.700 ROC AUC aldı (sütunsuz eğitilen model 0.713); raporlanan 0.966 ile arası 0.266.
- Çoğaltma: sızıntılı kolda doğrulama katları da %50 pozitif. Dürüst modelin doğrulama katları %50/%50'ye ağırlıklandırılınca F1 0.337'den yalnızca 0.353'e çıkıyor (`cogaltma_oran.py`); farkın neredeyse tamamı kopya satırlardan.
- `TargetEncoder`'ın iç çapraz uydurması satır bazlı bırakılınca (etiket müşteri düzeyinde, kategori evreni iki kümede aynı) yeni müşterilerde AUC 0.584; `GroupKFold` + metadata routing ile 0.684 (`te_grup.py`).
- Target encoding: eğitimde `fit().transform` (çapraz uydurmasız) kullanılınca ayrı testte 0.654; `fit_transform` CV'den önce bütün veriye uygulanınca CV skoru 0.762 (`sonuclar/te_ek.txt`).
- Zaman deneyinde gerçek skor tohuma göre 0.112 ile 1.000 arasında değişiyor; `TimeSeriesSplit` ile gerçek arasındaki +0.070 fark (± 0.061) anlamlı değil.
- İç içe CV gerçek skorun 0.032 ± 0.011 üstünde kaldı (20 tohumun 14'ünde).

### Sütun sayısı taraması (`ozellik_tarama.py`, 100 satır, k=20, 20 tohum)

| Sütun | Sızıntılı CV | Pipeline CV |
|---|---|---|
| 20 | 0.524 | 0.524 |
| 50 | 0.628 | 0.511 |
| 100 | 0.699 | 0.537 |
| 500 | 0.794 | 0.496 |
| 1000 | 0.817 | 0.519 |
| 5000 | 0.872 | 0.499 |
| 10000 | 0.891 | 0.520 |

`olcum.py`'deki aynı ayar (1000 sütun) 0.814 veriyor; iki betik rastgele sayıları farklı sırayla ürettiği için tohumlar aynı veriye denk gelmiyor.

### Etiket karıştırma testi (`permutation_test_score`)

| Durum | Skor | Karışık etiket ort. | p |
|---|---|---|---|
| Özellik seçimi Pipeline dışında (`perm_test.py`) | 0.85 | 0.52 | 0.010 |
| Özellik seçimi Pipeline içinde | 0.54 | 0.52 | 0.396 |
| Hedef sızıntısı, anket sütunu içeride (`perm_sinir.py`) | 0.968 | 0.495 | 0.032 |
| Grup sızıntısı, rastgele KFold | 0.866 | 0.505 | 0.032 |

Küçük p değeri yalnızca özelliklerle etiket arasında bir bağ olduğunu söyler; bağın sızıntıdan mı gerçek ilişkiden mi geldiğini ayırmaz. Sızıntıyı aramak için dışarıdaki adımlar dahil bütün süreci karıştırılmış etiketle baştan çalıştırmak gerekiyor (`karistirma_sureci.py`): sızıntılı süreç karıştırılmış etiketlerle ortalama 0.89 (0.86–0.92), dürüst süreç 0.49 (0.43–0.55).

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `olcum.py` | Dokuz deneyin veri üreticileri ve ölçümü; `sonuclar/ham.csv`, `ham.json`, `ozet.json` yazar. Tek deney için: `python olcum.py 3_ozellik_secimi` |
| `istatistik.py` | Ham sonuçlardan şişmenin standart hatası ve tohumlar arası aralık |
| `ozellik_tarama.py` | Özellik seçimi sızıntısında sütun sayısı taraması |
| `giris.py`, `giris_dogru.py` | Saf gürültüde %85 doğruluk çıkaran hatalı kod ve düzeltilmiş hâli |
| `te_fark.py` | `TargetEncoder.fit_transform` ile `fit().transform` farkı (scikit-learn ≥ 1.9) |
| `te_ek.py` | `fit_transform`'u CV'den önce bütün veriye uygulamak |
| `te_grup.py` | `TargetEncoder`'ın iç çapraz uydurmasında satır bazlı ve grup bazlı bölme farkı (metadata routing) |
| `cogaltma_oran.py` | Çoğaltma deneyinde doğrulama sınıf oranının F1'e katkısı |
| `karistirma_sureci.py` | Etiketleri karıştırıp bütün süreci baştan çalıştırmak |
| `hedef_tespit.py` | Permütasyon önemi ve tek sütunlu AUC ile hedef sızıntısını bulmak |
| `perm_test.py`, `perm_sinir.py` | `permutation_test_score`'un yakaladığı ve yakalamadığı durumlar |
| `sablon.py` | Müşteri bazında bölme, Pipeline + ColumnTransformer + grup bilen TargetEncoder ile eksiksiz örnek |
| `hepsini_calistir.py` | Hepsini sırayla çalıştırır, çıktıları `sonuclar/<betik>.txt` dosyalarına yazar |

## Çalıştırma

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python hepsini_calistir.py
```

Toplam süre 16 çekirdekli bir masaüstü işlemcide yaklaşık 8 dakika; `olcum.py` rastgele orman deneylerinde bütün çekirdekleri kullanır (`n_jobs=-1`) ve `sonuclar/` içindeki dosyaların üzerine yazar. Başka bir dosyaya dokunmaz, ağa bağlanmaz.

`sonuclar/` klasöründeki dosyalar bu klasörden yaptığımız tekrar çalıştırmanın çıktılarıdır; `ham.json` ilk ölçümle bayt bayt aynı çıktı. Farklı bir NumPy/scikit-learn sürümünde rastgele sayı üretimi ya da algoritma ayrıntıları değişirse son hanelerde fark görebilirsin. `te_fark.py`, `te_grup.py`, `sablon.py` ve `olcum.py` içindeki `TargetEncoder(cv=<bölücü>)` kullanımı scikit-learn 1.9 veya üstünü gerektirir.

## Sınırlar

- Veriler hayali ve her sızıntıyı görünür kılacak şekilde tasarlanmış. Gerçek projelerde şişme miktarı veri boyutuna, modele ve sütunların yapısına göre çok değişir; buradaki sayılar türlerin birbirine göre büyüklüğünü gösterir, "her projede şu kadar" demez.
- Tek makine, her deneyde tek model türü, 20 tohum. Bazı satırlarda (özellikle zaman ve çoğaltma) tohumlar arası oynama büyük.
- "Gerçek" skor, modelin bütün geliştirme verisiyle eğitilip ayrı test setinde ölçülmesidir; CV skorları ise 5 katın 4'üyle eğitilen modellerden gelir. Bu, gerçek skoru biraz yukarı çeker.
- Çoğaltma deneyi rastgele kopyalama kullanır; SMOTE gibi sentetik örnek üreten yöntemler ölçülmedi.

## Lisans

MIT. Bkz. `LICENSE`.
