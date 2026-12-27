# DataPulse HMDA — Konut Kredisi Ret ve Faiz Tahmini (Georgia 2024)

FET445 Veri Madenciliği dönem projesi. **Ekip:** Muhammet Ay (23040301137), Ram İsmail (24040301052).

Veri: ABD HMDA (Home Mortgage Disclosure Act) 2024, Georgia eyaleti, 328.869 başvuru × 99 sütun. Kapsam ve sızıntı temizliğinden sonra 241.551 başvuru kaldı.

| Görev | Hedef | Birincil ölçüt | En iyi model | ÇD | Test |
|---|---|---|---|---|---|
| Sınıflandırma | `denied` (ret, %23,7) | PR-AUC | HistGradientBoosting | 0,829 ± 0,003 | 0,831 |
| Regresyon | `interest_rate` (kullandırılan 1. derece ipotekler) | MAE | Rastgele orman | 0,435 ± 0,002 | 0,432 |

## Video sunumu

- YouTube (liste dışı): https://youtu.be/uR9KitJyitk
- Depodaki kopya: [`video/MuhammetAy_23040301137_DataPulse_FET445_Presentation.mp4`](video/MuhammetAy_23040301137_DataPulse_FET445_Presentation.mp4) (GitHub'da açılıp "View raw" ile indirilebilir)
- PowerPoint sunumu: [`video/MuhammetAy_23040301137_DataPulse_FET445_Presentation.pptx`](video/MuhammetAy_23040301137_DataPulse_FET445_Presentation.pptx)

## Notebook'lar (`notebooks/`)

| # | Konu | Yazan |
|---|---|---|
| 1 | Veri indirme ve resmî sayılarla doğrulama | Muhammet |
| 2 | Veri sözlüğü, sızıntı denetimi, kapsam, sabit train/test bölmesi | Muhammet |
| 3 | Keşifsel veri analizi (EDA) | Ram |
| 4 | Ret modeli: kukla, lojistik regresyon, k-NN, rastgele orman, HGB; L1 öznitelik seçimi; eşik seçimi | Muhammet |
| 5 | Karar ağacı, naive Bayes, Bagging, AdaBoost; faiz regresyonu; karşılıklı bilgi seçimi | Ram |
| 6 | Ekip tablosu, adalet analizi, banka gruplu ÇD, permütasyon önemi, hata analizi, ablasyon | Muhammet |

Her notebook'un `.py` sürümü `notebooks/py/` klasöründedir.

## Ortak kod (`src/`)

- `columns.py`: Her sütunun rolü (girdi, hedef, sızıntı, ablasyon, korunan).
- `preprocess.py`: Ortak ön işleme (`build_preprocessor`, `get_xy`).
- `protocol.py`: Ortak değerlendirme protokolü (5 katlı tabakalı ÇD, `random_state=42`, ölçütler, ayarlama, karşılaştırma tablosu).

Sonuç tabloları `reports/`, grafikler `reports/figures/` klasöründedir.

## Çalıştırma

Python 3.14 ile:

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Notebook'ları sırayla çalıştırın: 1 → 2 → 3 → 4 → 5 → 6. Veri GitHub'a yüklenmez; Notebook 1 CSV'yi CFPB'nin HMDA API'sinden indirir (`data/raw/`), Notebook 2 temiz veriyi `data/processed/hmda_ga_2024_clean.parquet` olarak kaydeder. Bilgisayar gücüne göre 4. ve 5. notebook'lar 1 saate kadar sürebilir.
