# DataPulse HMDA — Konut Kredisi Ret ve Faiz Tahmini (Georgia 2024)

FET445 Veri Madenciliği dönem projesi, Güz 2026.

**Ekip:** Muhammet Ay (23040301137), Ram İsmail (24040301052)

📄 **[Proje raporunu oku (PDF)](docs/MuhammetAy_23040301137_DataPulse_FET445_ProjectReport.pdf)** · ▶️ **[Sunum videosunu izle (YouTube)](https://youtu.be/uR9KitJyitk)** · 📊 **[Sunum dosyası (PPTX)](docs/MuhammetAy_23040301137_DataPulse_FET445_Presentation.pptx)**

## İçindekiler

- [Projenin amacı](#projenin-amacı)
- [Öne çıkan sonuçlar](#öne-çıkan-sonuçlar)
- [Depoda ne nerede?](#depoda-ne-nerede)
- [Veri seti](#veri-seti)
- [Yöntem](#yöntem)
- [Model sonuçları](#model-sonuçları)
- [Bulgular](#bulgular)
- [Sınırlılıklar](#sınırlılıklar)
- [Notebook'lar](#notebooklar)
- [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma)
- [Kaynak](#kaynak)

## Projenin amacı

Bir konut kredisi başvurusunun iki aşamasını, yalnız başvuru anında bilinen kredi, gelir, bölge ve banka bilgileriyle tahmin ediyoruz:

1. **Başvuru reddedilecek mi?** Sınıflandırma, hedef `denied`.
2. **Kredi verilirse faiz oranı ne olur?** Regresyon, hedef `interest_rate`.

Ayrıca modelin demografik gruplarda benzer hata yapıp yapmadığını ve hiç görmediği bankalarda ne kadar iyi çalıştığını ölçüyoruz.

## Öne çıkan sonuçlar

| Görev | Birincil ölçüt | En iyi model | Çapraz doğrulama | Test | Kukla model (test) |
|---|---|---|---|---|---|
| Ret tahmini | PR-AUC (yüksek iyi) | HistGradientBoosting | 0,829 ± 0,003 | **0,831** | 0,237 |
| Faiz tahmini | MAE, puan (düşük iyi) | Rastgele orman | 0,435 ± 0,002 | **0,432** | 0,619 |

- Ret modeli, kukla modelin yaklaşık 3,5 katı PR-AUC'ye ulaşıyor. Test ROC-AUC değeri 0,906.
- Faiz modeli, ortalamayı tahmin eden kukla modele göre hatayı yaklaşık %30 azaltıyor. Hedefimiz en az %20 idi.

## Depoda ne nerede?

| Klasör / dosya | İçerik |
|---|---|
| [`docs/`](docs/) | Proje raporu (PDF), sunum (PPTX), sunum videosu (MP4), proje önerisi (PDF) |
| [`notebooks/`](notebooks/) | Çıktılarıyla birlikte altı notebook |
| [`notebooks/py/`](notebooks/py/) | Notebook'ların `.py` sürümleri |
| [`src/`](src/) | Notebook'ların ortak kullandığı kod |
| [`reports/`](reports/) | Sonuç tabloları (CSV, JSON) |
| [`reports/figures/`](reports/figures/) | Notebook'ların ürettiği grafikler |
| [`data/interim/`](data/interim/) | Ham veri seti (Parquet, 13,6 MB) |
| [`requirements.txt`](requirements.txt) | Sabit sürümlü Python paketleri |

Ortak kod üç dosyadan oluşur:

- [`columns.py`](src/columns.py): Her sütunun rolü (girdi, hedef, sızıntı, ablasyon, korunan).
- [`preprocess.py`](src/preprocess.py): Ortak ön işleme (`build_preprocessor`, `get_xy`).
- [`protocol.py`](src/protocol.py): Ortak çapraz doğrulama, ölçütler, ayarlama ve karşılaştırma tablosu.

## Veri seti

Veri, ABD'de konut kredisi veren kuruluşların HMDA (Home Mortgage Disclosure Act) kapsamında bildirdiği başvuru kayıtlarıdır. Georgia eyaletinin 2024 başvurularını kullandık. Her satır bir kredi başvurusudur.

| Aşama | Başvuru sayısı | Ret oranı |
|---|---|---|
| Ham veri (99 sütun) | 328.869 | %26,92 |
| Kapsam filtresinden sonra | 241.551 | %23,73 |
| Eğitim kümesi | 193.240 | %23,73 |
| Test kümesi (%20) | 48.311 | %23,73 |

Kapsam filtresi ters ipotekleri, açık uçlu kredi limitlerini, ticari amaçlı başvuruları ve kapsam bilgisi "Exempt" olan satırları çıkarır. Faiz regresyonu, kredisi verilen 156.365 birinci derece ipotekle yapılır.

Ham verinin tamamı depodadır: [`data/interim/hmda_ga_2024_raw.parquet`](data/interim/hmda_ga_2024_raw.parquet) (328.869 satır × 99 sütun). Aynı verinin CSV hâli 120 MB olduğu ve GitHub'ın 100 MB sınırını aştığı için yüklenmedi. Dosyayı okumak için:

```python
import pandas as pd
df = pd.read_parquet("data/interim/hmda_ga_2024_raw.parquet")
```

## Yöntem

1. **Baştan ayrılan test kümesi:** Test verisi keşifsel analizden önce ayrıldı. Kararlar ve ayarlar yalnız eğitim kümesine bakılarak verildi.
2. **Sızıntı denetimi:** Karar verildikten sonra oluşan ya da sonucu ele veren 15 sütun girdi olarak kullanılmadı (ör. ret nedeni). İki sütun (`loan_term`, `aus-1`) da yalnız ret modelinden çıkarıldı.
3. **Pipeline:** Eksik değer doldurma, ölçekleme, One-Hot kodlama ve öznitelik seçimi her çapraz doğrulama katında yeniden öğrenildi.
4. **Ortak protokol:** Bütün modeller aynı 5 katta ve aynı ölçütlerle karşılaştırıldı (`random_state=42`).
5. **İki öznitelik seçim yolu:** L1 cezası (Muhammet) ve karşılıklı bilgi (Ram). Her model tüm özniteliklerle de denendi.
6. **Adalet:** Irk, etnik köken, cinsiyet ve yaş modele girdi olarak verilmedi, yalnız hata oranlarını gruplara göre ölçmek için kullanıldı.

## Model sonuçları

Tablolar tüm özniteliklerle kurulan modelleri gösterir. Öznitelik seçimli satırlar ve diğer ölçütler [`nb6_ekip_tablosu_cls.csv`](reports/nb6_ekip_tablosu_cls.csv) ve [`nb6_ekip_tablosu_reg.csv`](reports/nb6_ekip_tablosu_reg.csv) dosyalarındadır.

**Ret tahmini (sınıflandırma)**

| Model | Yazan | PR-AUC (ÇD) | PR-AUC (test) | ROC-AUC (test) |
|---|---|---|---|---|
| **HistGradientBoosting** | Muhammet | **0,829 ± 0,003** | **0,831** | **0,906** |
| Bagging (karar ağacı) | Ram | 0,818 ± 0,003 | 0,821 | 0,899 |
| Rastgele orman | Muhammet | 0,811 ± 0,003 | 0,813 | 0,895 |
| Karar ağacı | Ram | 0,792 ± 0,004 | 0,796 | 0,879 |
| k-NN | Muhammet | 0,731 ± 0,003 | 0,731 | 0,856 |
| Lojistik regresyon | Muhammet | 0,690 ± 0,003 | 0,688 | 0,843 |
| AdaBoost | Ram | 0,648 ± 0,020 | 0,663 | 0,830 |
| Gaussian naive Bayes | Ram | 0,541 ± 0,003 | 0,536 | 0,790 |
| Kukla (en sık sınıf) | Ortak | 0,237 ± 0,000 | 0,237 | 0,500 |

![En iyi ret modeli ile lojistik regresyonun PR, ROC ve kalibrasyon eğrileri](reports/figures/nb4_pr_roc_kalibrasyon.png)

**Faiz tahmini (regresyon)**

| Model | Yazan | MAE (ÇD) | MAE (test) | R² (test) |
|---|---|---|---|---|
| **Rastgele orman** | Ram | **0,435 ± 0,002** | **0,432** | **0,578** |
| HistGradientBoosting | Ram | 0,436 ± 0,002 | 0,434 | 0,578 |
| Regresyon ağacı | Ram | 0,473 ± 0,002 | 0,474 | 0,482 |
| Ridge | Ram | 0,504 ± 0,003 | 0,500 | 0,408 |
| Doğrusal regresyon | Ram | 0,504 ± 0,003 | 0,500 | 0,408 |
| Kukla (ortalama) | Ram | 0,623 ± 0,004 | 0,619 | 0,000 |

## Bulgular

- **En önemli değişken borç/gelir oranı.** Bu sütun karıştırıldığında ret modelinin PR-AUC değeri 0,313 düşüyor. İkinci sırada banka kimliği (`lei`) var.
- **HistGradientBoosting'in üstünlüğü istatistiksel olarak anlamlı.** Düzeltilmiş eşli t-testinde rastgele ormanı ve Bagging'i geçti (p < 0,001). Faizde rastgele orman ile HistGradientBoosting arasındaki fark anlamlı değil (p = 0,08).
- **Hata oranları gruplar arasında eşit değil.** Yanlış ret oranı Siyah başvuranlarda 0,071, beyazlarda 0,039. Bu bir ölçümdür, nedensel bir ayrımcılık iddiası değildir.

![Ret modelinde en önemli 15 girdi](reports/figures/nb6_permutasyon_onemi.png)

![Irk gruplarına göre ret modelinin hata oranları](reports/figures/nb6_adalet_irk.png)

## Sınırlılıklar

- Hiç görülmemiş bankalarda PR-AUC 0,725 ± 0,070'e düşüyor. Model, bankaların ret alışkanlıklarına da dayanıyor.
- Veride başvuru ya da kapanış tarihi yok. Bu yüzden 2024 içindeki piyasa faizi değişimi modele giremiyor.
- Sonuçlar yalnız Georgia'nın 2024 başvurularını kapsıyor.

## Notebook'lar

| # | Konu | Yazan |
|---|---|---|
| [1](notebooks/MuhammetAy_23040301137_DataPulse_FET445_1.ipynb) | Veri indirme ve resmî sayılarla doğrulama | Muhammet |
| [2](notebooks/MuhammetAy_23040301137_DataPulse_FET445_2.ipynb) | Veri sözlüğü, sızıntı denetimi, kapsam, sabit eğitim/test bölmesi | Muhammet |
| [3](notebooks/RamIsmail_24040301052_DataPulse_FET445_3.ipynb) | Keşifsel veri analizi (EDA) | Ram |
| [4](notebooks/MuhammetAy_23040301137_DataPulse_FET445_4.ipynb) | Ret modelleri, L1 öznitelik seçimi, eşik seçimi | Muhammet |
| [5](notebooks/RamIsmail_24040301052_DataPulse_FET445_5.ipynb) | Ret modelleri, faiz regresyonu, karşılıklı bilgi seçimi | Ram |
| [6](notebooks/MuhammetAy_23040301137_DataPulse_FET445_6.ipynb) | Ekip tablosu, adalet, banka gruplu çapraz doğrulama, hata analizi, ablasyon | Muhammet |

## Kurulum ve çalıştırma

Python 3.14 gerekir.

```bash
git clone https://github.com/Muhammet-Ay/FET445-DataMining-DataPulse-HMDA.git
cd FET445-DataMining-DataPulse-HMDA
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Notebook'ları sırayla çalıştırın: **1 → 2 → 3 → 4 → 5 → 6**.

- Notebook 1 veriyi (yaklaşık 120 MB) CFPB'nin HMDA API'sinden `data/raw/` klasörüne indirir ve Parquet'e çevirir. Ham Parquet depoda olduğu için bu adımı atlayıp Notebook 2'den başlayabilirsiniz.
- Notebook 2 temiz veriyi `data/processed/hmda_ga_2024_clean.parquet` olarak kaydeder. Sonraki notebook'lar bu dosyayı kullanır.
- Notebook 4 ve 5, bilgisayarın gücüne göre 1 saate kadar sürebilir.

## Kaynak

CFPB / FFIEC, *Home Mortgage Disclosure Act (HMDA) Public Data*, Georgia, 2024. [HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/). ABD federal kamu verisidir.
