# MuhammetAy_23040301137_DataPulse_FET445_1.ipynb — otomatik dışa aktarım (.ipynb → .py)

# %% [markdown]
# # Notebook 1: HMDA Georgia 2024 verisinin indirilmesi ve doğrulanması
# **FET445 Veri Madenciliği, DataPulse** · Yazan: Muhammet Ay (23040301137)
# 
# Amaç: CFPB/FFIEC HMDA Data Browser'dan Georgia 2024 başvurularını (`action_taken` = 1, 2, 3) indirmek, satır/sütun sayılarını resmî sayılarla karşılaştırmak ve veriyi Parquet olarak kaydetmek.
# 
# Veri kaynağı: https://ffiec.cfpb.gov/data-browser/ (kamu verisi). Ham veri GitHub'a yüklenmez; bu notebook çalıştırılınca kendisi indirir.

# %%
from pathlib import Path
from datetime import datetime, timezone
import sys

import numpy as np
import pandas as pd

# Proje kök klasörünü bul: notebook "notebooks/" içinden çalışsa da yollar doğru olsun
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
RAW_DIR.mkdir(parents=True, exist_ok=True)
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RAW_DIR / "hmda_ga_2024.csv"
PARQUET_PATH = INTERIM_DIR / "hmda_ga_2024_raw.parquet"

print("Python :", sys.version.split()[0])
print("pandas :", pd.__version__)
print("ROOT   :", ROOT)
print("CSV    :", CSV_PATH, "| var mı?", CSV_PATH.exists())

# %% [markdown]
# ## 1. Verinin indirilmesi
# Dosya HMDA Data Browser API'sinden indirilir. Dosya zaten varsa tekrar indirilmez. İndirme zamanı ve dosya boyutu `download_info.json` dosyasına kaydedilir (karar günlüğü ve rapor için).

# %%
import json, requests

URL = ("https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
       "?states=GA&years=2024&actions_taken=1,2,3")
INFO_PATH = RAW_DIR / "download_info.json"

if CSV_PATH.exists():
    print("CSV zaten var, indirme atlandı.")
else:
    tmp_path = CSV_PATH.with_suffix(".part")   # yarım kalırsa asıl dosya bozulmasın
    print("İndiriliyor... (sunucu dosyayı hazırlarken bir süre beklenebilir)")
    with requests.get(URL, stream=True, timeout=(30, 600)) as r:
        r.raise_for_status()                    # 4xx/5xx gelirse hata verir
        written, next_report = 0, 10 * 1024**2
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024**2):
                f.write(chunk)
                written += len(chunk)
                if written >= next_report:
                    print(f"  {written / 1024**2:,.0f} MB")
                    next_report += 10 * 1024**2
    tmp_path.rename(CSV_PATH)
    info = {
        "url": URL,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "size_bytes": CSV_PATH.stat().st_size,
    }
    INFO_PATH.write_text(json.dumps(info, indent=2))
    print("Bitti.")

print(INFO_PATH.read_text() if INFO_PATH.exists() else "download_info.json yok")
print(f"Dosya boyutu: {CSV_PATH.stat().st_size / 1024**2:,.1f} MB")

# Dosya gerçekten CSV mi, yoksa bir hata sayfası mı? İlk satırın başına bak
with open(CSV_PATH, encoding="utf-8") as f:
    header = f.readline()
print("Sütun sayısı (başlıktan):", header.count(",") + 1)
print("İlk sütunlar:", header[:150])

# %% [markdown]
# ## 2. Okuma ve boyut kontrolü
# Tüm sütunlar metin (`str`) olarak okunur; tip dönüşümleri sonraki notebook'ta bilinçli yapılacak. HMDA'da `"NA"` ("uygulanamaz") ve `"Exempt"` anlamlı değerlerdir, bu yüzden pandas'ın bunları otomatik olarak boş saymasını kapatıyoruz; yalnız gerçekten boş hücreler eksik sayılır.

# %%
df = pd.read_csv(
    CSV_PATH,
    dtype=str,
    keep_default_na=False,   # "NA" metnini NaN'a çevirme
    na_values=[""],          # yalnız boş hücre = eksik
    low_memory=False,
)

print("Boyut (satır, sütun):", df.shape)
print("Beklenen (yol haritası §4.2): (328869, 99)")
print(f"Bellek kullanımı: {df.memory_usage(deep=True).sum() / 1024**2:,.0f} MB")
print("Tamamen aynı (yinelenen) satır sayısı:", df.duplicated().sum())
df.head(3)

# %% [markdown]
# **Bulgu:** Boyut (328869, 99), resmî API sayımıyla aynı. 433 satır (%0,13) birebir yineleniyor; kamu verisinde başvuru kimliği olmadığı ve tutarlar yuvarlandığı için bunlar farklı başvurular olabilir. Şimdilik silinmedi; karar Notebook 2'de verilecek.

# %% [markdown]
# ## 3. Hedef kaynağı: `action_taken`
# 1 = kredi verildi, 2 = onaylandı ama müşteri kabul etmedi, 3 = reddedildi. Sınıflandırma hedefi: `denied = 1` eğer `action_taken == "3"`.

# %%
expected = {"1": 227742, "2": 12584, "3": 88543}   # yol haritası §4.2 (resmî API sayımı)

counts = df["action_taken"].value_counts().sort_index()
check = pd.DataFrame({
    "gercek": counts,
    "beklenen": pd.Series(expected),
})
check["fark"] = check["gercek"] - check["beklenen"]
check["oran_%"] = (check["gercek"] / len(df) * 100).round(2)
print(check)
print("\nToplam:", counts.sum())
print(f"Ret oranı (denied=1): {(df['action_taken'] == '3').mean():.4f}")

# %% [markdown]
# **Bulgu:** `action_taken` dağılımı resmî API sayımıyla birebir aynı (1: 227.742, 2: 12.584, 3: 88.543). Ret oranı %26,92; sınıflar dengesiz ama ret sınıfında yeterli örnek var.

# %% [markdown]
# ## 4. Regresyon hedefi: `interest_rate`
# Faiz yalnız verilen kredilerde (`action_taken == "1"`) anlamlıdır. Sayıya çevrilebilen, `"NA"`, `"Exempt"` ve boş değerlerin sayısını kontrol ediyoruz.

# %%
orig = df.loc[df["action_taken"] == "1", "interest_rate"]
rate = pd.to_numeric(orig, errors="coerce")   # sayı olmayanlar NaN olur

print("Verilen kredi sayısı:", len(orig))
print("Sayısal faiz       :", rate.notna().sum())
print("'NA'               :", (orig == "NA").sum())
print("'Exempt'           :", (orig == "Exempt").sum())
print("Boş                :", orig.isna().sum())
print("Diğer sayı dışı    :", (rate.isna() & orig.notna() & ~orig.isin(["NA", "Exempt"])).sum())
print(f"Doluluk oranı      : {rate.notna().mean():.4f}")
print()
print(rate.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).round(3))

# Reddedilenlerde faiz olmamalı (olursa sızıntı/veri hatası işareti)
denied_rate = pd.to_numeric(df.loc[df["action_taken"] == "3", "interest_rate"], errors="coerce")
print("\nReddedilip faizi sayısal olan başvuru:", denied_rate.notna().sum())

# %%
orig_df = df[df["action_taken"] == "1"].copy()
orig_df["rate_num"] = pd.to_numeric(orig_df["interest_rate"], errors="coerce")
zero = orig_df[orig_df["rate_num"] == 0]

print("Faizi tam 0 olan kredi:", len(zero))
print("\nlien_status (1 = birinci derece, 2 = ikinci derece ipotek):")
print(zero["lien_status"].value_counts())
print("\nloan_purpose:")
print(zero["loan_purpose"].value_counts())
print("\nloan_amount (bin $ değil, $):")
print(pd.to_numeric(zero["loan_amount"], errors="coerce").describe().round(0))

# %% [markdown]
# **Bulgu:** Verilen kredilerin %95,95'inde sayısal faiz var (8.140 Exempt, 1.079 NA, boş yok). Reddedilen hiçbir başvuruda faiz yok, bu yüzden `interest_rate` sınıflandırmada sızıntıdır. Faizi %0 olan 2.724 kredinin 2.670'i ikinci derece ipotek (çoğu ev alımı, ortanca tutar 15.000 $), muhtemelen peşinat yardımı. Regresyonu birinci derece ipoteklerle sınırlamak Notebook 2'de değerlendirilecek.

# %% [markdown]
# ## 5. Kaydetme
# Ham veri, tipleri değiştirilmeden (tümü metin) Parquet olarak kaydedilir. Sonraki notebook'lar CSV yerine bu dosyayı okur (daha hızlı ve küçük).

# %%
df.to_parquet(PARQUET_PATH, index=False)

check_df = pd.read_parquet(PARQUET_PATH)
print("Parquet boyutu :", f"{PARQUET_PATH.stat().st_size / 1024**2:,.1f} MB")
print("CSV boyutu     :", f"{CSV_PATH.stat().st_size / 1024**2:,.1f} MB")
print("Okunan boyut   :", check_df.shape)
print("CSV ile aynı mı:", check_df.equals(df))

# %% [markdown]
# ## 6. Özet
# - Veri 05.12.2026 13:17 UTC'de HMDA Data Browser API'sinden indirildi (120,6 MB CSV, 13,6 MB Parquet).
# - Boyut (328.869, 99) ve `action_taken` dağılımı resmî sayımla birebir aynı; ret oranı %26,92.
# - Verilen kredilerin %95,95'inde sayısal faiz var; reddedilenlerde hiç yok (sınıflandırmada sızıntı).
# - 433 yinelenen satır ve %0 faizli 2.724 kredi (çoğu ikinci ipotek) Notebook 2'de ele alınacak.
# 
# **Sonraki adım:** Notebook 2: veri sözlüğü, kapsam filtresi, özel kodlar, sızıntı ve eksiklik testi.
