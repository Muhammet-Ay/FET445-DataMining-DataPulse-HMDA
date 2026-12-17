# MuhammetAy_23040301137_DataPulse_FET445_2.ipynb — otomatik dışa aktarım (.ipynb → .py)

# %% [markdown]
# # Notebook 2: Veri sözlüğü, kapsam filtresi, özel kodlar ve sızıntı denetimi
# **FET445 Veri Madenciliği, DataPulse** · Yazan: Muhammet Ay (23040301137)
# 
# Girdi: Notebook 1'in kaydettiği `data/interim/hmda_ga_2024_raw.parquet` (328.869 × 99, tümü metin).

# %%
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(INTERIM_DIR / "hmda_ga_2024_raw.parquet")
print(df.shape)

def special_share(s, code):
    return (s == code).mean()

inv = pd.DataFrame({
    "n_unique": df.nunique(),
    "bos_%":    (df.isna().mean() * 100).round(1),
    "NA_%":     (df.apply(special_share, code="NA") * 100).round(1),
    "Exempt_%": (df.apply(special_share, code="Exempt") * 100).round(1),
    "1111_%":   (df.apply(special_share, code="1111") * 100).round(1),
    "ornek":    df.apply(lambda s: ", ".join(s.dropna().unique()[:4].astype(str))),
})
pd.set_option("display.max_rows", 120, "display.width", 200, "display.max_colwidth", 50)
print(inv.to_string())
out = ROOT / "reports" / "sutun_envanteri.csv"
out.parent.mkdir(parents=True, exist_ok=True)
inv.to_csv(out, encoding="utf-8")
print("Kaydedildi:", out)

# %%
import sys
sys.path.insert(0, str(ROOT))          # "src" klasörünü bulabilmek için
from src.columns import ROLES

assigned = [c for cols in ROLES.values() for c in cols]
print("Rol atanan:", len(assigned), "| Veride:", df.shape[1])
print("Rolü olmayan:", sorted(set(df.columns) - set(assigned)))
print("Veride olmayan:", sorted(set(assigned) - set(df.columns)))
print("İki role düşen:", sorted({c for c in assigned if assigned.count(c) > 1}))
print({k: len(v) for k, v in ROLES.items()})

# %% [markdown]
# ## 2. Kapsam filtresi
# Ters ipotek, açık uçlu kredi limiti ve ticari amaçlı başvurular, tipik konut kredisi sorusunun dışında olduğu için çıkarılır. Önce her değerin satır sayısı ve ret oranı incelenir.

# %%
from src.columns import SCOPE

denied = (df["action_taken"] == "3")
for col in SCOPE:
    t = pd.DataFrame({
        "satir": df[col].value_counts(),
        "ret_orani": denied.groupby(df[col]).mean().round(3),
    })
    print(f"--- {col}\n{t}\n")

# 1111 (Exempt) satırları üç sütunda da aynı satırlar mı?
ex = df[SCOPE].eq("1111")
print("Üçü de 1111 olan satır:", ex.all(axis=1).sum(), "| En az biri 1111:", ex.any(axis=1).sum())

# %%
DROP_EXEMPT = True   # karar kartına göre

steps = [("Başlangıç", pd.Series(True, index=df.index))]
if DROP_EXEMPT:
    steps.append(("Exempt (1111) kapsam bilgisi", ~df[SCOPE].eq("1111").any(axis=1)))
steps += [
    ("Ters ipotek",         df["reverse_mortgage"] != "1"),
    ("Açık uçlu kredi",     df["open-end_line_of_credit"] != "1"),
    ("Ticari amaçlı",       df["business_or_commercial_purpose"] != "1"),
]

mask = pd.Series(True, index=df.index)
rows = []
for name, cond in steps:
    before = mask.sum()
    mask &= cond
    rows.append({"adim": name, "dusen": before - mask.sum(), "kalan": mask.sum(),
                 "ret_orani": round((df.loc[mask, "action_taken"] == "3").mean(), 4)})
flow = pd.DataFrame(rows)
print(flow.to_string(index=False))

df_scope = df[mask].copy()
print("\nKapsam sonrası:", df_scope.shape)

# %% [markdown]
# **Bulgu:** Kapsam filtresinden sonra 241.551 başvuru kaldı (%73,4). Exempt kapsam bilgisi olan 9.341 satır (ret oranı %10,4) eksiklik sızıntısı riski nedeniyle çıkarıldı. Ret oranı %23,73; PR-AUC temel düzeyi buna göre ≈ 0,237.

# %% [markdown]
# ## 3. Yinelenen satırlar ve regresyon alt kümesi

# %%
# 1) Kapsam sonrası sınıf dağılımı
print(df_scope["action_taken"].value_counts().sort_index(), "\n")

# 2) Yinelenen satırlar
dup = df_scope.duplicated(keep=False)          # tüm kopyaları işaretle
print("Kopyası olan satır:", dup.sum(), "| Fazladan kopya:", df_scope.duplicated().sum())
print("Kopyalarda ret oranı:", round((df_scope.loc[dup, "action_taken"] == "3").mean(), 4))
print("Kopyalarda en sık lien_status / loan_purpose:")
print(df_scope.loc[dup, ["lien_status", "loan_purpose"]].value_counts().head(5), "\n")

# 3) Regresyon alt kümesi: verilen + sayısal faiz + birinci derece ipotek
rate = pd.to_numeric(df_scope["interest_rate"], errors="coerce")
reg_mask = (df_scope["action_taken"] == "1") & rate.notna()
print("Verilen + sayısal faiz:", reg_mask.sum())
print(df_scope.loc[reg_mask, "lien_status"].value_counts(), "\n")
reg_mask_l1 = reg_mask & (df_scope["lien_status"] == "1")
print("Birinci derece:", reg_mask_l1.sum(), "| içinde faizi 0 olan:", (rate[reg_mask_l1] == 0).sum())
print(rate[reg_mask_l1].describe(percentiles=[0.001, 0.01, 0.99, 0.999]).round(3))

# %% [markdown]
# **Bulgu:** 75 fazladan kopya (%0,03) tutuldu; kopyaların %89,8'i reddedilmiş başvurular, NA alanları nedeniyle farklı başvurular aynı görünebiliyor. Regresyon alt kümesi: verilen, faizi sayısal, birinci derece ipotek ve faiz > 0 (156.365 kredi; 44 adet %0 faiz çıkarıldı).

# %%
from src.columns import NUMERIC, PROXY, ORDINAL, CATEGORICAL, BINARY

raw = df_scope.copy()          # Adım 6 için ham (metin) hâli sakla
clean = df_scope.copy()

# 1) Sayısal: NA/Exempt (ve tract_ dışı sütunlarda 1111) -> NaN, sonra sayıya çevir
for col in NUMERIC + PROXY:
    codes = {"NA": None, "Exempt": None}
    if not col.startswith("tract_"):       # tract_ sütunlarında 1111 gerçek bir sayı
        codes["1111"] = None
    s = clean[col].replace(codes)
    num = pd.to_numeric(s, errors="coerce")
    odd = s.notna() & num.isna()
    if odd.any():
        print(f"{col}: beklenmeyen değer {odd.sum()} ->", s[odd].unique()[:5])
    clean[col] = num

# 2) Borç/gelir oranı: aralıkları orta noktaya çevir (36-49 tek tek verilmiş)
dti_map = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}
dti = clean["debt_to_income_ratio"].replace({"NA": None, "Exempt": None})
clean["debt_to_income_ratio"] = pd.to_numeric(dti.replace(dti_map), errors="coerce")

# 3) Toplam konut birimi: sıra kodu
clean["total_units"] = clean["total_units"].map({"1": 1, "2": 2, "3": 3, "4": 4, "5-24": 5})
print("total_units eksik:", clean["total_units"].isna().sum())

# 4) Kategorik/ikili sütunlarda kalan özel kodlar (silmiyoruz, sadece sayıyoruz)
print("\nKategorik/ikili sütunlarda kalan özel değerler:")
for col in CATEGORICAL + BINARY:
    sp = clean[col].isin(["NA", "Exempt", "1111"]).sum()
    if sp:
        print(f"  {col}: {sp}")

print("\nSayısal sütunlarda eksik oranı (%):")
print((clean[NUMERIC + PROXY + ORDINAL].isna().mean() * 100).round(1)
      .sort_values(ascending=False).to_string())

# %% [markdown]
# **Dönüşümler:** Sayısal sütunlarda "NA"/"Exempt" (ve tract_ dışında "1111") NaN yapıldı; tract_ sütunlarında 1111 gerçek sayı olduğu için korundu. Borç/gelir aralıkları orta noktaya (<20% → 15, 20–30 → 25, 30–36 → 33, 50–60 → 55, >60 → 65) çevrildi; `total_units` 1–5 sıra koduna çevrildi. Kategoriklerde "NA" anlamlı bir kategori olarak bırakıldı.

# %% [markdown]
# ## 5. Train/test ayrımı ve sızıntı denetimi
# Test kümesi (%20, ret sınıfına göre tabakalı, `random_state=42`) şimdi ayrılır ve `split` sütunuyla kaydedilir. Bundan sonraki tüm incelemeler ve kararlar yalnız train kümesinde yapılır.

# %%
from sklearn.model_selection import train_test_split

clean["denied"] = (clean["action_taken"] == "3").astype(int)
raw["denied"] = clean["denied"]

tr_idx, te_idx = train_test_split(clean.index, test_size=0.2,
                                  stratify=clean["denied"], random_state=42)
clean["split"] = "train"
clean.loc[te_idx, "split"] = "test"
print(clean.groupby("split")["denied"].agg(["size", "mean"]).round(4), "\n")

tr = raw.loc[tr_idx]

def is_missing(s):
    return s.isna() | s.isin(["NA", "Exempt"])

CHECK = ["loan_to_value_ratio", "debt_to_income_ratio", "property_value", "income",
         "loan_term", "intro_rate_period", "prepayment_penalty_term", "county_code"]
tbl = pd.DataFrame({c: tr.groupby("denied")[c].apply(lambda s: is_missing(s).mean())
                    for c in CHECK}).T
tbl.columns = ["onay_eksik", "ret_eksik"]
tbl["oran"] = (tbl["ret_eksik"] / tbl["onay_eksik"]).round(1)
print((tbl[["onay_eksik", "ret_eksik"]] * 100).round(1).join(tbl["oran"])
      .sort_values("oran", ascending=False).to_string())

# %%
import matplotlib.pyplot as plt
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE = "#257de0", "#f47230"

# Grafik 1: veri akışı
f = flow.iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 3))
ax.barh(f["adim"], f["kalan"] / 1000, color=BLUE, height=0.6)
for i, (k, d) in enumerate(zip(f["kalan"], f["dusen"])):
    ax.text(k / 1000 + 3, i, f"{k:,}" + (f"  (−{d:,})" if d else ""), va="center", fontsize=8)
ax.set_xlim(0, 400); ax.set_xlabel("Kalan başvuru (bin)")
ax.set_title("Kapsam filtresi: her adımda kalan başvuru sayısı")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); fig.savefig(FIG_DIR / "nb2_veri_akisi.png", dpi=150); plt.show()

# Grafik 2: sınıfa göre eksiklik (neredeyse tamamen boş iki sütun hariç)
p = (tbl[["onay_eksik", "ret_eksik"]] * 100).drop(["intro_rate_period", "prepayment_penalty_term"])
p = p.sort_values("ret_eksik")
fig, ax = plt.subplots(figsize=(7.5, 3.5))
y = np.arange(len(p))
ax.barh(y - 0.2, p["onay_eksik"], height=0.38, color=BLUE, label="Onay / kabul edilmedi")
ax.barh(y + 0.2, p["ret_eksik"], height=0.38, color=ORANGE, label="Ret")
ax.set_yticks(y, p.index); ax.set_xlabel("Eksik oranı (%), train kümesi")
ax.set_title("Eksiklik sınıfa göre: reddedilenlerde hangi alanlar daha boş?")
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); fig.savefig(FIG_DIR / "nb2_eksiklik_sinif.png", dpi=150); plt.show()

# %%
from sklearn.metrics import roc_auc_score
from src.columns import NUMERIC, PROXY, ORDINAL, CATEGORICAL, BINARY

trc = clean.loc[tr_idx]
y = trc["denied"]
half = np.random.RandomState(42).rand(len(trc)) < 0.5

def as_bins(s):
    if pd.api.types.is_numeric_dtype(s):
        b = pd.qcut(s, 20, duplicates="drop").astype(str)
        return b.where(s.notna(), "MISSING")
    return s.fillna("MISSING").astype(str)

res = {}
for c in NUMERIC + PROXY + ORDINAL + CATEGORICAL + BINARY:
    b = as_bins(trc[c])
    enc = y[half].groupby(b[half]).mean()              # her bin/kategoride ret oranı
    score = b[~half].map(enc).fillna(y[half].mean())
    res[c] = roc_auc_score(y[~half], score)
auc = pd.Series(res).sort_values(ascending=False).round(3)
print(auc.to_string())

# %%
for c in ["aus-1", "applicant_credit_score_type"]:
    t = pd.DataFrame({"satir": trc[c].value_counts(),
                      "ret_orani": trc.groupby(c)["denied"].mean().round(3)})
    print(f"--- {c}\n{t.sort_values('satir', ascending=False)}\n")

# %% [markdown]
# **Sızıntı denetimi bulguları (train):**
# - Hiçbir sütunun tek değişkenli ROC-AUC'si 0,90'ı geçmiyor; en yüksek `lei` (0,803), bu yüzden Notebook 4'te banka bazlı GroupKFold sağlamlık testi yapılacak.
# - `loan_term` eksikliği reddedilenlerde 60 kat daha sık (%6,0 ve %0,1); sınıflandırmadan çıkarıldı, regresyonda kalıyor.
# - LTV, mülk değeri ve borç/gelir reddedilenlerde 2–3 kat daha sık eksik; eksiklik bayrağı eklenmeden medyanla doldurulacak, dolu alt kümeyle sağlamlık kontrolü yapılacak.
# - `aus-1` = 6 ("uygulanamaz") train'in %28'i, ret oranı %47 (kullanılan sistemlerde %10–21); karar süreci bilgisi olabileceği için ...

# %% [markdown]
# ## 6. Kaydetme
# Temizlenmiş veri (kapsam sonrası, tipler dönüştürülmüş, `denied`, `split`, `in_regression` sütunlarıyla) Notebook 3–6'nın ortak girdisi olarak kaydedilir.

# %%
clean["interest_rate_num"] = pd.to_numeric(clean["interest_rate"], errors="coerce")
clean["in_regression"] = ((clean["action_taken"] == "1")
                          & clean["interest_rate_num"].gt(0)
                          & (clean["lien_status"] == "1"))

OUT = PROCESSED_DIR / "hmda_ga_2024_clean.parquet"
clean.to_parquet(OUT, index=False)

chk = pd.read_parquet(OUT)
print("Kaydedildi:", chk.shape, f"| {OUT.stat().st_size / 1024**2:.1f} MB")
print(chk.groupby("split")["denied"].agg(["size", "mean"]).round(4))
print("Regresyon satırı:", chk["in_regression"].sum(),
      "| train:", (chk["in_regression"] & (chk["split"] == "train")).sum())

# %% [markdown]
# ## 7. Özet
# - Kapsam sonrası 241.551 başvuru (ret %23,73; PR-AUC temel düzeyi ≈ 0,237). Exempt kapsam satırları, ters ipotek, açık uçlu ve ticari krediler çıkarıldı.
# - Test kümesi (%20, tabakalı) burada ayrıldı ve `split` sütunuyla kaydedildi; tüm kararlar yalnız train'e bakılarak verildi.
# - 99 sütunun rolleri `src/columns.py`'de; 37 aday girdi. `loan_term` ve `aus-1` ret modeline girmez (eksiklik/süreç sızıntısı).
# - Tek değişkenli ROC-AUC'de 0,90'ı geçen sütun yok; en yüksek `lei` (0,803) → banka bazlı GroupKFold sağlamlık testi.
# - Regresyon alt kümesi: verilen, birinci derece, faiz > 0.
# 
# **Sonraki:** Notebook 3 (Ram, EDA) ve Notebook 4 (ön işleme Pipeline'ı, temel modeller, lojistik regresyon, k-NN).

# %%

