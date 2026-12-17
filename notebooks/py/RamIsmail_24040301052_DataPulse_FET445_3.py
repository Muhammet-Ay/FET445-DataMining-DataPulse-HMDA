# RamIsmail_24040301052_DataPulse_FET445_3.ipynb — otomatik dışa aktarım (.ipynb → .py)

# %% [markdown]
# # Notebook 3: Keşifsel veri analizi (EDA)
# **FET445 Veri Madenciliği, DataPulse** · Yazan: Ram İsmail (24040301052)
# 
# Girdi: Notebook 2'nin kaydettiği `data/processed/hmda_ga_2024_clean.parquet` (241.551 × 103).
# 
# **Amaç:** Modellemeden önce veriyi anlamak ve raporun 5. bölümünü (EDA) besleyecek bulguları üretmek.
# - **A.** Veri kalitesi: özet istatistikler, eksik oranları, aykırı değerler (outlier)
# - **B.** Sınıflandırma hedefi `denied`: sınıf dengesi ve ret oranının değişkenlere göre değişimi
# - **C.** Regresyon hedefi `interest_rate_num`: faiz dağılımı ve ilişkileri
# - **D.** İlişkiler: korelasyon, Cramér's V, Simpson kontrolü
# - **E.** Adalet analizine hazırlık (yalnız betimleyici)
# - **F.** Özet ve modelleme kararları
# 
# **Kural:** Tüm analiz yalnız **train** kümesi üzerinde yapılır (`split == "train"`). Test kümesi Notebook 6'ya kadar kullanılmaz. Hiçbir satır silinmez, hiçbir dönüşüm veriye `fit` edilmez; burada yalnız gözlem yapılır, kararlar Notebook 4'teki Pipeline'da uygulanır.

# %% [markdown]
# ## 0. Kurulum
# Kütüphaneler ve ortak sütun listeleri (`src/columns.py`) yüklenir. Veri okunduktan sonra yalnız train satırları `tr` olarak, regresyon alt kümesi (`in_regression == True`) `reg` olarak ayrılır. Test satırlarına yanlışlıkla erişilmesin diye tam veri (`df`) bellekten silinir.

# %%
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.columns import NUMERIC, PROXY, ORDINAL, CATEGORICAL, BINARY, PROTECTED, CLS_EXCLUDE, LEAK

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(ROOT / "data" / "processed" / "hmda_ga_2024_clean.parquet")
tr = df[df["split"] == "train"].copy()        # EDA yalnız train üzerinde
reg = tr[tr["in_regression"]].copy()           # regresyon EDA'sı için
del df                                         # test satırlarına erişimi kapat
print(tr.shape, reg.shape)                     # beklenen: (193240, 103) (125132, 103)

# %% [markdown]
# Grafiklerde ortak stil, renkler (ana `#257de0`, ikinci seri `#f47230`) ve tekrar kullanılan yardımcı fonksiyonlar burada tanımlanır:
# - `kaydet`: grafiği `reports/figures/nb3_<konu>.png` olarak `dpi=150` ile kaydeder.
# - `ret_tablosu`: bir değişkenin her grubu için başvuru sayısını (n) ve ret oranını hesaplar.
# - `ret_cubuk`: ret oranlarını çubuk grafikle, genel ret oranı çizgisiyle birlikte çizer. Her çubukta n yazılır; küçük gruplar abartılmasın diye.
# 
# Ayrıca kodlu kategorilerin okunur etiketleri (HMDA veri sözlüğü) burada tutulur.

# %%
MAVI, TURUNCU, GRI = "#257de0", "#f47230", "#8c8c8c"
plt.rcParams.update({
    "figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True, "font.size": 10,
})
GENEL_RET = tr["denied"].mean()
AYIRT = {}   # B bölümünde her değişkenin ret oranı tablosu burada toplanır (B.8 özeti için)

def nfmt(n):
    return f"{int(n):,}".replace(",", ".")

def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"nb3_{ad}.png", dpi=150, bbox_inches="tight")
    plt.show()

def ret_tablosu(seri, etiketler=None, sira=None, min_n=0):
    t = tr["denied"].groupby(seri, observed=True).agg(n="size", ret_orani="mean")
    if sira is not None:
        t = t.reindex([s for s in sira if s in t.index])
    if etiketler:
        t.index = [etiketler.get(k, f"Kod {k}") for k in t.index]
    return t[t["n"] >= min_n]

def ret_cubuk(ax, t, baslik, xlabel, rot=0, renk=MAVI):
    x = np.arange(len(t))
    bars = ax.bar(x, t["ret_orani"] * 100, color=renk)
    ax.axhline(GENEL_RET * 100, color=TURUNCU, ls="--", lw=1.5,
               label=f"Genel ret oranı (%{GENEL_RET*100:.1f})")
    for b, r, n in zip(bars, t["ret_orani"], t["n"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"%{r*100:.1f}\nn={nfmt(n)}",
                ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [str(i) for i in t.index], rotation=rot, ha="right" if rot else "center")
    ax.set_title(baslik); ax.set_xlabel(xlabel); ax.set_ylabel("Ret oranı (%)")
    ax.set_ylim(0, t["ret_orani"].max() * 100 * 1.3)
    ax.legend(loc="upper left", fontsize=8)

LOAN_TYPE = {"1": "Conventional", "2": "FHA", "3": "VA", "4": "USDA/FSA"}
LOAN_PURPOSE = {"1": "Satın alma", "2": "Tadilat", "31": "Refinansman",
                "32": "Nakit çekmeli\nrefinansman", "4": "Diğer", "5": "Uygulanamaz"}
LIEN = {"1": "Birinci derece", "2": "İkinci derece"}
OCCUPANCY = {"1": "Asıl konut", "2": "İkinci konut", "3": "Yatırım"}
CREDIT_SCORE = {"1": "Equifax Beacon 5.0", "2": "Experian Fair Isaac", "3": "FICO Classic 04",
                "4": "FICO 98", "5": "VantageScore 2.0", "6": "VantageScore 3.0",
                "7": "Birden fazla model", "8": "Diğer model", "9": "Uygulanamaz",
                "11": "FICO 9", "12": "FICO 8", "13": "FICO 10", "14": "FICO 10T",
                "15": "VantageScore 4.0"}   # 2024 HMDA FIG
print(f"Train: {nfmt(len(tr))} başvuru | genel ret oranı: %{GENEL_RET*100:.2f}")

# %% [markdown]
# ## A. Veri kalitesi
# ### A.1 Sayısal sütunların özet istatistikleri ve eksik oranları
# Aday sayısal girdiler (`NUMERIC`), vekil değişken (`PROXY`) ve sayıya çevrilmiş sıralı sütunlar (`ORDINAL`) için `describe` tablosu ve eksik oranı (%) hesaplanır. `income` ve `loan_amount` HMDA'da **bin dolar** birimindedir; `property_value` dolar birimindedir.

# %%
SAYISAL = NUMERIC + PROXY + ORDINAL
ozet = tr[SAYISAL].describe().T
ozet.insert(0, "eksik_%", tr[SAYISAL].isna().mean() * 100)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
ozet.sort_values("eksik_%", ascending=False)

# %% [markdown]
# Eksiklik sınıflar arasında farklı mı? Ret ve onay gruplarında eksik oranı ayrı ayrı hesaplanır. Notebook 2'de eksikliğin reddi ele verebileceği (eksiklik sızıntısı) görülmüştü; burada aynı tablo EDA için özetlenir.

# %%
eksik = pd.DataFrame({
    "tümü_%": tr[SAYISAL].isna().mean() * 100,
    "onay_%": tr.loc[tr["denied"] == 0, SAYISAL].isna().mean() * 100,
    "ret_%":  tr.loc[tr["denied"] == 1, SAYISAL].isna().mean() * 100,
})
eksik["ret/onay"] = eksik["ret_%"] / eksik["onay_%"].replace(0, np.nan)
eksik[eksik["tümü_%"] > 0].sort_values("tümü_%", ascending=False).round(2)

# %% [markdown]
# **Bulgu:** `prepayment_penalty_term` (%99,75) ve `intro_rate_period` (%97,21) neredeyse tamamen boş; bunlar "bilgi yok" değil, "bu özellik kredide yok" anlamına geliyor. Diğer eksik sütunlarda eksiklik sınıflar arasında çok farklı: `loan_term` reddedilenlerde 95 kat, `loan_to_value_ratio` 2,9 kat, `property_value` 2,8 kat, `debt_to_income_ratio` 1,9 kat daha sık eksik. Bu, Notebook 2'deki kararı doğruluyor: `loan_term` ret modeline girmez, LTV/mülk değeri/DTI eksiklik göstergesi (missing indicator) eklenmeden medyanla doldurulur. `income` tersine onaylananlarda biraz daha sık eksik (%5,3'e karşı %3,4).

# %% [markdown]
# ### A.2 Aykırı değerler (IQR yöntemi)
# `income`, `loan_amount`, `property_value` ve `loan_to_value_ratio` için IQR yöntemi uygulanır: alt sınır = Q1 − 1,5·IQR, üst sınır = Q3 + 1,5·IQR. Aykırı sayısı, oranı, çarpıklık (skewness) ve aykırı satırların ret oranı raporlanır. **Silme yapılmaz**; log dönüşümü veya kırpma (clipping) kararı Pipeline'da verilecek.

# %%
AYKIRI = ["income", "loan_amount", "property_value", "loan_to_value_ratio"]
satirlar = []
for c in AYKIRI:
    s = tr[c].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    alt, ust = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    aykiri = (tr[c] < alt) | (tr[c] > ust)
    satirlar.append({
        "sütun": c, "Q1": q1, "medyan": s.median(), "Q3": q3, "alt_sınır": alt, "üst_sınır": ust,
        "alt_aykırı": int((s < alt).sum()), "üst_aykırı": int((s > ust).sum()),
        "aykırı_%": aykiri.sum() / s.size * 100, "min": s.min(), "max": s.max(),
        "çarpıklık": s.skew(), "≤0 değer": int((s <= 0).sum()),
        "aykırı_ret_%": tr.loc[aykiri, "denied"].mean() * 100,
    })
iqr_tablo = pd.DataFrame(satirlar).set_index("sütun")
iqr_tablo.T

# %% [markdown]
# Dağılımlar ham ölçekte ve log ölçeğinde (yalnız pozitif değerler, `log10`) yan yana çizilir. Ham ölçekteki kutu grafiği uç değerlerin ne kadar uzağa gittiğini, log ölçeğindeki histogram ise dönüşümden sonra dağılımın ne kadar simetrikleştiğini gösterir.

# %%
ETIKET = {"income": "Gelir (bin $)", "loan_amount": "Kredi tutarı (bin $)",
          "property_value": "Mülk değeri ($)", "loan_to_value_ratio": "Kredi/değer oranı, LTV (%)"}
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for j, c in enumerate(AYKIRI):
    s = tr[c].dropna()
    axes[0, j].boxplot(s, orientation="horizontal", widths=0.6, flierprops=dict(marker=".", markersize=2, alpha=0.3),
                       boxprops=dict(color=MAVI), medianprops=dict(color=TURUNCU))
    axes[0, j].set_title(f"{ETIKET[c]}: ham ölçek"); axes[0, j].set_yticks([])
    axes[0, j].set_xlabel(ETIKET[c])
    pos = s[s > 0]
    axes[1, j].hist(np.log10(pos), bins=60, color=MAVI)
    axes[1, j].set_title(f"{ETIKET[c]}: log10 ölçek"); axes[1, j].set_xlabel(f"log10({c})")
    axes[1, j].set_ylabel("Başvuru sayısı")
fig.suptitle("Aykırı değerler: ham ölçekte kutu grafiği, log ölçeğinde histogram (train)", fontsize=12)
kaydet(fig, "aykiri_degerler")

# %% [markdown]
# **Bulgu:** Dört sütun da aşırı sağa çarpık (çarpıklık 230–410). `income` için 11.976 üst aykırı (%6,5) ve 3.273 sıfır/negatif değer var (min −10.576 bin $); `loan_amount` ve `property_value` en fazla 173 ve 425 milyon $'a çıkıyor. Log ölçeğinde dağılımlar neredeyse simetrik. `loan_to_value_ratio`'da 98 satır %200'ün üstünde (max 1.500.000), 4.314 satır ise %25'in altında; bu düşük LTV'li satırların ret oranı %46,8 (genel %23,7). **Öneri (Pipeline):** `income`, `loan_amount`, `property_value` için log1p dönüşümü (negatif gelir önce 0'a kırpılır); `loan_to_value_ratio` için alan bilgisine dayalı **sabit** bir sınırla kırpma (ör. 0–150). Yüzdeliğe göre kırpma sınırları veriden öğreneceği için her CV katmanında yeniden hesaplanması gerekir; sabit sınır daha basit ve sızıntısızdır. Satır silinmez.

# %% [markdown]
# ## B. Sınıflandırma hedefi: `denied`
# ### B.1 Sınıf dengesi
# `denied = 1` reddedilen başvurudur (pozitif sınıf). Sınıf oranı, PR-AUC'nin temel düzeyini (rastgele modelin PR-AUC'si ≈ pozitif oran) belirler.

# %%
sayim = tr["denied"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["Onay (0)", "Ret (1)"], sayim.values, color=[MAVI, TURUNCU])
for b, v in zip(bars, sayim.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{nfmt(v)}\n(%{v / sayim.sum() * 100:.1f})",
            ha="center", va="bottom")
ax.set_ylim(0, sayim.max() * 1.18)
ax.set_title("Sınıf dengesi: onaylanan ve reddedilen başvurular (train)")
ax.set_xlabel("Hedef: denied"); ax.set_ylabel("Başvuru sayısı")
kaydet(fig, "sinif_dengesi")
print(f"Ret oranı: %{GENEL_RET*100:.2f} | onay/ret oranı: {sayim[0] / sayim[1]:.2f}")

# %% [markdown]
# **Bulgu:** Train'de 193.240 başvurunun 45.852'u reddedilmiş (%23,73), yani sınıflar orta derecede dengesiz (yaklaşık 3,2 onaya 1 ret). Bu yüzden doğruluk (accuracy) yanıltıcıdır: her şeye "onay" diyen model %76,3 doğruluk alır. Ana metrik PR-AUC (temel düzey ≈ 0,237) ve ret sınıfı F1 olmalı; CV katmanları tabakalı (stratified) olmalı.

# %% [markdown]
# ### B.2 Kredi türü ve kredi amacı
# `loan_type` (1 = Conventional, 2 = FHA, 3 = VA, 4 = USDA/FSA) ve `loan_purpose` (1 = satın alma, 2 = tadilat, 31 = refinansman, 32 = nakit çekmeli refinansman, 4 = diğer) gruplarında ret oranı. 100'den az başvurusu olan gruplar (ör. `loan_purpose = 5`, 23 satır) grafikte gösterilmez.

# %%
t_tur = ret_tablosu(tr["loan_type"], LOAN_TYPE, sira=["1", "2", "3", "4"])
t_amac = ret_tablosu(tr["loan_purpose"], LOAN_PURPOSE, sira=["1", "2", "31", "32", "4", "5"], min_n=100)
AYIRT["loan_type"], AYIRT["loan_purpose"] = t_tur, t_amac

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
ret_cubuk(axes[0], t_tur, "Kredi türüne göre ret oranı", "Kredi türü (loan_type)")
ret_cubuk(axes[1], t_amac, "Kredi amacına göre ret oranı", "Kredi amacı (loan_purpose)")
kaydet(fig, "ret_kredi_turu_amac")
pd.concat({"loan_type": t_tur, "loan_purpose": t_amac}).round(3)

# %% [markdown]
# **Bulgu:** Kredi türleri arasında fark sınırlı: Conventional %24,8 ve FHA %25,1 neredeyse aynı, VA %17,4, USDA/FSA %11,9. Kredi amacı çok daha ayırt edici: satın almada ret %15,0 iken tadilat (%48,4), "diğer" (%49,2) ve nakit çekmeli refinansman (%37,1) çok daha yüksek. Satın alma başvuruları train'in %60'ı olduğu için genel oranı aşağı çekiyor.

# %% [markdown]
# ### B.3 Borç/gelir oranı (DTI) ve kredi/değer oranı (LTV)
# - `debt_to_income_ratio`: Notebook 2'de aralıklar orta noktaya çevrildi (<20% → 15, 20–30 → 25, 30–36 → 33, 36–49 tek tek, 50–60 → 55, >60 → 65). Burada orijinal aralık adlarıyla gösterilir.
# - `loan_to_value_ratio`: ≤60, 60–80, 80–90, 90–95, >95 gruplarına bölünür.
# 
# Her iki değişkende **eksik** değerler ayrı bir grup olarak gösterilir, çünkü eksiklik sınıflar arasında farklı dağılıyor (A.1).

# %%
DTI_AD = {15: "<20", 25: "20–30", 33: "30–36", 55: "50–60", 65: ">60"}
dti = tr["debt_to_income_ratio"].map(lambda v: "Eksik" if pd.isna(v) else DTI_AD.get(v, str(int(v))))
dti_sira = ["<20", "20–30", "30–36"] + [str(i) for i in range(36, 50)] + ["50–60", ">60", "Eksik"]
t_dti = ret_tablosu(dti, sira=dti_sira)

ltv = pd.cut(tr["loan_to_value_ratio"], [-np.inf, 60, 80, 90, 95, np.inf],
             labels=["≤60", "60–80", "80–90", "90–95", ">95"]).astype(str).replace("nan", "Eksik")
t_ltv = ret_tablosu(ltv, sira=["≤60", "60–80", "80–90", "90–95", ">95", "Eksik"])
AYIRT["debt_to_income_ratio"], AYIRT["loan_to_value_ratio"] = t_dti, t_ltv

fig, axes = plt.subplots(2, 1, figsize=(14, 9))
ret_cubuk(axes[0], t_dti, "Borç/gelir oranına (DTI) göre ret oranı", "DTI grubu (%)")
ret_cubuk(axes[1], t_ltv, "Kredi/değer oranına (LTV) göre ret oranı", "LTV grubu (%)")
kaydet(fig, "ret_dti_ltv")
pd.concat({"DTI": t_dti, "LTV": t_ltv}).round(3)

# %% [markdown]
# **Bulgu:** DTI 20–49 aralığında ret oranı neredeyse düz (%14–17); asıl sıçrama 50–60'ta (%31,2) ve özellikle **>60'ta (%93,2, n = 11.665)**. Çok düşük DTI (<20) da yüksek (%31,1), muhtemelen düşük/eksik beyan edilen gelirle ilgili. DTI eksik olanlarda ret %37,0. Bu ilişki doğrusal değil: lojistik regresyon için DTI'yi kategorik veya parçalı ele almak, ağaç modelleri için olduğu gibi bırakmak mantıklı. LTV'de ilişki beklenenin tersine: en düşük LTV grubu (≤60) en yüksek reddi alıyor (%29,4), >90 gruplar en düşük (%16). Düşük LTV'li başvurular daha çok tadilat, "diğer" amaç ve ikinci derece ipotek; yani LTV'nin etkisi kredi amacıyla karışıyor.

# %% [markdown]
# ### B.4 Gelir dilimleri
# `income` (bin $) ondalık dilimlere (decile) bölünür; her dilim yaklaşık aynı sayıda başvuru içerir. Gelir bilgisi olmayanlar ayrı grupta.

# %%
gelir_dilim = pd.qcut(tr["income"], 10, duplicates="drop")
etiket = {iv: f"{iv.left:,.0f}–{iv.right:,.0f}".replace(",", ".") for iv in gelir_dilim.cat.categories}
gelir = gelir_dilim.map(etiket).astype(str).replace("nan", "Eksik")
t_gelir = ret_tablosu(gelir, sira=list(etiket.values()) + ["Eksik"])
AYIRT["income"] = t_gelir

fig, ax = plt.subplots(figsize=(14, 4.8))
ret_cubuk(ax, t_gelir, "Gelir ondalık dilimlerine göre ret oranı", "Yıllık gelir dilimi (bin $)", rot=30)
kaydet(fig, "ret_gelir")
t_gelir.round(3)

# %% [markdown]
# **Bulgu:** Gelir arttıkça ret oranı düzenli olarak düşüyor: en düşük ondalık dilimde (≤44 bin $) %53,3, en yüksek dilimde (>223 bin $) %12,8. İlişki tek yönlü (monoton) ve en çok alt dilimlerde değişiyor; bu da log dönüşümünü destekliyor.

# %% [markdown]
# ### B.5 İpotek derecesi, kullanım türü ve kredi skoru modeli
# - `lien_status`: 1 = birinci derece, 2 = ikinci derece ipotek
# - `occupancy_type`: 1 = asıl konut, 2 = ikinci konut, 3 = yatırım
# - `applicant_credit_score_type`: başvuruda kullanılan kredi skoru modeli (2024 HMDA FIG: 8 = diğer model, 9 = uygulanamaz, 11 = FICO 9, 12 = FICO 8, 13 = FICO 10, 14 = FICO 10T, 15 = VantageScore 4.0). 1.000'den az başvurusu olan modeller gösterilmez.

# %%
t_lien = ret_tablosu(tr["lien_status"], LIEN, sira=["1", "2"])
t_occ = ret_tablosu(tr["occupancy_type"], OCCUPANCY, sira=["1", "2", "3"])
skor_sira = tr["applicant_credit_score_type"].value_counts().index
t_skor = ret_tablosu(tr["applicant_credit_score_type"], CREDIT_SCORE, sira=skor_sira, min_n=1000)
AYIRT["lien_status"], AYIRT["occupancy_type"], AYIRT["applicant_credit_score_type"] = t_lien, t_occ, t_skor

fig, axes = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1, 1.3, 3]})
ret_cubuk(axes[0], t_lien, "İpotek derecesine göre", "lien_status")
ret_cubuk(axes[1], t_occ, "Kullanım türüne göre", "occupancy_type")
ret_cubuk(axes[2], t_skor, "Kredi skoru modeline göre", "applicant_credit_score_type", rot=25)
fig.suptitle("Ret oranı: ipotek derecesi, kullanım türü ve kredi skoru modeli (train)", fontsize=12)
kaydet(fig, "ret_ipotek_kullanim_skor")
pd.concat({"lien_status": t_lien, "occupancy_type": t_occ, "credit_score_type": t_skor}).round(3)

# %% [markdown]
# Bazı skor modellerinde ret oranı çok yüksek. Bunun bir karar süreci izi (sızıntı) mı, yoksa bu modelleri kullanan birkaç bankadan / üründen gelen bir karıştırıcı etki mi olduğunu görmek için her kod için banka sayısı, en büyük bankanın payı ve ikinci derece ipotek payı hesaplanır.

# %%
g = tr.groupby("applicant_credit_score_type")
skor_kontrol = pd.DataFrame({
    "n": g.size(), "ret_orani": g["denied"].mean(),
    "banka_sayisi": g["lei"].nunique(),
    "en_buyuk_banka_payi": g["lei"].agg(lambda s: s.value_counts(normalize=True).iloc[0]),
    "ikinci_ipotek_payi": g["lien_status"].agg(lambda s: (s == "2").mean()),
}).sort_values("n", ascending=False)
skor_kontrol.index = [f"{k} ({CREDIT_SCORE.get(k, 'Kod ' + k)})" for k in skor_kontrol.index]
skor_kontrol.round(3)

# %% [markdown]
# **Bulgu:** İkinci derece ipoteklerde ret oranı (%39,0) birinci dereceye (%21,4) göre neredeyse iki kat. Kullanım türü (asıl konut, ikinci konut, yatırım) neredeyse hiç ayırt etmiyor (%21–24). Kredi skoru modeli çok ayırt edici: standart modellerde (Equifax, Experian, FICO Classic 04) ret %17–21 iken "diğer model" (kod 8) %68,0, FICO 8 (kod 12) %54,8 ve FICO 10T (kod 14) %78,2. Kontrol tablosu bunun bir **sızıntı değil, karıştırıcı (confounding) etki** olduğunu gösteriyor: standart kodlar 500'den fazla bankaya yayılmışken, FICO 10T'nin tamamı **tek bir bankadan** geliyor; kod 8 ve 12'de en büyük bankanın payı %61–65 ve ikinci derece ipotek payı %51–66. Yani yüksek ret, bu modelleri kullanan birkaç bankanın ve ikinci ipotek ürünlerinin özelliği. Puan modeli başvuru anında bilinen bir bilgi olduğu için ana modelde kalır; `aus-1` ile tutarlı olarak Notebook 4'te **ablasyon** (ile/olmadan) yapılacak. `aus-1` kod 6'ya asıl benzeyen kod 9 (uygulanamaz, puan karar için kullanılmadı) ama farkı ılımlı (%30,9).

# %% [markdown]
# ### B.6 Banka büyüklüğü (`lei`)
# Her banka (`lei`) train'deki başvuru sayısına göre sıralanır ve üç gruba ayrılır: en büyük 10, 11–50 ve diğerleri. Ayrıca en az 100 başvurusu olan bankaların kendi ret oranlarının dağılımı çizilir: bankalar arası fark büyükse `lei` güçlü bir girdidir (Notebook 2'de tek değişkenli ROC-AUC = 0,803). Gruplar yalnız train sayımlarından türetilir.

# %%
lei_n = tr["lei"].value_counts()
sira_no = pd.Series(np.arange(1, len(lei_n) + 1), index=lei_n.index)
banka_grup = pd.cut(sira_no, [0, 10, 50, np.inf], labels=["En büyük 10", "11–50", "Diğer"]).astype(str)
banka = tr["lei"].map(banka_grup)
t_banka = ret_tablosu(banka, sira=["En büyük 10", "11–50", "Diğer"])
t_banka["başvuru_payı_%"] = t_banka["n"] / len(tr) * 100
AYIRT["banka_grubu"] = t_banka

banka_ret = tr.groupby("lei")["denied"].agg(n="size", ret_orani="mean")
banka_ret100 = banka_ret[banka_ret["n"] >= 100]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
ret_cubuk(axes[0], t_banka, "Banka büyüklüğü grubuna göre ret oranı", "Banka grubu (başvuru sayısına göre)")
axes[1].hist(banka_ret100["ret_orani"] * 100, bins=30, color=MAVI)
axes[1].axvline(GENEL_RET * 100, color=TURUNCU, ls="--", label=f"Genel ret oranı (%{GENEL_RET*100:.1f})")
axes[1].set_title(f"Banka bazında ret oranı dağılımı (≥100 başvuru, {len(banka_ret100)} banka)")
axes[1].set_xlabel("Bankanın ret oranı (%)"); axes[1].set_ylabel("Banka sayısı"); axes[1].legend(fontsize=8)
kaydet(fig, "ret_banka_buyuklugu")
print(f"Toplam banka: {len(lei_n)} | ≥100 başvurulu banka: {len(banka_ret100)}")
print("≥100 başvurulu bankalarda ret oranı (%):",
      banka_ret100["ret_orani"].mul(100).describe()[["min", "25%", "50%", "75%", "max"]].round(1).to_dict())
print("\nEn büyük 10 banka:")
print(banka_ret.loc[lei_n.index[:10]].assign(ret_orani=lambda d: d["ret_orani"].round(3)))
t_banka.round(3)

# %% [markdown]
# **Bulgu:** Train'de 780 banka var; en büyük 10 banka başvuruların %34'ünü alıyor ve ret oranları %31,3 ile en yüksek grup. Bankalar arası fark çok büyük: en az 100 başvurulu 197 bankada ret oranı %0 ile %90 arasında (medyan %11,5); en büyük 10 bankanın üçünde ret %73–82, birinde %5. Bu, `lei`'nin tek değişkenli ROC-AUC'sinin neden 0,803 olduğunu açıklıyor: model kısmen "hangi banka" bilgisini öğrenebilir. Notebook 4'teki banka bazlı GroupKFold sağlamlık testi bu yüzden önemli.

# %% [markdown]
# ### B.7 İlçe (`county_code`)
# En çok başvuru alan 10 ilçede ret oranı. İlçe kodları FIPS kodudur (13 = Georgia); okunurluk için ilçe adları eklenmiştir.

# %%
ILCE = {"13121": "Fulton", "13135": "Gwinnett", "13067": "Cobb", "13089": "DeKalb", "13151": "Henry",
        "13057": "Cherokee", "13117": "Forsyth", "13051": "Chatham", "13063": "Clayton", "13223": "Paulding"}
top10 = tr["county_code"].value_counts().index[:10]
t_ilce = ret_tablosu(tr["county_code"], sira=list(top10))
t_ilce.index = [f"{ILCE.get(k, k)}\n({k})" for k in top10]
AYIRT["county_code (ilk 10)"] = t_ilce
print(f"İlk 10 ilçenin başvuru payı: %{t_ilce['n'].sum() / len(tr) * 100:.1f} | toplam ilçe: {tr['county_code'].nunique()}")

fig, ax = plt.subplots(figsize=(14, 4.8))
ret_cubuk(ax, t_ilce, "En çok başvuru alan 10 ilçede ret oranı", "İlçe (county_code)")
kaydet(fig, "ret_ilce")
t_ilce.round(3)

# %% [markdown]
# **Bulgu:** En çok başvuru alan 10 ilçe toplam başvurunun %47,4'ünü oluşturuyor (160 ilçe var). Ret oranları %15,4 (Cherokee) ile %32,7 (Clayton) arasında; Henry (%29,7) ve Clayton genelin belirgin üstünde, Cherokee ve Forsyth altında. İlçe farkları kısmen gelir ve nüfus yapısı farklarını yansıtıyor olabilir (bkz. E bölümü).

# %% [markdown]
# ### B.8 Hangi değişkenler reddi en çok ayırt ediyor?
# Yukarıdaki her değişken için, en az 500 başvurusu olan gruplar arasında **en yüksek ve en düşük ret oranı farkı** (yüzde puan) hesaplanır. Bu basit bir betimleyici ölçüdür: grup sayısı ve grup büyüklükleri değişkenden değişkene farklıdır, bu yüzden sıralama kesin bir önem ölçüsü değildir. Modeldeki gerçek önem Notebook 4 ve 5'te ölçülecek.

# %%
ozet_b = []
for ad, t in AYIRT.items():
    t5 = t[t["n"] >= 500]
    ozet_b.append({"değişken": ad, "grup_sayısı": len(t5),
                   "en_düşük_%": t5["ret_orani"].min() * 100, "en_yüksek_%": t5["ret_orani"].max() * 100,
                   "fark_puan": (t5["ret_orani"].max() - t5["ret_orani"].min()) * 100,
                   "en_yüksek_grup": str(t5["ret_orani"].idxmax()).replace("\n", " ")})
ozet_b = pd.DataFrame(ozet_b).set_index("değişken").sort_values("fark_puan", ascending=False)
ozet_b.round(1)

# %% [markdown]
# **Bulgu:** Basit grup farkına göre reddi en çok ayıran değişkenler: **DTI** (79,7 puan, >60 grubu yüzünden), **kredi skoru modeli** (65,9 puan), **gelir** (40,5 puan) ve **kredi amacı** (34,2 puan). Orta düzeyde: ipotek derecesi, ilçe, banka grubu, LTV ve kredi türü (13–18 puan). Kullanım türü neredeyse hiç ayırt etmiyor (2,4 puan). Banka grubu yalnız 3 gruba indirgendiği için burada düşük görünüyor; tek tek bankalar arasındaki fark (B.6) çok daha büyük.

# %% [markdown]
# ## C. Regresyon hedefi: `interest_rate_num`
# Bu bölüm yalnız regresyon alt kümesini (`reg`: verilen kredi, birinci derece ipotek, faiz > 0) kullanır.
# ### C.1 Faiz dağılımı

# %%
y = reg["interest_rate_num"]
print(y.describe().round(3).to_dict())
print(f"Çarpıklık: {y.skew():.2f} | %3 altı: {(y < 3).mean()*100:.2f}% | %10 üstü: {(y > 10).mean()*100:.2f}%")

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.hist(y.clip(upper=12), bins=np.arange(0, 12.05, 0.125), color=MAVI)
ax.axvline(y.mean(), color=TURUNCU, ls="--", lw=1.5, label=f"Ortalama = %{y.mean():.2f}")
ax.axvline(y.median(), color=GRI, ls=":", lw=1.5, label=f"Medyan = %{y.median():.2f}")
ax.set_title(f"Faiz oranı dağılımı (regresyon alt kümesi, train, n={nfmt(len(y))})")
ax.set_xlabel("Faiz oranı (%) — 12 üstü 12'de toplandı"); ax.set_ylabel("Kredi sayısı"); ax.legend()
kaydet(fig, "faiz_dagilimi")

# %% [markdown]
# **Bulgu:** Regresyon alt kümesinde (train, 125.132 kredi) faiz ortalaması %6,53, medyanı %6,50, standart sapması 0,89. Kredilerin yarısı %6,00–6,99 arasında; dağılım dar ama sağa çarpık (çarpıklık 1,21): %10'un üstünde kredilerin %0,76'sı var, en yüksek %15,97. Ortalama temel model (DummyRegressor) bu yüzden zaten makul bir tahmin verir; %20 MAE iyileşmesi hedefi iddialı.

# %% [markdown]
# ### C.2 Faiz: kredi türü, vade ve kredi amacı
# Kutu grafiklerinde aykırı noktalar gösterilmez (kutu = Q1–Q3, çizgi = medyan, bıyıklar = 1,5·IQR). `loan_term` üç gruba ayrılır: 360 ay (30 yıl), 180 ay (15 yıl) ve diğer.

# %%
vade = np.select([reg["loan_term"] == 360, reg["loan_term"] == 180, reg["loan_term"].isna()],
                 ["360 ay", "180 ay", "Eksik"], default="Diğer")
reg["vade_grubu"] = vade

def faiz_kutu(ax, kolon, etiketler, sira, baslik, xlabel, min_n=100):
    gr = [(etiketler.get(k, k), reg.loc[reg[kolon] == k, "interest_rate_num"]) for k in sira]
    gr = [(a, s) for a, s in gr if len(s) >= min_n]
    ax.boxplot([s for _, s in gr], showfliers=False, widths=0.6,
               boxprops=dict(color=MAVI), medianprops=dict(color=TURUNCU, lw=2))
    ax.set_xticks(range(1, len(gr) + 1), [f"{a}\nn={nfmt(len(s))}" for a, s in gr], fontsize=8)
    ax.set_title(baslik); ax.set_xlabel(xlabel); ax.set_ylabel("Faiz oranı (%)")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
faiz_kutu(axes[0], "loan_type", LOAN_TYPE, ["1", "2", "3", "4"], "Kredi türüne göre faiz", "loan_type")
faiz_kutu(axes[1], "vade_grubu", {}, ["360 ay", "180 ay", "Diğer", "Eksik"], "Vadeye göre faiz", "loan_term")
faiz_kutu(axes[2], "loan_purpose", LOAN_PURPOSE, ["1", "2", "31", "32", "4"], "Kredi amacına göre faiz", "loan_purpose")
fig.suptitle("Faiz oranının kategorik değişkenlere göre dağılımı (regresyon alt kümesi, train)", fontsize=12)
kaydet(fig, "faiz_kategorik")

def faiz_ozet(kolon, etiketler=None):
    t = reg.groupby(kolon)["interest_rate_num"].agg(n="size", ortalama="mean", medyan="median", std="std")
    if etiketler: t.index = [etiketler.get(k, k).replace("\n", " ") for k in t.index]
    return t
pd.concat({"loan_type": faiz_ozet("loan_type", LOAN_TYPE), "vade": faiz_ozet("vade_grubu"),
           "loan_purpose": faiz_ozet("loan_purpose", LOAN_PURPOSE)}).round(3)

# %% [markdown]
# **Bulgu:** Faizi en çok kredi türü ve vade ayırıyor. Conventional krediler ortalama %6,77 ile en pahalı; devlet destekli FHA (%6,28), VA (%6,13) ve USDA (%6,31) daha ucuz. 15 yıllık (180 ay) krediler 30 yıllıklardan (%6,50) yaklaşık 0,36 puan ucuz; standart dışı vadeler ("Diğer") hem pahalı (%7,25) hem çok değişken (std 1,92). Kredi amacına göre, refinansman en ucuz (%6,09), tadilat en pahalı (%7,07). `loan_term` regresyonda girdi olarak kalmalı.

# %% [markdown]
# ### C.3 Faiz: DTI ve LTV
# Her DTI ve LTV grubunda ortalama faiz (çubuk) ve medyan (nokta). Gruplar B.3 ile aynıdır.

# %%
reg_dti = reg["debt_to_income_ratio"].map(lambda v: "Eksik" if pd.isna(v) else DTI_AD.get(v, str(int(v))))
reg_ltv = pd.cut(reg["loan_to_value_ratio"], [-np.inf, 60, 80, 90, 95, np.inf],
                 labels=["≤60", "60–80", "80–90", "90–95", ">95"]).astype(str).replace("nan", "Eksik")

def faiz_grup(ax, grup, sira, baslik, xlabel):
    t = reg["interest_rate_num"].groupby(grup).agg(n="size", ortalama="mean", medyan="median")
    t = t.reindex([s for s in sira if s in t.index])
    x = np.arange(len(t))
    ax.bar(x, t["ortalama"], color=MAVI, label="Ortalama")
    ax.plot(x, t["medyan"], "o", color=TURUNCU, label="Medyan")
    ax.axhline(reg["interest_rate_num"].mean(), color=GRI, ls="--", lw=1, label="Genel ortalama")
    ax.set_xticks(x, t.index)
    ax.set_ylim(t["ortalama"].min() - 0.8, t["ortalama"].max() + 0.5)
    ax.set_title(baslik); ax.set_xlabel(xlabel); ax.set_ylabel("Faiz oranı (%)"); ax.legend(fontsize=8)
    return t

fig, axes = plt.subplots(2, 1, figsize=(14, 8.5))
t1 = faiz_grup(axes[0], reg_dti, dti_sira, "Borç/gelir oranına (DTI) göre faiz", "DTI grubu (%)")
t2 = faiz_grup(axes[1], reg_ltv, ["≤60", "60–80", "80–90", "90–95", ">95", "Eksik"],
               "Kredi/değer oranına (LTV) göre faiz", "LTV grubu (%)")
kaydet(fig, "faiz_dti_ltv")
pd.concat({"DTI": t1, "LTV": t2}).round(3)

# %% [markdown]
# **Bulgu:** DTI ile faiz arasında DTI 20–49 aralığında neredeyse ilişki yok (ortalama %6,55–6,62). 50–60 grubu (%6,31) ve DTI'si eksik olanlar (%6,07) daha düşük faizli. Eksik DTI'li kredilerin çoğu VA ve FHA refinansmanları (örn. borç/gelir hesabı istemeyen "streamline" refinansmanlar), yani bu fark kredi türünden geliyor. LTV'de de ilişki zayıf ve doğrusal değil; >95 grubu (%6,35) daha ucuz çünkü bu grup FHA/VA kredileriyle dolu. Faiz, DTI ve LTV'den çok kredi türü ve vadeyle açıklanıyor.

# %% [markdown]
# ### C.4 Değişken faizli ve sabit faizli krediler
# `intro_rate_period` (başlangıç faiz dönemi, ay) doluysa kredi değişken faizlidir (ARM); boşsa sabit faizlidir. İki grubun faiz dağılımı karşılaştırılır.

# %%
reg["faiz_tipi"] = np.where(reg["intro_rate_period"].notna(), "Değişken (ARM)", "Sabit")
t_arm = reg.groupby("faiz_tipi")["interest_rate_num"].agg(n="size", ortalama="mean", medyan="median", std="std")
t_arm["pay_%"] = t_arm["n"] / len(reg) * 100
print("En sık başlangıç dönemleri (ay):", reg["intro_rate_period"].value_counts().head(6).to_dict())

fig, ax = plt.subplots(figsize=(10, 4.5))
kutu = np.arange(2, 12.05, 0.125)
for ad, renk in [("Sabit", MAVI), ("Değişken (ARM)", TURUNCU)]:
    s = reg.loc[reg["faiz_tipi"] == ad, "interest_rate_num"].clip(upper=12)
    ax.hist(s, bins=kutu, density=True, alpha=0.6, color=renk, label=f"{ad} (n={nfmt(len(s))}, ort. %{s.mean():.2f})")
ax.set_title("Sabit ve değişken faizli kredilerde faiz dağılımı (yoğunluk)")
ax.set_xlabel("Faiz oranı (%)"); ax.set_ylabel("Yoğunluk"); ax.legend()
kaydet(fig, "faiz_sabit_degisken")
t_arm.round(3)

# %% [markdown]
# **Bulgu:** Değişken faizli (ARM) krediler regresyon alt kümesinin yalnız %3,3'ü (4.183 kredi); en sık başlangıç dönemleri 84 ay (7 yıl) ve 60 ay (5 yıl). Ortalama faizleri (%6,45) sabit faizlilerden (%6,53) sadece 0,08 puan düşük, yani fark küçük. `intro_rate_period` bu yüzden sayısal değer olarak değil, "ARM mı?" ikili göstergesi (binary indicator) olarak kullanılabilir.

# %% [markdown]
# ## D. İlişkiler
# ### D.1 Sayısal girdiler arası korelasyon
# Pearson korelasyon matrisi (train, eksikler çift bazında atlanır). Notebook 4'te |r| > 0,95 olan çiftler için korelasyon filtresi kullanılacak; burada bu eşiği geçen çift var mı bakılır. Aykırı değerlere duyarlı olmayan Spearman korelasyonu da kontrol amacıyla hesaplanır.

# %%
KOR = [c for c in SAYISAL]
pear = tr[KOR].corr(method="pearson")
spear = tr[KOR].corr(method="spearman")

fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(pear, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(KOR)), KOR, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(KOR)), KOR, fontsize=8)
for i in range(len(KOR)):
    for j in range(len(KOR)):
        v = pear.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(v) > 0.6 else "black")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Sayısal girdiler arası Pearson korelasyonu (train)")
kaydet(fig, "korelasyon")

def ciftler(m, esik):
    ust = m.where(np.triu(np.ones(m.shape, dtype=bool), k=1)).stack()
    return ust[ust.abs() > esik].sort_values(key=abs, ascending=False)
print("|Pearson r| > 0.95:", ciftler(pear, 0.95).round(3).to_dict() or "yok")
print("|Pearson r| > 0.70:\n", ciftler(pear, 0.70).round(3))
print("|Spearman ρ| > 0.70:\n", ciftler(spear, 0.70).round(3))

# %% [markdown]
# **Bulgu:** |r| > 0,95 olan tek çift `prepayment_penalty_term` ile `intro_rate_period` (r = 0,99). Ancak bu iki sütun %97–99 boş olduğu için korelasyon çok az sayıda satırdan geliyor ve yanıltıcı. Diğer güçlü ilişkiler mahalle (tract) düzeyindeki nüfus/konut sayıları arasında (r = 0,78–0,86); bunlar 0,95 eşiğini geçmiyor. `loan_amount`, `income`, `property_value` arasındaki Pearson korelasyonu aşırı uç değerler yüzünden düşük görünüyor; log dönüşümünden sonra daha yüksek çıkacaktır. Spearman sonuçları aynı çiftleri gösteriyor.

# %% [markdown]
# ### D.2 Kategorik değişkenler arası Cramér's V
# Cramér's V, iki kategorik değişken arasındaki ilişkinin gücünü 0 (ilişki yok) ile 1 (tam ilişki) arasında ölçer: $V = \sqrt{\chi^2 / (n \cdot (\min(r, c) - 1))}$. Karşılaştırma için hedef `denied` de matrise eklenir.

# %%
def cramers_v(a, b):
    tablo = pd.crosstab(a, b)
    chi2 = chi2_contingency(tablo, correction=False)[0]
    return np.sqrt(chi2 / (tablo.values.sum() * (min(tablo.shape) - 1)))

KAT = ["loan_type", "loan_purpose", "lien_status", "occupancy_type", "applicant_credit_score_type",
       "conforming_loan_limit", "construction_method", "submission_of_application", "denied"]
cv = pd.DataFrame(np.eye(len(KAT)), index=KAT, columns=KAT)
for i, a in enumerate(KAT):
    for b in KAT[i + 1:]:
        cv.loc[a, b] = cv.loc[b, a] = cramers_v(tr[a], tr[b])

fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(cv, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(KAT)), KAT, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(KAT)), KAT, fontsize=8)
for i in range(len(KAT)):
    for j in range(len(KAT)):
        ax.text(j, i, f"{cv.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if cv.iloc[i, j] > 0.5 else "black")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="Cramér's V")
ax.set_title("Kategorik değişkenler arası Cramér's V (train)")
kaydet(fig, "cramers_v")
cv.round(3)

# %% [markdown]
# **Bulgu:** En güçlü kategorik ilişki `loan_purpose` ile `lien_status` arasında (V = 0,61): ikinci derece ipotekler daha çok tadilat ve "diğer" amaçlı. Kredi skoru modeli ile `construction_method` (V = 0,42) ve `lien_status` (V = 0,33) da ilişkili. Hedef `denied` ile en güçlü ilişkiler `loan_purpose` ve `applicant_credit_score_type` (ikisi de V = 0,28) ve `construction_method` (0,23). `occupancy_type` (0,01) ve `conforming_loan_limit` (0,03) hedefle neredeyse ilişkisiz. Hiçbir çift aynı bilgiyi tekrar edecek kadar güçlü değil (V < 0,7), hepsi tutulabilir.

# %% [markdown]
# ### D.3 Simpson kontrolü
# Simpson paradoksu: iki grup arasındaki bir ilişkinin, veri üçüncü bir değişkene göre bölündüğünde yön değiştirmesidir. Burada `loan_type` bazındaki ret oranı sıralamasının her `loan_purpose` grubunun içinde korunup korunmadığına bakılır. 200'den az başvurusu olan hücreler boş bırakılır. Kredi türleri arasında kredi amacı dağılımı da (satır yüzdesi) gösterilir: genel farkın bir kısmı bu dağılım farkından gelebilir.

# %%
amaclar = ["1", "2", "31", "32", "4"]
hucre = tr[tr["loan_purpose"].isin(amaclar)].groupby(["loan_type", "loan_purpose"])["denied"].agg(["size", "mean"])
oran = hucre["mean"].where(hucre["size"] >= 200).unstack()[amaclar]
oran.insert(0, "Genel", tr.groupby("loan_type")["denied"].mean())
oran.index = [LOAN_TYPE[k] for k in oran.index]
oran.columns = ["Genel"] + [LOAN_PURPOSE[k].replace("\n", " ") for k in amaclar]

fig, ax = plt.subplots(figsize=(11, 4))
im = ax.imshow(oran * 100, cmap="Oranges", aspect="auto")
ax.set_xticks(range(oran.shape[1]), oran.columns, rotation=15)
ax.set_yticks(range(oran.shape[0]), oran.index)
for i in range(oran.shape[0]):
    for j in range(oran.shape[1]):
        v = oran.iloc[i, j]
        ax.text(j, i, "n<200" if pd.isna(v) else f"%{v*100:.1f}", ha="center", va="center", fontsize=9)
ax.axvline(0.5, color="black", lw=2)
ax.grid(False)
fig.colorbar(im, ax=ax, label="Ret oranı (%)")
ax.set_title("Simpson kontrolü: kredi türüne göre ret oranı, kredi amacı içinde ayrı ayrı (train)")
ax.set_xlabel("Kredi amacı (loan_purpose)"); ax.set_ylabel("Kredi türü (loan_type)")
kaydet(fig, "simpson")

genel_sira = oran["Genel"].rank(ascending=False)
print("Genel sıralama (yüksekten düşüğe ret):", list(oran["Genel"].sort_values(ascending=False).index))
for c in oran.columns[1:]:
    s = oran[c].dropna()
    print(f"{c:28s} sıralama: {list(s.sort_values(ascending=False).index)} | "
          f"genelle aynı mı: {list(s.sort_values(ascending=False).index) == [k for k in genel_sira.sort_values().index if k in s.index]}")

dagilim = pd.crosstab(tr["loan_type"].map(LOAN_TYPE), tr["loan_purpose"].map(lambda k: LOAN_PURPOSE.get(k, k).replace("\n", " ")),
                      normalize="index") * 100
print("\nKredi türüne göre kredi amacı dağılımı (satır %):")
dagilim.round(1)

# %% [markdown]
# **Bulgu:** Genel olarak FHA (%25,1) ve Conventional (%24,8) neredeyse eşit görünüyor, fakat kredi amacına göre bakınca tablo değişiyor. **Satın almada** Conventional (%17,0), FHA'dan (%13,0) daha çok reddediliyor; **refinansman ve nakit çekmeli refinansmanda** ise FHA çok daha yüksek (%36,7 ve %44,2). Benzer şekilde VA genel olarak en düşük gruplardan, ama nakit çekmeli refinansmanda (%38,8) Conventional'ın (%31,5) üstünde. Yani sıralama amaç içinde korunmuyor: kısmi bir **Simpson etkisi** var. Sebebi kredi türleri arasında amaç dağılımının farklı olması: Conventional başvuruların %15'i yüksek retli tadilat/"diğer" amaçlı, FHA'da %1,4, VA'da %0,3. Sonuç: `loan_type`'ın etkisi tek başına yorumlanmamalı; model `loan_type` ile `loan_purpose`'u birlikte görmeli (ağaçlar bunu kendiliğinden yapar).

# %% [markdown]
# ## E. Adalet analizine hazırlık (yalnız betimleyici)
# Korunan özellikler (`PROTECTED`) **model girdisi olmaz**; burada yalnız gruplar arası ret oranları betimlenir. Notebook 6'daki adalet analizi bu gruplamayı kullanacak.
# 
# Gruplama kuralları:
# - `derived_race`: küçük gruplar (American Indian or Alaska Native, 2 or more minority races, Native Hawaiian or Other Pacific Islander, Free Form Text Only) **Diğer** altında toplanır; "Race Not Available" **Bilgi yok** olarak ayrı tutulur.
# - `derived_sex`: Erkek, Kadın, Ortak (Joint: farklı cinsiyetten ortak başvuru), Bilgi yok.
# - `applicant_age`: yaş aralıkları; `8888` (uygulanamaz) **Bilgi yok** olarak ayrı tutulur.

# %%
IRK = {"White": "Beyaz", "Black or African American": "Siyahi", "Asian": "Asyalı",
       "Joint": "Ortak (Joint)", "Race Not Available": "Bilgi yok"}
CINSIYET = {"Male": "Erkek", "Female": "Kadın", "Joint": "Ortak (Joint)", "Sex Not Available": "Bilgi yok"}
irk = tr["derived_race"].map(lambda v: IRK.get(v, "Diğer"))
cinsiyet = tr["derived_sex"].map(CINSIYET)
yas = tr["applicant_age"].replace({"8888": "Bilgi yok"})

t_irk = ret_tablosu(irk, sira=["Beyaz", "Siyahi", "Asyalı", "Ortak (Joint)", "Diğer", "Bilgi yok"])
t_cins = ret_tablosu(cinsiyet, sira=["Erkek", "Kadın", "Ortak (Joint)", "Bilgi yok"])
t_yas = ret_tablosu(yas, sira=["<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74", "Bilgi yok"])

fig, axes = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw={"width_ratios": [1.5, 1.1, 1.8]})
ret_cubuk(axes[0], t_irk, "Irk grubuna göre ret oranı", "derived_race", rot=20)
ret_cubuk(axes[1], t_cins, "Cinsiyete göre ret oranı", "derived_sex", rot=20)
ret_cubuk(axes[2], t_yas, "Yaşa göre ret oranı", "applicant_age")
fig.suptitle("Korunan gruplara göre ret oranları (yalnız betimleyici; nedensellik göstermez, train)", fontsize=12)
kaydet(fig, "adalet_ret_oranlari")
pd.concat({"ırk": t_irk, "cinsiyet": t_cins, "yaş": t_yas}).round(3)

# %% [markdown]
# Gruplar arası ret oranı farkının bir kısmı, gruplar arasında **gelir, borç/gelir, LTV ve kredi türü** dağılımlarının farklı olmasından gelebilir. Bunu görmek için her ırk grubunda bu değişkenlerin medyanları ve FHA payı karşılaştırılır. Bu tablo bir açıklama değil, yalnız karıştırıcı (confounding) değişkenlerin varlığına işarettir.

# %%
profil = tr.assign(irk=irk, fha=(tr["loan_type"] == "2")).groupby("irk").agg(
    n=("denied", "size"), ret_orani=("denied", "mean"),
    medyan_gelir=("income", "median"), medyan_dti=("debt_to_income_ratio", "median"),
    medyan_ltv=("loan_to_value_ratio", "median"), fha_payi=("fha", "mean"),
    dti_eksik=("debt_to_income_ratio", lambda s: s.isna().mean()),
).reindex(["Beyaz", "Siyahi", "Asyalı", "Ortak (Joint)", "Diğer", "Bilgi yok"])
profil.round(3)

# %% [markdown]
# **Bulgu:** Ret oranı ırk grupları arasında belirgin farklı: Asyalı %14,1, Beyaz %18,2, Siyahi %32,3, Diğer %32,4; ırk bilgisi olmayanlarda ("Bilgi yok", train'in %18'i) %30,2. Cinsiyette kadınlar (%27,8) erkeklerden (%23,3) yüksek, ortak başvurular en düşük (%17,7). Yaş arttıkça ret oranı artıyor (25–34: %17,0 → 65 ve üstü: %29). **Dikkat:** Bu farklar nedensellik göstermez. Profil tablosu, grupların kredi ile ilgili özelliklerde de farklı olduğunu gösteriyor: örneğin Siyahi başvuranların medyan geliri daha düşük (84 bin $'a karşı Beyaz 98, Asyalı 139), medyan DTI ve LTV daha yüksek, FHA payı daha büyük (%35'e karşı %20). Bu özellikler modelde girdi olduğu için, model korunan özellikleri görmese de gruplar arası fark üretebilir; bu Notebook 6'da ölçülecek. "Bilgi yok" grubunun yüksek ret oranı da ayrıca raporlanmalı.

# %% [markdown]
# ## F. Özet ve modelleme için çıkarımlar
# **Temel bulgular (train):**
# - 193.240 başvuru, ret oranı %23,73 → PR-AUC temel düzeyi ≈ 0,237; doğruluk (accuracy) tek başına kullanılmamalı.
# - Reddi en çok ayıranlar: **DTI** (>60'ta %93 ret), **kredi skoru modeli**, **gelir** (en alt dilimde %53, en üstte %13) ve **kredi amacı** (satın alma %15, tadilat/diğer ≈%49). Banka (`lei`) düzeyinde ret oranı %0–90 arasında değişiyor.
# - Faiz dar dağılımlı (ort. %6,53, std 0,89) ve en çok **kredi türü** ve **vade** ile açıklanıyor; DTI ve LTV ile ilişkisi zayıf.
# - Kredi türü ile ret ilişkisi kredi amacına göre bakınca değişiyor (kısmi Simpson etkisi).
# - Korunan gruplar arasında büyük ret farkları var, ama gruplar gelir/DTI/LTV/kredi türü bakımından da farklı.
# 
# **EDA → modelleme kararları (Notebook 4 ve 5 için öneriler):**
# 
# | Konu | Gözlem | Öneri |
# |---|---|---|
# | Çarpık sayısallar | `income`, `loan_amount`, `property_value` çarpıklık > 200 | Pipeline'da log1p (negatif gelir önce 0'a kırpılır) |
# | LTV uç değerleri | max 1.500.000; 98 satır > %200 | Sabit, alan bilgisine dayalı sınırla kırpma (ör. 0–150); yüzdelik sınırlar veriden öğrenildiği için kullanılmaz |
# | DTI | İlişki doğrusal değil (>60'ta sıçrama) | Lojistik regresyonda kategorik/One-Hot olarak denenebilir; ağaçlar için sorun değil |
# | Eksiklik | LTV, mülk değeri, DTI retlerde 2–3 kat daha sık eksik | Notebook 2 kararı geçerli: gösterge eklenmeden medyan |
# | `prepayment_penalty_term` | %99,75 boş, `intro_rate_period` ile r = 0,99 | **Karar:** DROP listesine geçer |
# | `intro_rate_period` | %97 boş; ARM ile sabit faiz arasında fark 0,08 puan | **Karar:** `has_intro_rate` ikili göstergesine çevrilir (özellikle faiz regresyonu için) |
# | Korelasyon filtresi | Gerçek |r| > 0,95 çifti yok | Filtre büyük olasılıkla bir şey çıkarmaz |
# | Kredi skoru modeli | Kod 8/12/14'te ret %55–78; bu kodlar birkaç bankada ve ikinci ipotekte toplanıyor | Sızıntı değil, karıştırıcı etki. **Karar:** ana modelde kalır, ABLATION listesine eklenir |
# | `lei` | Bankalar arası ret %0–90 | Banka bazlı GroupKFold sağlamlık testi |
# | `occupancy_type` | Ret ile neredeyse ilişkisiz (V = 0,01) | Tutulabilir, katkısı küçük beklenir |
# | Faiz | Kredi türü + vade baskın; dağılım dar | `loan_term` regresyonda kalmalı; %20 MAE hedefi zor olabilir |

# %% [markdown]
# **Kaydedilen grafikler** (`reports/figures/`):

# %%
for p in sorted(FIG_DIR.glob("nb3_*.png")):
    print(p.name)

# %% [markdown]
# **Sonraki:** Notebook 4 (Muhammet: ön işleme Pipeline'ı, temel modeller, lojistik regresyon, k-NN) ve Notebook 5 (Ram: karar ağacı, doğrusal regresyon, regresyon ağacı). Bu notebook'tan çıkan üç karar (puan tipi → ABLATION, `prepayment_penalty_term` → DROP, `intro_rate_period` → `has_intro_rate`) Notebook 4'ün PR'ında `src/columns.py`'ye işlenecek.
