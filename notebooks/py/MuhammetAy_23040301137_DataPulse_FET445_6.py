# MuhammetAy_23040301137_DataPulse_FET445_6.ipynb — otomatik dışa aktarım (.ipynb → .py)

# %% [markdown]
# # Notebook 6: Ekip karşılaştırması, adalet analizi ve sağlamlık
# **FET445 Veri Madenciliği, DataPulse** · Yazan: Muhammet Ay (23040301137)
# 
# Bu defter yeni model ayarlamaz. NB4 (Muhammet) ve NB5 (Ram) sonuçlarını tek ekip tablosunda birleştirir. En iyi modellerin test kümesindeki davranışını demografik gruplara göre inceler (adalet) ve ret modelinin görmediği bankalara genellenip genellenmediğini banka gruplu ÇD ile sınar. Hiperparametreler NB4/NB5'te yalnız train ile seçildi; test kümesi burada ayar için kullanılmaz.
# 
# ## 1. Kurulum

# %%
from pathlib import Path
import sys, json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.metrics import (average_precision_score, roc_auc_score, mean_absolute_error,
                             confusion_matrix)

from src.preprocess import get_xy
from src.protocol import RANDOM_STATE, build_pipeline, comparison_table, get_cv

RS = RANDOM_STATE
FIG_DIR = ROOT / "reports" / "figures"
pd.set_option("display.width", 220, "display.max_columns", 30)

df = pd.read_parquet(ROOT / "data" / "processed" / "hmda_ga_2024_clean.parquet")
load = lambda f: json.load(open(ROOT / "reports" / f, encoding="utf-8"))
NB4, NB5C, NB5R = load("nb4_sonuclar.json"), load("nb5_cls_sonuclar.json"), load("nb5_reg_sonuclar.json")
SEC4 = load("nb4_secimler.json")
print(df.shape, "| NB4:", len(NB4), "satır | NB5 cls:", len(NB5C), "| NB5 reg:", len(NB5R))
print("NB4 en iyi:", SEC4["BEST"], "| eşik:", SEC4["T_BEST"])

# %% [markdown]
# ## 2. Ekip tablosu (ölçüt belgesi §7, zorunlu)
# 
# İki üyenin tüm satırları aynı protokolle (aynı bölme, aynı 5 kat, aynı ölçütler) üretildi; bu yüzden doğrudan karşılaştırılabilir. Seçim yolu: Muhammet **L1** (gömülü), Ram **karşılıklı bilgi** (filtre); "Tüm öznitelikler" ortak referans. ★ = o ölçütte ekip genelinde en iyi.

# %%
def tag(rows, member, method):
    out = []
    for r in rows:
        r = dict(r)
        sel = "Tüm öznitelikler" if r["subset"].startswith(("Tüm", "Kukla")) else method
        r["model"] = f"{member} · {r['model']}"
        r["subset"] = sel
        out.append(r)
    return out

TEAM_CLS = tag(NB4, "Muhammet", "L1") + tag(NB5C, "Ram", "Karşılıklı bilgi")
_seen = set()
TEAM_CLS = [r for r in TEAM_CLS if not ((r["model"], r["subset"]) in _seen or _seen.add((r["model"], r["subset"])))]
TEAM_REG = tag(NB5R, "Ram", "Karşılıklı bilgi")
T_CLS = comparison_table(TEAM_CLS, "cls")
T_REG = comparison_table(TEAM_REG, "reg")
print("SINIFLANDIRMA (ret) — ekip tablosu"); display(T_CLS)
print("REGRESYON (faiz) — ekip tablosu"); display(T_REG)
T_CLS.to_csv(ROOT / "reports" / "nb6_ekip_tablosu_cls.csv", index=False)
T_REG.to_csv(ROOT / "reports" / "nb6_ekip_tablosu_reg.csv", index=False)

# %% [markdown]
# ## 3. En iyi modellerin yeniden kurulması
# 
# Adalet analizi için iki şampiyonu, NB4 ve NB5'te seçilen parametrelerle tüm eğitim kümesine yeniden oturtuyoruz: ret için HGB (eşik 0,68, NB4'teki OOF seçimi), faiz için RF. Test skorları NB4/NB5 ile aynı çıkmalı; bu, parametrelerin doğru taşındığını gösterir.

# %%
HGB_BEST = HistGradientBoostingClassifier(
    max_iter=500, early_stopping=True, class_weight="balanced", random_state=RS,
    learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=10)
RF_BEST = RandomForestRegressor(
    n_estimators=200, max_features=0.3, max_depth=None, min_samples_leaf=5, n_jobs=-1, random_state=RS)
T_BEST = SEC4["T_BEST"]
X, y = get_xy(df, "cls"); X_te, y_te = get_xy(df, "cls", split="test")
t0 = time.perf_counter()
cls_model = build_pipeline("cls", HGB_BEST, dense=True).fit(X, y)
p_te = cls_model.predict_proba(X_te)[:, 1]; yp_te = (p_te >= T_BEST).astype(int)
print(f"HGB test: PR-AUC {average_precision_score(y_te, p_te):.4f} | ROC-AUC {roc_auc_score(y_te, p_te):.4f}"
      f" | {time.perf_counter() - t0:.0f} sn")
Xr, yr = get_xy(df, "reg"); Xr_te, yr_te = get_xy(df, "reg", split="test")
t0 = time.perf_counter()
reg_model = build_pipeline("reg", RF_BEST).fit(Xr, yr)
r_te = reg_model.predict(Xr_te)
print(f"RF test: MAE {mean_absolute_error(yr_te, r_te):.4f} | {time.perf_counter() - t0:.0f} sn")

# %% [markdown]
# **Bulgu — yeniden kurulum.** Yeniden kurulan modeller NB4/NB5'teki test skorlarını birebir verdi: HGB PR-AUC 0,8307, ROC-AUC 0,9057; RF MAE 0,4318. Parametreler doğru taşındı; aşağıdaki adalet analizi raporlanan şampiyon modellerle yapılıyor.

# %% [markdown]
# ## 4. Adalet analizi (korunan gruplar)
# 
# Irk, etnik köken, cinsiyet ve yaş modele girdi olarak **verilmedi**; ama başka değişkenler (gelir, bölge, banka) üzerinden dolaylı etki olabilir. Bu yüzden test kümesinde gruplara göre şunlara bakıyoruz: gerçek ve tahmini ret oranı, FPR (aslında onaylanmış ama "ret" denen), FNR (aslında ret edilmiş ama kaçırılan), grup içi PR-AUC; faiz modelinde grup başına MAE. 300'den küçük gruplar "Diğer" altında toplandı.

# %%
TE = df[df["split"] == "test"].reset_index(drop=True)
TE_R = df[(df["split"] == "test") & df["in_regression"]].reset_index(drop=True)
assert len(TE) == len(y_te) and len(TE_R) == len(yr_te)
def group_col(s, min_n=300):
    s = s.fillna("Bilinmiyor").astype(str)
    small = s.value_counts()[lambda v: v < min_n].index
    return s.where(~s.isin(small), "Diğer (küçük gruplar)")
def fairness_cls(col):
    g = group_col(TE[col]); rows = []
    for k in g.unique():
        m = (g == k).values; yt, yp = y_te.values[m], yp_te[m]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        rows.append({"grup": k, "n": m.sum(), "gerçek ret oranı": yt.mean(), "tahmini ret oranı": yp.mean(),
                     "duyarlılık (TPR)": tp / max(tp + fn, 1), "yanlış pozitif oranı (FPR)": fp / max(fp + tn, 1),
                     "yanlış negatif oranı (FNR)": fn / max(fn + tp, 1),
                     "PR-AUC": average_precision_score(yt, p_te[m]) if 0 < yt.sum() < len(yt) else np.nan})
    return pd.DataFrame(rows).sort_values("n", ascending=False).round(3)
def fairness_reg(col):
    g = group_col(TE_R[col]); err = np.abs(yr_te.values - r_te)
    return (pd.DataFrame({"grup": g, "hata": err, "faiz": yr_te.values}).groupby("grup")
            .agg(n=("hata", "size"), ort_faiz=("faiz", "mean"), MAE=("hata", "mean"))
            .sort_values("n", ascending=False).round(3))
FAIR = {}
for col in ["derived_race", "derived_ethnicity", "derived_sex", "applicant_age"]:
    FAIR[col] = fairness_cls(col)
    print(f"\n=== {col} — ret modeli (HGB, eşik {T_BEST}) ==="); display(FAIR[col])
    print(f"=== {col} — faiz modeli (RF) ==="); display(fairness_reg(col))
d = FAIR["derived_race"].set_index("grup")[["yanlış pozitif oranı (FPR)", "yanlış negatif oranı (FNR)"]]
ax = d.plot.barh(figsize=(8, 4.5), color=["#f47230", "#257de0"])
ax.set_xlabel("Oran (test kümesi)"); ax.set_ylabel("")
ax.set_title(f"Ret modeli hata oranları: ırk gruplarına göre (HGB, eşik {T_BEST})")
plt.tight_layout(); plt.savefig(FIG_DIR / "nb6_adalet_irk.png", dpi=150); plt.show()

# %% [markdown]
# **Bulgu — adalet analizi.**
# - **Genel eğilim:** Eşik 0,68'de model her grupta gerçekte olandan biraz daha az ret tahmin ediyor. Yani hatalarının çoğu "ret edileni kaçırmak" yönünde: FNR 0,26–0,41, FPR 0,01–0,09.
# - **Irk:** Siyah başvuranlarda FPR 0,071, beyazlarda 0,039. Onaylanacak bir Siyah başvuranın yanlışlıkla "ret" damgası yeme oranı yaklaşık 1,8 kat. Gerçek ret oranları da farklı (0,319 ile 0,183), model bu farkı büyük ölçüde yeniden üretiyor (tahmini 0,266 ile 0,148). En yüksek FNR Asyalılarda (0,411): bu gruptaki retlerin %41'ini kaçırıyor. Grup içi PR-AUC 0,78–0,89 arasında; model ret oranı yüksek gruplarda sıralamayı daha iyi yapıyor.
# - **Cinsiyet:** Kadınlarda FPR 0,059, erkeklerde 0,047. Ortak başvurularda (Joint) ret oranı en düşük (0,175) ve model bu grupta en çok kaçırıyor (FNR 0,393).
# - **Yaş:** FPR yaşla düzenli artıyor: 25–34 yaşta 0,026, 65–74'te 0,085, 74 üstünde 0,083. Yaşlı başvuranların gerçek ret oranı da daha yüksek (0,30 ile 0,17).
# - **Faiz modeli:** Grup başına MAE dar bir aralıkta (0,41–0,45). En yüksek Siyah başvuranlarda (0,452), en düşük 25 yaş altında (0,410). Faiz tahmininde belirgin bir grup eşitsizliği görülmüyor. "Diğer" satırları 8–31 kişilik, yorumlanmadı.
# - **Not:** Korunan değişkenler modele verilmedi, buna rağmen gruplar arası farklar var. Bu farkların bir kısmı gerçek ret oranlarındaki farktan geliyor. Model gelir, borç oranı ve banka gibi değişkenler üzerinden bu örüntüyü öğreniyor. Bu analiz yalnızca bir ölçüm, nedensel bir ayrımcılık iddiası değil.

# %% [markdown]
# ## 5. Banka gruplu çapraz doğrulama (GroupKFold)
# 
# NB2'de tek başına en güçlü değişkenin banka kimliği (`lei`, AUC 0,80) olduğunu görmüştük. Tabakalı katlamada aynı banka hem eğitimde hem doğrulamada yer alır, bu yüzden skor iyimser çıkabilir. Burada her bankayı tek bir kata koyarak modelin **hiç görmediği bankalara** genellemesini ölçüyoruz.

# %%
groups = X["lei"].fillna("NA").astype(str).values
print("Train'deki banka sayısı:", len(np.unique(groups)))
t0 = time.perf_counter()
pipe = build_pipeline("cls", HGB_BEST, dense=True)
gk = cross_validate(pipe, X, y, cv=GroupKFold(n_splits=5), groups=groups,
                    scoring={"PR-AUC": "average_precision", "ROC-AUC": "roc_auc"})
nb4_best = next(r for r in NB4 if r["model"] == "HistGradientBoosting" and r["subset"] == "Tüm öznitelikler")
print(pd.DataFrame({
    "Katlama": ["Tabakalı 5 kat (NB4)", "Banka gruplu 5 kat (GroupKFold)"],
    "PR-AUC": [f"{nb4_best['PR-AUC_mean']:.4f} ± {nb4_best['PR-AUC_sd']:.4f}",
               f"{gk['test_PR-AUC'].mean():.4f} ± {gk['test_PR-AUC'].std():.4f}"],
    "ROC-AUC": [f"{nb4_best['ROC-AUC_mean']:.4f} ± {nb4_best['ROC-AUC_sd']:.4f}",
                f"{gk['test_ROC-AUC'].mean():.4f} ± {gk['test_ROC-AUC'].std():.4f}"]}).to_string(index=False))
print("Kat PR-AUC'leri:", np.round(gk["test_PR-AUC"], 4), f"| {time.perf_counter() - t0:.0f} sn")

# %% [markdown]
# **Bulgu — banka gruplu doğrulama.** Eğitim kümesinde 780 banka var. Bankalar katlar arasında ayrılınca HGB'nin PR-AUC'si 0,829 ± 0,003'ten **0,725 ± 0,070**'e, ROC-AUC'si 0,904'ten 0,854'e düşüyor. Katlar arası oynaklık da 20 kattan fazla artıyor (en kötü kat 0,595, en iyi kat 0,804). Yani tabakalı skorun bir kısmı, modelin aynı bankanın ret alışkanlığını eğitimde görmesinden geliyor. Model hiç görmediği bir bankada daha zayıf çalışıyor. Rapordaki ana skor tabakalı katlama ile verildi, çünkü kullanım senaryosu bu: aynı bankaların yeni başvuruları. Ancak yeni bir bankaya genelleme için gerçekçi beklenti PR-AUC ≈ 0,73'tür. Bu sınırlılık raporda belirtilecek.

# %% [markdown]
# ## 6. Permütasyon önemi (HGB, test kümesi)
# 
# Hangi girdilerin modele gerçekten katkı verdiğini ölçüyoruz: bir sütunun değerleri karıştırılınca PR-AUC ne kadar düşüyor? Ağaçların safsızlık önemi yerine permütasyon önemi kullanıyoruz (Hafta 11–12), çünkü çok kategorili sütunları kayırmaz. Hız için testten 10.000 satırlık bir örneklem, 5 tekrar.

# %%
from sklearn.inspection import permutation_importance
idx = X_te.sample(10_000, random_state=RS).index
t0 = time.perf_counter()
pi = permutation_importance(cls_model, X_te.loc[idx], y_te.loc[idx], scoring="average_precision",
                            n_repeats=5, random_state=RS, n_jobs=-1)
PI = (pd.DataFrame({"sütun": X_te.columns, "PR-AUC düşüşü": pi.importances_mean, "ss": pi.importances_std})
      .sort_values("PR-AUC düşüşü", ascending=False).round(4).reset_index(drop=True))
print(f"{time.perf_counter() - t0:.0f} sn"); display(PI.head(15))
top = PI.head(15).iloc[::-1]
ax = top.plot.barh(x="sütun", y="PR-AUC düşüşü", xerr="ss", legend=False, figsize=(8, 5), color="#257de0")
ax.set_xlabel("PR-AUC düşüşü (karıştırınca)"); ax.set_ylabel("")
ax.set_title("Permütasyon önemi: ilk 15 girdi (HGB, test örneklemi)")
plt.tight_layout(); plt.savefig(FIG_DIR / "nb6_permutasyon_onemi.png", dpi=150); plt.show()

# %% [markdown]
# **Bulgu — permütasyon önemi.** Modelin en büyük dayanağı **borç/gelir oranı (DTI)**: karıştırılınca PR-AUC 0,313 düşüyor. Bu, kredi değerlendirmesinde DTI'nın temel ret kriteri olmasıyla uyumlu. İkinci sırada **banka kimliği (`lei`, 0,134)** var. Bu sonuç bölüm 5'teki bulguyu destekliyor: model bankaların ret alışkanlıklarını öğreniyor, görülmemiş bankada skor bu yüzden düşüyor. Ardından kredi amacı (0,092), kredi türü (0,076) ve LTV (0,051) geliyor. Gelir (0,012) ve kredi tutarı (0,015) tek başına küçük katkı veriyor, çünkü etkileri büyük ölçüde DTI ve LTV içinde. İlk 5 girdi dışındakilerin katkısı küçük. Bu da L1 seçiminin 31 öznitelik atıp skor kaybetmemesiyle tutarlı. Önemli girdiler arasında ırk, cinsiyet ve yaş için vekil olabilecek bir sütun yok (`county_code` 0,0015).

# %% [markdown]
# ## 7. Hata analizi
# 
# Model nerede yanılıyor? Test kümesinde eşik 0,68 ile karışıklık matrisine, ardından en önemli iki girdiye (DTI ve kredi amacı) göre hata oranlarına bakıyoruz.

# %%
cm = confusion_matrix(y_te, yp_te)
print(pd.DataFrame(cm, index=["gerçek: onay", "gerçek: ret"], columns=["tahmin: onay", "tahmin: ret"]))
for col in ["debt_to_income_ratio", "loan_purpose"]:
    print(f"\n=== {col} ==="); display(fairness_cls(col))

# %% [markdown]
# **Bulgu — hata analizi.** Test kümesinde (eşik 0,68) 9.463 başvuru ret tahmin edildi. Bunların 7.657'si gerçekten ret (kesinlik %81). Gerçek retlerin 3.806'sı kaçırıldı (duyarlılık %67). 36.848 onaylı başvurunun yalnızca 1.733'üne yanlışlıkla "ret" dendi (FPR %4,7).
# - **DTI:** Hatalar belirli bir bölgede toplanıyor. DTI > %60 grubunda ret oranı %93,5; model burada neredeyse kusursuz (PR-AUC 0,994). Bu bölgedeki FPR'nin yüksek olması (0,755) önemsiz, çünkü o gruptaki onaylı başvuru sayısı çok az. Asıl zor bölge **%36–49 aralığı**: ret oranı %13–17, model retlerin %48–63'ünü kaçırıyor, grup içi PR-AUC 0,47–0,71. Bu aralıkta DTI tek başına karar vermeye yetmiyor, ret nedenleri (kredi geçmişi, teminat vb.) veride yok. DTI'sı bilinmeyen başvurular (%38 ret) ise kolay ayrılıyor (PR-AUC 0,933).
# - **Kredi amacı:** Konut alımında (1) ret oranı %15, FPR en düşük (0,022). Tadilat (2) ve diğer (4) amaçlı başvurularda ret oranı %46–49; model bunları daha iyi sıralıyor (PR-AUC ≈ 0,90), ama yanlış ret de daha sık (FPR 0,14–0,16).
# - **Sonuç:** Modelin zayıf noktası, "sınırda" başvurular, yani orta DTI'lı konut alımları. Buradaki hataların bir kısmı verinin sınırından geliyor: HMDA'da kredi puanının kendisi yok.

# %% [markdown]
# ## 8. Ablasyon
# 
# Üç tartışmalı karar, HGB ve aynı 5 katla test ediliyor: (a) **banka kimliği (`lei`) çıkarılırsa** ne kaybedilir? (b) **bölgesel azınlık oranı vekili** (`tract_minority_population_percent`, ana modelden adalet gerekçesiyle çıkarılmıştı) eklenirse ne kazanılır? (c) **kredi puanı modeli tipi** çıkarılırsa ne olur?

# %%
cv = get_cv("cls")
ABL = [("Ana model (NB4)", {}),
       ("− banka kimliği (lei)", {"extra_drop": ("lei",)}),
       ("+ bölgesel azınlık vekili", {"use_proxy": True}),
       ("− kredi puanı tipi", {"extra_drop": ("applicant_credit_score_type",)})]
rows = []
for name, kw in ABL:
    t0 = time.perf_counter()
    Xa, ya = get_xy(df, "cls", **kw)
    r = cross_validate(build_pipeline("cls", HGB_BEST, dense=True, **kw), Xa, ya, cv=cv,
                       scoring={"PR-AUC": "average_precision", "ROC-AUC": "roc_auc"})
    rows.append({"Senaryo": name, "PR-AUC ÇD": f"{r['test_PR-AUC'].mean():.4f} ± {r['test_PR-AUC'].std():.4f}",
                 "ROC-AUC ÇD": f"{r['test_ROC-AUC'].mean():.4f} ± {r['test_ROC-AUC'].std():.4f}",
                 "fark (PR-AUC)": r["test_PR-AUC"].mean(), "sn": round(time.perf_counter() - t0)})
    print(name, "bitti")
ABL_T = pd.DataFrame(rows)
ABL_T["fark (PR-AUC)"] = (ABL_T["fark (PR-AUC)"] - ABL_T["fark (PR-AUC)"].iloc[0]).round(4)
display(ABL_T)

# %% [markdown]
# **Bulgu — ablasyon.**
# - **Banka kimliği (`lei`) çıkarılınca** PR-AUC 0,829'dan 0,799'a düşüyor (−0,030). Tek bir sütun için en büyük kayıp bu; permütasyon önemindeki ikinci sırayla tutarlı. Kayıp, GroupKFold'daki düşüşten (−0,104) çok daha küçük. Sebebi şu: bu sütun çıkarılsa bile, model görmediği bankada bankaya özgü başka örüntüleri de kaçırıyor. `lei` ana modelde kalıyor, çünkü kullanım senaryosu bilinen bankaların yeni başvuruları.
# - **Bölgesel azınlık vekili eklenince** kazanç +0,0004. Bu, katlar arası standart sapmanın (0,003) çok altında. Adalet gerekçesiyle bu sütunu çıkarma kararımız performans kaybı yaratmıyor; NB4'teki lojistik regresyon sonucu (±0) burada da doğrulandı.
# - **Kredi puanı modeli tipi çıkarılınca** kayıp −0,002, gürültü sınırında. Sütun sızıntı değil ve küçük de olsa katkı veriyor, modelde kalıyor.

# %% [markdown]
# ## 9. Sonuç
# 
# 1. **Ekipte en iyi ret modeli** HistGradientBoosting (tüm öznitelikler): PR-AUC ÇD 0,829 ± 0,003, test 0,831, ROC-AUC 0,906. Kuklaya göre (0,237) 3,5 kat. **Faiz için en iyi model** rastgele orman: MAE 0,432. Kuklaya göre %30 daha düşük; HGB aynı skoru 16 kat hızlı veriyor.
# 2. **Öznitelik seçimi** (L1 ve karşılıklı bilgi) skoru artırmadı. Bilgi az sayıda güçlü girdide toplanmış: DTI, banka, kredi amacı, kredi türü, LTV.
# 3. **Adalet:** Korunan değişkenler modele verilmedi, buna rağmen yanlış ret oranı Siyah başvuranlarda (0,071) beyazlardan (0,039) yüksek ve yaşla artıyor. Bu farklar büyük ölçüde gruplar arasındaki gerçek ret oranı farklarını yansıtıyor. Faiz modelinde belirgin grup farkı yok.
# 4. **Genelleme sınırı:** Görülmemiş bankalarda PR-AUC 0,725'e düşüyor. Model banka alışkanlıklarına dayanıyor (`lei` ablasyonu: −0,030).
# 5. **Hata kaynağı:** Model DTI %36–49 bandındaki sınırda başvurularda zorlanıyor. HMDA'da kredi puanının kendisi ve ret nedenleri (bunlar sızıntı olurdu) yok; bu da üst sınırı belirliyor.

# %% [markdown]
# ## 8b. Eşli karşılaştırma: farklar anlamlı mı?
# 
# Tablodaki farklar küçük olabilir, bu yüzden "HGB gerçekten daha mı iyi, yoksa şans mı?" sorusunu test ediyoruz. Tüm modeller aynı 5 katta değerlendirildiği için kat başına farkları eşleştirebiliriz. Katlar aynı eğitim verisini paylaştığından sıradan t-testi fazla iyimser olur. Bu yüzden Nadeau–Bengio düzeltmesini kullanıyoruz: varyans (1/k + n_test/n_train) ile çarpılıyor (5 katta 1/5 + 1/4). Serbestlik derecesi k−1 = 4, eşik α = 0,05.

# %%
from scipy import stats
def folds(rows, model, subset, metric):
    return np.array(next(r for r in rows if r["model"] == model and r["subset"] == subset)[f"{metric}_folds"])
def corrected_ttest(a, b, test_train_ratio=1/4):
    d = a - b; k = len(d)
    t = d.mean() / np.sqrt((1 / k + test_train_ratio) * d.var(ddof=1))
    return d.mean(), t, 2 * stats.t.sf(abs(t), k - 1)
TUM = "Tüm öznitelikler"
P = "PR-AUC"
hgb = folds(NB4, "HistGradientBoosting", TUM, P)
rf_m = folds(NB4, "Rastgele orman", "L1 seçimi", P)
bag = folds(NB5C, "Bagging (karar ağacı)", TUM, P)
rf_r = folds(NB5R, "Rastgele orman", TUM, "MAE")
hgb_r = folds(NB5R, "HistGradientBoosting", TUM, "MAE")
pairs = [("Ret: HGB − RF (Muhammet, L1)", hgb, rf_m, P),
         ("Ret: HGB − Bagging (Ram)", hgb, bag, P),
         ("Ret: RF (L1) − Bagging", rf_m, bag, P),
         ("Faiz: RF − HGB (Ram)", rf_r, hgb_r, "MAE")]
rows = []
for name, a, b, m in pairs:
    diff, t, p = corrected_ttest(a, b)
    rows.append({"Karşılaştırma": name, "ölçüt": m, "ort. fark": round(diff, 4),
                 "kat farkları": np.round(a - b, 4), "t": round(t, 2), "p": round(p, 4),
                 "anlamlı (α=0,05)": "evet" if p < 0.05 else "hayır"})
TT = pd.DataFrame(rows); display(TT)
TT.to_csv(ROOT / "reports" / "nb6_esli_ttest.csv", index=False)

# %% [markdown]
# **Bulgu — eşli karşılaştırma.** HGB hem Muhammet'in rastgele ormanından (+0,0135, t = 11,7, p = 0,0003) hem Ram'in Bagging'inden (+0,0111, t = 19,2, p < 0,0001) anlamlı olarak daha iyi. Üstelik beş katın beşinde de önde. Rastgele orman ile Bagging arasındaki fark (−0,0024, p = 0,15) anlamlı değil, yani iki üyenin ikinci en iyi modelleri istatistiksel olarak eşdeğer. Faizde rastgele ormanın MAE avantajı (−0,0009, p = 0,08) anlamlı değil. HGB aynı doğrulukta 16 kat daha hızlı olduğu için pratikte o da tercih edilebilir. Not: 5 katla testin gücü düşük, "anlamlı değil" sonucu "kesin eşit" demek değil.

# %%

