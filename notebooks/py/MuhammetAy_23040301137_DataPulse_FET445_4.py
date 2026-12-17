# MuhammetAy_23040301137_DataPulse_FET445_4.ipynb — otomatik dışa aktarım (.ipynb → .py)

# %% [markdown]
# # Notebook 4: Ön işleme Pipeline'ı, temel modeller, lojistik regresyon ve k-NN
# **FET445 Veri Madenciliği, DataPulse** · Yazan: Muhammet Ay (23040301137)
# 
# Girdi: Notebook 2'nin `data/processed/hmda_ga_2024_clean.parquet` dosyası. Ortak ön işleme `src/preprocess.py` içinde (Ram'in Notebook 5'i de aynı dosyayı kullanır). Yalnız `split == "train"` kullanılır.

# %%
from pathlib import Path
import sys, time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import cross_validate, cross_val_predict
from sklearn.metrics import (precision_recall_curve, roc_curve, f1_score,
                             balanced_accuracy_score, average_precision_score, roc_auc_score)
from sklearn.calibration import CalibrationDisplay

from src.preprocess import get_xy
from src.protocol import (RANDOM_STATE, TUNE_N, METRICS, get_cv, tuning_sample, tune,
                          build_pipeline, evaluate, add_test, comparison_table,
                          results_frame, score)

RS = RANDOM_STATE
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200, "display.max_columns", 30)

df = pd.read_parquet(ROOT / "data" / "processed" / "hmda_ga_2024_clean.parquet")
X, y = get_xy(df, "cls")            # yalnız train; vekil ve sızıntı sütunları yok
print("train:", X.shape, "| ret oranı:", round(y.mean(), 4))
print("girdi sütunları:", list(X.columns))

# %% [markdown]
# **Sonuç:** `train: (193240, 32) | ret oranı: 0.2373`. 32 sütun = Notebook 2'nin aday girdileri eksi `CLS_EXCLUDE` (`loan_term`, `aus-1`), vekil (`tract_minority_population_percent`) ve 12.12'de sızıntı bulunan iki alan (`initially_payable_to_institution`, `preapproval`).

# %% [markdown]
# ## 2. Ortak protokol
# 
# `src/protocol.py` iki üyenin aynı katları ve aynı ölçütleri kullanmasını sağlar. Ölçüt seçiminin gerekçesi:
# 
# - **PR-AUC (birincil):** pozitif sınıf (ret) azınlıkta (%23,7) ve kaçırılması maliyetli. PR-AUC eşikten bağımsızdır ve kukla modelin skoru ret oranına eşittir (≈ 0,237); "temelin ne kadar üstündeyiz" doğrudan okunur.
# - **ROC-AUC:** sıralama kalitesi; literatürle karşılaştırma için.
# - **F1 makro** ve **dengeli doğruluk:** iki sınıfı eşit ağırlıkla ölçer; hep çoğunluk sınıfını söyleyen model yüksek skor alamaz. Bu ikisi eşik ister; protokolde 0,5 kullanılır (`class_weight="balanced"` ile eğitilen modellerde makul). Eşik seçimi ayrıca bölüm 8'de yalnız train OOF tahminlerinden yapılır.
# 
# Tablodaki **aşırı öğrenme farkı** = eğitim katı PR-AUC − ÇD PR-AUC (pozitif = eğitimde daha iyi).

# %%
CV = get_cv("cls")
RESULTS = []          # karşılaştırma tablosunun satırları
PIPES = {}            # (model, alt küme) -> ayarlanmış Pipeline

def run(pipe, model, subset, **kw):
    PIPES[(model, subset)] = pipe
    RESULTS.append(evaluate(pipe, X, y, "cls", model=model, subset=subset, **kw))

print(CV, "| ölçütler:", METRICS["cls"])

# %% [markdown]
# ## 3. Kukla model

# %%
run(build_pipeline("cls", DummyClassifier(strategy="most_frequent")),
    "Kukla (most_frequent)", "Tüm öznitelikler")

# %% [markdown]
# Kukla model her başvuruya "onay" der ve hepsine aynı olasılığı verir: PR-AUC = ret oranı, ROC-AUC = 0,5, dengeli doğruluk = 0,5. Her model bu alt sınırı geçmelidir.

# %% [markdown]
# ## 4. Öznitelik seçimi: L1 (gömülü yöntem)
# 
# **Neden L1?** Ortak ön işlemeden sonra 159 öznitelik var ve çoğu One-Hot sütunu (banka, ilçe, MSA, kodlu alanlar). L1 cezası, ret kararına katkısı olmayan sütunların katsayısını tam sıfıra indirir; `SelectFromModel` sıfır olmayanları tutar. Seçim modelle birlikte öğrenildiği için *gömülü* bir yöntemdir. Pipeline içinde olduğundan her ÇD katında yalnız o katın eğitim kısmından öğrenilir (sızıntı yok). Ram filtre yöntemi (karşılıklı bilgi) kullanıyor; böylece ekip iki farklı seçim yolunu karşılaştırabilir.
# 
# **Ceza gücü (C):** küçük C = daha güçlü ceza = daha az öznitelik. C, train'den alınan 50.000 satırlık alt örneklemde (3 kat) seçilir: en yüksek PR-AUC'nin bir standart sapma içinde kalan **en küçük C** (en az öznitelik; "1-SE kuralı").

# %%
def l1_selector(C):
    return SelectFromModel(LogisticRegression(l1_ratio=1, solver="liblinear", C=C,
                                              class_weight="balanced", random_state=RS))

Xs, ys = tuning_sample(X, y, "cls", TUNE_N)
rows = []
for C in [0.0005, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]:
    pipe = build_pipeline("cls", LogisticRegression(class_weight="balanced", max_iter=3000),
                          selector=l1_selector(C))
    r = cross_validate(pipe, Xs, ys, cv=get_cv("cls", 3), scoring="average_precision",
                       return_estimator=True)
    rows.append({"C": C, "PR-AUC": r["test_score"].mean(), "ss": r["test_score"].std(),
                 "öznitelik": np.mean([e[-1].n_features_in_ for e in r["estimator"]])})
sel_curve = pd.DataFrame(rows)
best = sel_curve.loc[sel_curve["PR-AUC"].idxmax()]
C_SEL = sel_curve.loc[sel_curve["PR-AUC"] >= best["PR-AUC"] - best["ss"], "C"].min()
print(sel_curve.round(4).to_string(index=False))
print("Seçilen C_SEL =", C_SEL)

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.errorbar(sel_curve["C"], sel_curve["PR-AUC"], yerr=sel_curve["ss"], marker="o", color="#257de0")
ax1.set_xscale("log"); ax1.set_xlabel("L1 ceza parametresi C (log ölçek)")
ax1.set_ylabel("PR-AUC (3 kat ort. ± ss)", color="#257de0")
ax2 = ax1.twinx(); ax2.plot(sel_curve["C"], sel_curve["öznitelik"], marker="s", color="#f47230")
ax2.set_ylabel("Seçilen öznitelik sayısı", color="#f47230")
ax1.axvline(C_SEL, ls="--", color="gray")
ax1.set_title("L1 seçimi: ceza gücüne göre PR-AUC ve öznitelik sayısı (train alt örneklemi)")
fig.tight_layout(); fig.savefig(FIG_DIR / "nb4_l1_secim.png", dpi=150); plt.show()

# %% [markdown]
# **Bulgu:** Ceza güçlendikçe (C küçüldükçe) öznitelik sayısı hızla düşüyor, PR-AUC ise C ≈ 0,03'e kadar korunuyor. C = 1'de 133 öznitelikle 0,6886, C = 0,1'de ~105 öznitelikle 0,6884; C = 0,01'de (~32 öznitelik) 0,666'ya, C ≤ 0,001'de 0,556'ya iniyor. 1-SE kuralı C = 0,1'i seçti: en iyi skordan ayırt edilemeyen en seyrek model. Bu grafik, seçilen alt kümenin performans kaybı olmadan öznitelik sayısını azalttığını gösterir.

# %%
# Seçilen öznitelikler (raporlama için: seçici tam train'e bir kez uydurulur; test kullanılmaz)
_p = build_pipeline("cls", LogisticRegression(class_weight="balanced", max_iter=3000),
                    selector=l1_selector(C_SEL)).fit(X, y)
names = _p.named_steps["pre"].get_feature_names_out()
SELECTED = list(names[_p.named_steps["sel"].get_support()])
print(f"Tam train: {len(names)} öznitelikten {len(SELECTED)} tanesi seçildi.")
print(pd.Series(SELECTED).str.split("__").str[0].value_counts().rename("ön işleme grubu").to_string())
print(SELECTED)

# %% [markdown]
# **Bulgu:** Tam train'de L1, 159 öznitelikten **125**'ini tuttu (34 sütun elendi). Tutulanlar: 3 log + 1 LTV + 7 sayısal + 2 türetilmiş göstergenin tamamına yakını, en büyük 50 bankanın 47'si (`lei`) ve 65 kategorik düzey. Elenenler çoğunlukla seyrek veya bilgi taşımayan kategorik düzeyler; `tract_population` gibi birkaç sayısal sütun da düştü. Banka sütunlarının neredeyse tamamının kalması, ret kararında bankanın güçlü bir etken olduğunu gösteriyor (Notebook 2: `lei` tek başına ROC-AUC 0,803); GroupKFold sağlamlık testi Notebook 6'da.

# %% [markdown]
# ## 5. Temel model 1: lojistik regresyon
# 
# Izgara: C ∈ {0,01; 0,1; 1; 10} × ceza ∈ {L2 (`l1_ratio=0`), L1 (`l1_ratio=1`)}; `solver="liblinear"`, `class_weight="balanced"`. Ayar (50.000 satır, 3 kat) her öznitelik kümesi için ayrı yapılır; seçilen ayarla ortak 5 katta tam train değerlendirilir.

# %%
LR_GRID = {"model__C": [0.01, 0.1, 1, 10], "model__l1_ratio": [0, 1]}
lr = lambda: LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=3000, random_state=RS)

for subset, sel in [("Tüm öznitelikler", None), ("L1 seçimi", l1_selector(C_SEL))]:
    pipe = build_pipeline("cls", lr(), selector=sel)
    s = tune(pipe, LR_GRID, X, y, "cls", n_jobs=-1)
    if subset == "Tüm öznitelikler":
        LR_SEARCH = s
    run(pipe.set_params(**s.best_params_), "Lojistik regresyon", subset)

# %% [markdown]
# **Bulgu:** Ayar her iki kümede de L2 ceza ve C = 0,1'i seçti. ÇD PR-AUC: tüm özniteliklerle 0,6903 ± 0,0028, L1 seçimiyle 0,6902 ± 0,0028 (ortalama 128 öznitelik). Fark ss'nin çok altında: L1 seçimi performans kaybı olmadan öznitelikleri %20 azaltıyor. Kukla modele (0,237) göre PR-AUC yaklaşık 2,9 kat; eğitim–ÇD farkı +0,001, yani doğrusal model aşırı öğrenmiyor. Seçimli kümenin kat başı eğitim süresi daha uzun (17,4 sn / 5,6 sn), çünkü seçici her katta ayrıca bir L1 modeli eğitiyor.

# %%
# Doğrulama eğrisi (W9): C ve ceza türüne göre PR-AUC (tüm öznitelikler, ayar alt örneklemi)
cvr = pd.DataFrame(LR_SEARCH.cv_results_)
fig, ax = plt.subplots(figsize=(6, 4))
for l1r, lab, col in [(0, "L2", "#257de0"), (1, "L1", "#f47230")]:
    d = cvr[cvr["param_model__l1_ratio"] == l1r]
    ax.errorbar(d["param_model__C"].astype(float), d["mean_test_score"], yerr=d["std_test_score"],
                marker="o", label=lab, color=col)
ax.set_xscale("log"); ax.set_xlabel("C (log ölçek)"); ax.set_ylabel("PR-AUC (3 kat ort. ± ss)")
ax.set_title("Lojistik regresyon doğrulama eğrisi"); ax.legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "nb4_lr_dogrulama_egrisi.png", dpi=150); plt.show()

# Odds oranları: en iyi LR (tüm öznitelikler) tam train'e uydurulur
_lr_fit = PIPES[("Lojistik regresyon", "Tüm öznitelikler")].fit(X, y)
coef = pd.Series(_lr_fit.named_steps["model"].coef_[0],
                 index=_lr_fit.named_steps["pre"].get_feature_names_out())
odds = np.exp(coef).sort_values()
print("Reddi en çok AZALTAN 10 öznitelik (odds oranı < 1):"); print(odds.head(10).round(3).to_string())
print("\nReddi en çok ARTIRAN 10 öznitelik (odds oranı > 1):"); print(odds.tail(10)[::-1].round(3).to_string())

# %% [markdown]
# **Bulgu:** Doğrulama eğrisi C ≥ 0,1'de düzleşiyor; güçlü cezada (C = 0,01) L1, L2'den belirgin biçimde kötü (0,661 / 0,682), çünkü bilgi taşıyan sütunları da sıfırlıyor. Odds oranlarında en uç 20 değerin 19'u banka (`lei`) sütunu: bazı bankalarda ret odds'u referansa göre 13 kat yüksek, bazılarında 0,09 kat. Banka dışında en güçlü etki `loan_purpose = 1` (satın alma kredisi; odds 0,30, ret olasılığı daha düşük). Banka etkisinin bu kadar baskın olması, modelin kısmen "hangi banka" bilgisini öğrendiğini gösteriyor; bu yüzden Notebook 6'da banka gruplu GroupKFold sağlamlık testi yapılacak. Sayısal öznitelikler ölçeklendiği için odds oranı "1 ss artış" içindir; odds oranı nedensellik göstermez.

# %% [markdown]
# ## 6. Temel model 2: k-NN
# 
# k-NN mesafeye dayanır; tüm sayısal sütunlar ortak ön işlemede ölçeklendi. Hesap hızı için ön işleme çıktısı yoğun (dense) matrise çevrilir. k-NN'de `class_weight` yoktur; dengesizlik eşikten bağımsız PR-AUC/ROC-AUC'yi etkilemez, ama 0,5 eşiğindeki F1/dengeli doğruluk düşük çıkabilir (sınırlılık olarak yazılır). Izgara: k ∈ {15, 51, 101, 201}, ağırlık ∈ {eşit, mesafe}.

# %%
KNN_GRID = {"model__n_neighbors": [15, 51, 101, 201], "model__weights": ["uniform", "distance"]}
for subset, sel in [("Tüm öznitelikler", None), ("L1 seçimi", l1_selector(C_SEL))]:
    pipe = build_pipeline("cls", KNeighborsClassifier(n_jobs=-1), selector=sel, dense=True)
    s = tune(pipe, KNN_GRID, X, y, "cls")
    run(pipe.set_params(**s.best_params_), "k-NN", subset)

# %% [markdown]
# **Bulgu:** Ayar her iki kümede de k = 51 ve mesafe ağırlığını seçti. ÇD PR-AUC: tüm özniteliklerle 0,7307 ± 0,0028, L1 seçimiyle 0,7334 ± 0,0033 (128 öznitelik). k-NN, lojistik regresyonu (0,690) yaklaşık 0,04 geçiyor; bu, ret kararının doğrusal olmayan, yerel örüntüler (benzer banka–bölge–kredi profilleri) içerdiğini gösteriyor. L1 seçimi k-NN'de küçük bir kazanç sağlıyor (+0,003, yaklaşık bir ss): gereksiz boyutların atılması mesafe hesabını iyileştiriyor. Tam train ÇD skoru ayar alt örneklemindekinden (~0,70) yüksek; k-NN daha çok komşu veriyle iyileşiyor. Aşırı öğrenme farkı (+0,27) yorumlanmaz: `weights="distance"` ile her eğitim noktası kendisinin en yakın komşusu olduğundan eğitim skoru tanım gereği 1'dir. k-NN'nin eğitimi hızlı, tahmini yavaştır (5 kat için 4,5–5 dk).

# %% [markdown]
# ## 7. Topluluk modelleri: rastgele orman ve HistGradientBoosting
# 
# - **Rastgele orman (bagging + rastgele öznitelik):** çok sayıda derin ağacın ortalaması; varyansı düşürür. `class_weight="balanced_subsample"`, 200 ağaç.
# - **HistGradientBoosting (artırma):** sığ ağaçlar sırayla öncekilerin hatasını düzeltir; büyük tablolarda hızlıdır. `class_weight="balanced"`, erken durdurma (her eğitim katının kendi %10'luk iç doğrulama kısmıyla). Seyrek girdi kabul etmediği için ön işleme çıktısı yoğun matrise çevrilir.
# 
# Ayar `RandomizedSearchCV` ile (50.000 satır, 3 kat; RF 8, HGB 10 aday).

# %%
RF_GRID = {"model__max_depth": [None, 15, 25], "model__min_samples_leaf": [1, 5, 20, 50],
           "model__max_features": ["sqrt", 0.2]}
for subset, sel in [("Tüm öznitelikler", None), ("L1 seçimi", l1_selector(C_SEL))]:
    pipe = build_pipeline("cls", RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                        n_jobs=-1, random_state=RS), selector=sel)
    s = tune(pipe, RF_GRID, X, y, "cls", n_iter=8)
    run(pipe.set_params(**s.best_params_), "Rastgele orman", subset)

# %% [markdown]
# **Bulgu:** Rastgele orman açık ara en iyi model: ÇD PR-AUC tüm özniteliklerle 0,8111 ± 0,0030, L1 seçimiyle 0,8157 ± 0,0041. LR'ye (0,690) göre +0,12, k-NN'ye (0,733) göre +0,08; kukla modele göre yaklaşık 3,4 kat. Ağaçların öznitelikler arası etkileşimleri (ör. banka × kredi türü × LTV) yakalaması, doğrusal modelin kaçırdığı yapıyı ortaya çıkarıyor. İki küme farklı ayarlar seçti: tüm özniteliklerde sığır ağaçlar (max_depth 15, min_samples_leaf 5, max_features 0,2; aşırı öğrenme farkı +0,044), L1 kümesinde budamasız derin ağaçlar (aşırı öğrenme farkı +0,184). L1 kümesinin +0,005'lik ÇD kazancı yaklaşık bir ss kadar; buna karşılık eğitim süresi 3 kat (172 / 59 sn/kat) ve aşırı öğrenme daha fazla. Bu yüzden pratikte tüm öznitelikli, sığ ağaçlı RF daha dengeli bir seçim.

# %%
HGB_GRID = {"model__learning_rate": [0.03, 0.1], "model__max_leaf_nodes": [15, 31, 63, 127],
            "model__min_samples_leaf": [20, 50, 200], "model__l2_regularization": [0, 1, 10]}
for subset, sel in [("Tüm öznitelikler", None), ("L1 seçimi", l1_selector(C_SEL))]:
    pipe = build_pipeline("cls", HistGradientBoostingClassifier(max_iter=500, early_stopping=True,
                                                                class_weight="balanced", random_state=RS),
                          selector=sel, dense=True)
    s = tune(pipe, HGB_GRID, X, y, "cls", n_iter=10)
    run(pipe.set_params(**s.best_params_), "HistGradientBoosting", subset)

# %% [markdown]
# **Bulgu:** HistGradientBoosting en yüksek ÇD skorunu verdi: tüm özniteliklerle PR-AUC 0,8292 ± 0,0031, L1 seçimiyle 0,8288 ± 0,0027 (fark ss'nin altında). Rastgele ormanı ~0,015, LR'yi ~0,14 geçiyor. Aşırı öğrenme farkı küçük (+0,023 / +0,033) ve kat başı eğitim 24–28 sn, yani RF'den hem daha iyi genelleşiyor hem 2–6 kat hızlı. Ayar tüm özniteliklerde yavaş öğrenme + güçlü düzenlileştirme (learning_rate 0,03, l2 10), L1 kümesinde hızlı öğrenme seçti; ikisi de 63 yapraklı ağaç kullanıyor. L1 seçimi artırma modelinde kazanç sağlamıyor; ağaçlar ilgisiz sütunları zaten kullanmıyor.

# %% [markdown]
# ## 8. ÇD karşılaştırması, eğriler ve eşik (yalnız train)
# 
# Önce test olmadan tablo. Sonra ÇD PR-AUC'si en yüksek model için **OOF** (katlar dışı) tahminlerle PR/ROC/kalibrasyon eğrileri ve karar eşiği; karşılaştırma için LR de çizilir. OOF tahmini: her satırın olasılığı, o satırı görmeyen kat modelinden gelir; böylece eşik testsiz ve sızıntısız seçilir.

# %%
display(comparison_table(RESULTS, "cls"))

res = results_frame(RESULTS)
cand = res[~res["model"].str.startswith("Kukla")]
b = cand.loc[cand["PR-AUC_mean"].idxmax()]
BEST = (b["model"], b["subset"])
print("ÇD'de en iyi (PR-AUC):", BEST)

# %% [markdown]
# **Bulgu (ÇD tablosu):** Merdiven beklenen sırada yükseliyor: kukla 0,237 → LR 0,690 → k-NN 0,731–0,733 → RF 0,811–0,816 → **HGB 0,829**. HGB (tüm öznitelikler) PR-AUC, ROC-AUC (0,904) ve dengeli doğrulukta (0,824) en iyi. F1 makroda en iyi RF + L1 (0,815), ama farkı küçük ve aşırı öğrenme farkı yüksek (+0,18). En yüksek ROC-AUC 0,904; 0,95 sızıntı uyarı eşiğinin altında. k-NN PR-AUC'de LR'yi geçse de 0,5 eşiğinde F1 ve dengeli doğrulukta LR'nin gerisinde, çünkü `class_weight` desteklemiyor ve çoğunluk sınıfına kayıyor.

# %%
t0 = time.perf_counter()
oof = {BEST: cross_val_predict(PIPES[BEST], X, y, cv=CV, method="predict_proba")[:, 1]}
LR_KEY = ("Lojistik regresyon", "Tüm öznitelikler")
if BEST != LR_KEY:
    oof[LR_KEY] = cross_val_predict(PIPES[LR_KEY], X, y, cv=CV, method="predict_proba")[:, 1]
print(f"OOF süresi: {time.perf_counter() - t0:.0f} sn")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for (key, p), col in zip(oof.items(), ["#257de0", "#f47230"]):
    lab = f"{key[0]} ({key[1]})"
    pr, rc, _ = precision_recall_curve(y, p); fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(rc, pr, color=col, label=f"{lab}: AP={average_precision_score(y, p):.3f}")
    axes[1].plot(fpr, tpr, color=col, label=f"{lab}: AUC={roc_auc_score(y, p):.3f}")
    CalibrationDisplay.from_predictions(y, p, n_bins=10, ax=axes[2], name=lab, color=col)
axes[0].axhline(y.mean(), ls="--", color="gray", label=f"Kukla = {y.mean():.3f}")
axes[0].set(xlabel="Duyarlılık (recall)", ylabel="Kesinlik (precision)", title="PR eğrisi (OOF, train)")
axes[1].plot([0, 1], [0, 1], ls="--", color="gray")
axes[1].set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı", title="ROC eğrisi (OOF, train)")
axes[2].set(xlabel="Ortalama tahmin olasılığı", ylabel="Gerçek ret oranı", title="Kalibrasyon (OOF, train)")
for a in axes: a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "nb4_pr_roc_kalibrasyon.png", dpi=150); plt.show()

# Eşik: OOF'ta F1 makroyu en yükselten eşik (yalnız train)
p = oof[BEST]; grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
f1s = [f1_score(y, (p >= t).astype(int), average="macro") for t in grid]
T_BEST = float(grid[int(np.argmax(f1s))])
for t in [0.5, T_BEST]:
    yp = (p >= t).astype(int)
    print(f"eşik {t:.2f}: F1 makro {f1_score(y, yp, average='macro'):.4f} | "
          f"dengeli doğruluk {balanced_accuracy_score(y, yp):.4f} | ret tahmini oranı {yp.mean():.3f}")

# %% [markdown]
# **Bulgu (OOF eğrileri ve eşik):** PR eğrisinde HGB, LR'nin her duyarlılık düzeyinde üstünde; örneğin %60 duyarlılıkta kesinlik yaklaşık 0,9 (LR ~0,7). ROC-AUC OOF'ta da ÇD ile aynı (HGB 0,904, LR 0,845). Kalibrasyon eğrileri köşegenin altında: `class_weight="balanced"` olasılıkları ret yönüne kaydırıyor (ör. 0,75 tahminin gerçek ret oranı ~0,5). Sıralamaya dayanan PR-AUC bundan etkilenmez; ama olasılık "gerçek ret ihtimali" olarak okunmamalı. OOF'ta F1 makroyu en yükselten eşik **0,68**: F1 makro 0,809 → 0,830, dengeli doğruluk 0,824 → 0,809, ret tahmini oranı 0,271 → 0,193 (gerçek oran 0,237). Eşik testten önce sabitlendi; tablo protokol gereği 0,5'i kullanır, 0,68 sonucu ek bilgi olarak verilir.

# %% [markdown]
# ## 9. Test kümesi (tek kez) ve karşılaştırma tablosu
# 
# Buraya kadar tüm seçimler (öznitelik seçimi C'si, hiperparametreler, eşik) yalnız train ile yapıldı ve artık değişmeyecek. Her ayarlanmış model tam train'e bir kez uydurulup test kümesinde bir kez skorlanır. Test sonucuna bakıp geri dönüp ayar **yapılmaz**.

# %%
X_te, y_te = get_xy(df, "cls", split="test")
print("test:", X_te.shape, "| ret oranı:", round(y_te.mean(), 4))

FITTED = {}
for r in RESULTS:
    key = (r["model"], r["subset"]); t0 = time.perf_counter()
    FITTED[key] = PIPES[key].fit(X, y)
    add_test(RESULTS, *key, FITTED[key], X_te, y_te, "cls")
    print(f"{key[0]} | {key[1]}: tam train fit + test {time.perf_counter() - t0:.0f} sn")

# En iyi modelin train OOF'tan seçilen eşikteki test sonucu (ek bilgi; tablo 0,5 eşiğini kullanır)
p_te = FITTED[BEST].predict_proba(X_te)[:, 1]; yp = (p_te >= T_BEST).astype(int)
print(f"\n{BEST} @ eşik {T_BEST:.2f}: F1 makro {f1_score(y_te, yp, average='macro'):.4f} | "
      f"dengeli doğruluk {balanced_accuracy_score(y_te, yp):.4f}")

out = results_frame(RESULTS)
out.to_json(ROOT / "reports" / "nb4_sonuclar.json", orient="records", force_ascii=False, indent=1)
json.dump({"C_SEL": float(C_SEL), "BEST": list(BEST), "T_BEST": T_BEST, "SELECTED": SELECTED},
          open(ROOT / "reports" / "nb4_secimler.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# %%
TABLE = comparison_table(RESULTS, "cls")
display(TABLE)

# %% [markdown]
# ### Karşılaştırma tablosu yorumu
# 
# Kukla modelin PR-AUC'si 0,237; en iyi model **HistGradientBoosting (tüm öznitelikler)** ÇD'de 0,829 ± 0,003, testte 0,831 ile bunun yaklaşık 3,5 katı. PR-AUC, ROC-AUC (test 0,906) ve dengeli doğrulukta (test 0,827) en iyi. Test skorlarının ÇD ortalamalarına çok yakın olması (tüm modellerde fark ≤ 0,005), ayar sürecinin aşırı iyimser olmadığını gösteriyor. Merdiven net: doğrusal LR (0,688) < yerel k-NN (0,731–0,737) < topluluk modelleri (0,813–0,831). Ret kararında öznitelikler arası etkileşimler önemli. **L1 seçimi** (159 → ~128 öznitelik) hiçbir modelde anlamlı kazanç ya da kayıp getirmedi (fark ≤ 1 ss). Seçim performanstan ödün vermeden modeli sadeleştiriyor; RF'de ise derin ağaçlarla aşırı öğrenmeyi artırdı (+0,18). Eğitim süresi bedeli açısından HGB kat başı 27 sn ile RF'den (59–172 sn) hem hızlı hem daha iyi. k-NN'nin aşırı öğrenme farkı mesafe ağırlığından kaynaklanır, yorumlanmaz.
# 
# ★ = o ölçütte en iyi değer. ÇD sütunları 5 katın ortalaması ± ss (yalnız train); test sütunları her modelin tam train'e uydurulmuş son hâlinin test skorudur (tek kez). F1 makro ve dengeli doğruluk 0,5 eşiğindedir. Train OOF'tan seçilen 0,68 eşiğinde en iyi modelin testi: F1 makro 0,831, dengeli doğruluk 0,811.

# %%

