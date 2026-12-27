# RamIsmail_24040301052_DataPulse_FET445_5.ipynb — otomatik dışa aktarım (.ipynb → .py)

# %% [markdown]
# # Notebook 5: Karşılıklı bilgi ile öznitelik seçimi, ret sınıflandırması ve faiz regresyonu
# **FET445 Veri Madenciliği, DataPulse** · Yazan: Ram İsmail (24040301052)
# 
# Girdi: Notebook 2'nin `data/processed/hmda_ga_2024_clean.parquet` dosyası. Ortak ön işleme `src/preprocess.py`, ortak değerlendirme protokolü `src/protocol.py` içinde (Muhammet'in Notebook 4'ü de aynı katları ve ölçütleri kullanır).
# 
# Hocanın *"Final Projesi Değerlendirme Ölçütleri — Modelleme Aşaması"* belgesine (16.12.2026) göre her iki görevde de **kukla → 2 temel → 2 topluluk** model kurulur ve notebook **karşılaştırma tablolarıyla** biter.
# 
# | | Sınıflandırma (`denied`) | Regresyon (`interest_rate_num`) |
# |---|---|---|
# | Kukla | `DummyClassifier(most_frequent)` | `DummyRegressor(mean)` |
# | Temel 1 | Karar ağacı | Ridge (doğrusal regresyon) |
# | Temel 2 | Gaussian naive Bayes | Regresyon ağacı |
# | Topluluk 1 | Bagging (karar ağacı) | Rastgele orman |
# | Topluluk 2 | AdaBoost (sığ ağaç) | HistGradientBoosting |
# | Ölçütler | **PR-AUC**, ROC-AUC, F1 makro, dengeli doğruluk | **MAE**, RMSE, R² |
# 
# **Öznitelik seçim tekniğim: karşılıklı bilgi (filtre).** Muhammet gömülü L1 seçimini kullanıyor; ben modelden bağımsız `SelectKBest` + karşılıklı bilgi kullanıyorum. Her model iki kez değerlendirilir: **tüm öznitelikler** (referans) ve **MI seçimi**.
# 
# **Kurallar:** sabit `split` sütunu; sızıntı (`LEAK`), korunan özellikler ve vekil sütun girdi değildir (`get_xy`/`build_preprocessor` bunları zaten dışarıda bırakır); ön işleme + seçim + model tek Pipeline içinde (her ÇD katında yeniden öğrenilir); ayar yalnız train'de; **test kümesi yalnız son bölümde, bir kez**; `random_state=42`.
# 
# **Bölümler:** 0. Kurulum · 1. Karşılıklı bilgi seçicisi · 2. Sınıflandırma · 3. Regresyon · 4. Permutation importance · 5. Test (bir kez) · 6. Karşılaştırma tabloları

# %% [markdown]
# ## 0. Kurulum
# Kütüphaneler, ortak modüller ve veri yüklenir. Bu bölümde **yalnız train** satırları alınır; test satırları 5. bölüme kadar okunmaz.
# 
# Uzun süren ÇD sonuçları `reports/nb5_onbellek.json` dosyasına yazılır. `USE_CACHE = True` iken daha önce hesaplanmış bir satır (model + alt küme) yeniden hesaplanmaz, dosyadan okunur (sayılar aynı koddan gelir; Restart & Run All'da baştan hesaplatmak için `USE_CACHE = False` yapın veya dosyayı silin).

# %%
from pathlib import Path
import sys, json, time, warnings
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from IPython.display import display, Markdown

from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, mutual_info_classif, mutual_info_regression
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (BaggingClassifier, AdaBoostClassifier,
                              RandomForestRegressor, HistGradientBoostingRegressor)
from sklearn.linear_model import LinearRegression, Ridge

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.preprocess import get_xy, feature_lists, build_preprocessor
from src.protocol import (get_cv, tune, tuning_sample, build_pipeline, evaluate, add_test,
                          comparison_table, results_frame, overfit_gap,
                          PRIMARY, PRIMARY_SKLEARN, METRICS, RANDOM_STATE)

RS = RANDOM_STATE            # 42
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = ROOT / "reports" / "nb5_onbellek.json"
USE_CACHE = True

MAVI, TURUNCU, GRI = "#257de0", "#f47230", "#8c8c8c"   # Notebook 3 ile aynı renkler
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True, "font.size": 10})

def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"nb5_{ad}.png", dpi=150, bbox_inches="tight")
    plt.show()

df = pd.read_parquet(ROOT / "data" / "processed" / "hmda_ga_2024_clean.parquet")
X, y = {}, {}
for task in ["cls", "reg"]:
    X[task], y[task] = get_xy(df, task)           # split="train" (varsayılan)
    print(f"{task}: X {X[task].shape} | y ort {y[task].mean():.4f}")

# %% [markdown]
# Beklenen (Notebook 2 ve 4): sınıflandırma train 193.240 satır, ret oranı 0,2373; regresyon train 125.132 satır, ortalama faiz ≈ %6,53. Sayılar farklıysa önce veri dosyasının güncel olup olmadığına bakılmalı.

# %% [markdown]
# ## 1. Karşılıklı bilgi (MI) seçicisi
# 
# **Neden karşılıklı bilgi?** (1) Modelden bağımsızdır: aynı seçim ağaçlarda, naive Bayes'te ve doğrusal modelde kullanılabilir; (2) doğrusal olmayan ilişkileri de yakalar (korelasyon yalnız doğrusal ilişkiyi ölçer); (3) her özniteliği hedefle tek tek ölçtüğü için hızlı bir ön eleme sağlar. Zayıf yanı: öznitelikleri tek tek değerlendirir, birbirinin kopyası olan öznitelikleri (ör. `loan_amount` ve `property_value`) birlikte seçebilir.
# 
# **Uygulama ayrıntıları**
# - `discrete_features`: varsayılan `"auto"` seyrek girdide **her** sütunu kesikli sayar; ölçeklenmiş gelir gibi sürekli bir sütun o zaman yanlış ölçülür. Bu yüzden yalnız 0/1 değerli sütunlar (One-Hot, türetilmiş göstergeler) kesikli, diğerleri sürekli verilir (sürekli sütunlarda k-NN tahmincisi kullanılır). Fonksiyon ekipçe ortak (Muhammet, 16.12).
# - MI tahmini, özellikle regresyonda, 100 bin+ satırda yavaştır. Bu yüzden skorlar **her katın kendi eğitim kısmından** alınan `MI_SAMPLE = 30.000` satırlık sabit tohumlu alt örneklemde hesaplanır. Seçim yine Pipeline içinde olduğu için sızıntı yoktur; alt örneklem yalnız MI skorunu hesaplamak içindir, model tüm eğitim katıyla eğitilir.
# - `random_state=42` (MI tahmincisi sürekli sütunlara küçük gürültü ekler).

# %%
MI_SAMPLE = 30_000

def mi_score(X, y, task="cls", n=MI_SAMPLE, rs=RS):
    # Muhammet'in ortak MI fonksiyonu (16.12): katın eğitim kısmından n satırlık alt örneklem;
    # yalnız 0/1 değerli sütunlar kesikli, diğerleri sürekli sayılır.
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    y = np.asarray(y)
    idx = np.random.default_rng(rs).choice(len(y), min(n, len(y)), replace=False)
    Xs, ys = X[idx], y[idx]
    disc = np.array([np.isin(np.unique(c), [0, 1]).all() for c in Xs.T])   # One-Hot / 0-1 sütunlar
    f = mutual_info_classif if task == "cls" else mutual_info_regression
    return f(Xs, ys, discrete_features=disc, random_state=rs)

mi_cls = lambda k: SelectKBest(partial(mi_score, task="cls"), k=k)
mi_reg = lambda k: SelectKBest(partial(mi_score, task="reg"), k=k)

def mi_selector(task, k):
    return mi_cls(k) if task == "cls" else mi_reg(k)

# Kontrol: kesikli/sürekli ayrımı beklendiği gibi mi? (sürekli = log, ltv, num grupları)
for task in ["cls", "reg"]:
    pre = build_preprocessor(task).fit(X[task].head(5000), y[task].head(5000))
    Z = pre.transform(X[task].head(5000))
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    names = pre.get_feature_names_out()
    disc = np.array([np.isin(np.unique(c), [0, 1]).all() for c in Z.T])
    cont = [n for n, d in zip(names, disc) if not d]
    print(f"{task}: {len(names)} öznitelik | sürekli {len(cont)}: {cont}")

# %% [markdown]
# ### Ortak çalıştırma yardımcısı
# `run_model` her model için iki satır üretir: önce **tüm öznitelikler**, sonra **MI seçimi**. Her alt kümede hiperparametreler ayrı ayrı `tune` ile (train'den 50.000 satır, 3 kat, birincil ölçüt) seçilir, sonra model ortak 5 katta tam train ile `evaluate` edilir. Seçilen ayarlar `BEST` sözlüğünde tutulur; 5. bölümdeki test aynı ayarlarla yapılır.

# %%
RESULTS = {"cls": [], "reg": []}
BEST = {"cls": {}, "reg": {}}      # (model, alt küme) -> ayar
SPECS = {"cls": {}, "reg": {}}     # (model, alt küme) -> (model nesnesi, seçici, dense)
CACHE = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if (USE_CACHE and CACHE_PATH.exists()) else {}
ALL = "Tüm öznitelikler"

def _save_cache():
    CACHE_PATH.write_text(json.dumps(CACHE, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

def make_pipe(task, model, selector, dense, params=None):
    pipe = build_pipeline(task, clone(model), selector=None if selector is None else clone(selector), dense=dense)
    if params:
        pipe.set_params(**params)
    return pipe

def run_model(task, name, model, grid=None, subsets=None, dense=False, n_iter=None):
    # subsets: [(ad, seçici veya None), ...]; varsayılan tüm öznitelikler + MI seçimi
    subsets = subsets or [(ALL, None), (MI_NAME[task], mi_selector(task, K[task]))]
    for subset, selector in subsets:
        key = f"{task} | {name} | {subset}"
        SPECS[task][(name, subset)] = (model, selector, dense)
        if USE_CACHE and key in CACHE:
            row, params = CACHE[key]["row"], CACHE[key]["params"]
            print(f"[önbellek] {name} | {subset} | {PRIMARY[task]} {row[PRIMARY[task] + '_mean']:.4f} | {params}")
        else:
            pipe = make_pipe(task, model, selector, dense)
            params = {}
            if grid:
                params = tune(pipe, grid, X[task], y[task], task, n_iter=n_iter).best_params_
                pipe.set_params(**params)
            row = evaluate(pipe, X[task], y[task], task, model=name, subset=subset)
            CACHE[key] = {"row": row, "params": params}
            _save_cache()
        BEST[task][(name, subset)] = params
        RESULTS[task].append(dict(row))

# %% [markdown]
# ## 2. Sınıflandırma: başvuru reddedilecek mi? (`denied`)
# Ölçütler `src/protocol.py`'den: **PR-AUC (birincil)**, ROC-AUC, F1 makro, dengeli doğruluk (eşik 0,5). Ret oranı %23,73 olduğu için PR-AUC'nin kukla düzeyi ≈ 0,237'dir. Dengesizlik için `class_weight="balanced"` destekleyen her modelde kullanılır.
# 
# ### 2.1 MI için k seçimi
# Karşılıklı bilgi yavaş olduğu için k her modelde ayrı ayarlanmaz. **Karar:** k, karar ağacıyla (ilk temel model, hızlı ve ölçeklemeden etkilenmez) ağacın kendi hiperparametreleriyle **birlikte** `{20, 40, 80}` ızgarasında seçilir; seçilen k sonra bütün sınıflandırma modellerinde sabit tutulur.

# %%
K, MI_NAME = {}, {}
DT_GRID = {"model__max_depth": [4, 8, 12, None], "model__min_samples_leaf": [20, 100, 300]}
K_GRID = [20, 40, 80]

def choose_k(task, model, grid):
    key = f"{task} | k seçimi"
    if USE_CACHE and key in CACHE:
        res = CACHE[key]
    else:
        pipe = build_pipeline(task, clone(model), selector=mi_selector(task, K_GRID[0]))
        s = tune(pipe, {**grid, "sel__k": K_GRID}, X[task], y[task], task)
        cv = pd.DataFrame(s.cv_results_)
        best_per_k = cv.groupby("param_sel__k")["mean_test_score"].max()
        res = {"best_params": s.best_params_,
               "best_per_k": {int(k): float(v) for k, v in best_per_k.items()}}
        CACHE[key] = res
        _save_cache()
    sign = -1 if task == "reg" else 1
    t = pd.Series(res["best_per_k"]).rename_axis("k").to_frame(f"en iyi {PRIMARY[task]} (ayar, 3 kat)") * sign
    display(t.round(4))
    return int(res["best_params"]["sel__k"])

K["cls"] = choose_k("cls", DecisionTreeClassifier(class_weight="balanced", random_state=RS), DT_GRID)
MI_NAME["cls"] = f"MI seçimi (k={K['cls']})"
print("Seçilen k (sınıflandırma):", K["cls"])

# %% [markdown]
# **Bulgu:** k = 80 seçildi. Ayar örnekleminde (3 kat) PR-AUC k = 20'de 0,7162, k = 40'ta 0,7251, k = 80'de 0,7422; yani k = 80, k = 40'tan 0,017, k = 20'den 0,026 daha iyi. Fark birkaç binde birden büyük olduğu için daha küçük bir k tercih edilmedi. En iyi değer ızgaranın üst sınırında çıktı: bilgi az sayıda özniteliğe sıkışmıyor, skor öznitelik eklendikçe artıyor. 159 özniteliğin tamamı zaten her modelde "Tüm öznitelikler" satırıyla karşılaştırılıyor.

# %% [markdown]
# ### 2.2 Kukla model
# `DummyClassifier(strategy="most_frequent")` her başvuruya aynı olasılığı verir; PR-AUC ret oranına, ROC-AUC 0,5'e, dengeli doğruluk 0,5'e eşit olur. Öznitelik kullanmadığı için tek satır yeterlidir.

# %%
run_model("cls", "Kukla (en sık sınıf)", DummyClassifier(strategy="most_frequent"),
          subsets=[("Kukla: öznitelik kullanmaz", None)])

# %% [markdown]
# ### 2.3 Temel 1: Karar ağacı
# `DecisionTreeClassifier(class_weight="balanced")`. Ön budama (`max_depth`, `min_samples_leaf`) ızgarada ayarlanır. Ağaç ölçeklemeden etkilenmez; ortak ön işlemedeki ölçekleme zararsızdır.

# %%
run_model("cls", "Karar ağacı", DecisionTreeClassifier(class_weight="balanced", random_state=RS), DT_GRID)

# %% [markdown]
# **Maliyet-karmaşıklık budaması (`ccp_alpha`) eğrisi (W11).** Ön budama yerine tam büyütülmüş bir ağacı sonradan budamak da mümkündür. Ayar alt örnekleminde (50.000 satır, tüm öznitelikler) budama yolundaki α değerlerinden 12 tanesi seçilir ve 3 katta PR-AUC'leri karşılaştırılır. Bu eğri yalnız bilgi amaçlıdır; tablodaki karar ağacı satırı ızgarada seçilen ön budamayı kullanır.

# %%
Xs, ys = tuning_sample(X["cls"], y["cls"], "cls")
full_tree = make_pipe("cls", DecisionTreeClassifier(class_weight="balanced", random_state=RS), None, False)
Zs = full_tree["pre"].fit_transform(Xs, ys)
path = full_tree["model"].cost_complexity_pruning_path(Zs, ys)
alphas = np.unique(np.quantile(path.ccp_alphas[:-1], np.linspace(0, 0.995, 12)))
s_ccp = tune(full_tree, {"model__ccp_alpha": list(alphas)}, X["cls"], y["cls"], "cls")
cc = pd.DataFrame(s_ccp.cv_results_)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.errorbar(cc["param_model__ccp_alpha"].astype(float), cc["mean_test_score"], yerr=cc["std_test_score"],
            marker="o", color=MAVI, capsize=3)
ax.set_xscale("symlog", linthresh=max(alphas[alphas > 0].min(), 1e-7))
ax.set_xlabel("ccp_alpha"); ax.set_ylabel("PR-AUC (3 kat, ayar örneklemi)")
ax.set_title("Karar ağacı: maliyet-karmaşıklık budaması")
kaydet(fig, "ccp_egrisi")

# %% [markdown]
# **Sığ ağaç görselleştirmesi.** Yorumlanabilirlik için tam train'de `max_depth=3` ağacı (tüm öznitelikler) çizilir. Bu ağaç karşılaştırma tablosunda yer almaz.

# %%
shallow = make_pipe("cls", DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=RS), None, False)
shallow.fit(X["cls"], y["cls"])
fig, ax = plt.subplots(figsize=(18, 7))
plot_tree(shallow["model"], feature_names=list(shallow["pre"].get_feature_names_out()),
          class_names=["onay", "ret"], filled=True, impurity=False, proportion=True, fontsize=8, ax=ax)
kaydet(fig, "karar_agaci_derinlik3")

# %% [markdown]
# **Bulgu:** kökteki bölünme borç/gelir oranı (`debt_to_income_ratio`): ölçeklenmiş 1,612 eşiği DTI > %60 grubunu ayırıyor. Bu dal eğitim satırlarının %6'sı ve neredeyse tamamen ret (sınıf ağırlıklı ret payı 0,98). İlk iki seviyede DTI'nin yanında kredi amacı (`loan_purpose_1`, konut satın alma) ve kredi türü (`loan_type_3`, VA) öne çıkıyor; üçüncü seviyede iki banka (`lei`) ve prefabrik konut teminat türü geliyor. DTI'si %60'ı aşmayan satın alma kredilerinde ağırlıklı ret payı 0,29, diğer amaçlarda 0,60. Sonuç Notebook 3 ile uyumlu: DTI > %60 grubunda ret oranı %93,2 idi. (Yaprak oranları `class_weight="balanced"` ile ağırlıklıdır, gerçek ret oranı olarak okunmamalı.)

# %% [markdown]
# ### 2.4 Temel 2: Gaussian naive Bayes
# `GaussianNB` seyrek girdi kabul etmez → `dense=True`. `class_weight` parametresi yoktur; bunun yerine **`priors=[0.5, 0.5]`** verilir. Bu, diğer modellerdeki `class_weight="balanced"` ile aynı etkiyi yapar: PR-AUC ve ROC-AUC sıralamaya dayandığı için değişmez, yalnız 0,5 eşiğindeki F1 makro ve dengeli doğruluk düzelir. Ayar: `var_smoothing`. Not: One-Hot sütunları Gauss dağılımlı değildir; NB'nin bağımsızlık ve normallik varsayımı bu veride zayıftır, bu bir temel model olarak bilinçli bir tercih.

# %%
NB_GRID = {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]}
run_model("cls", "Gaussian naive Bayes", GaussianNB(priors=[0.5, 0.5]), NB_GRID, dense=True)

# %% [markdown]
# ### 2.5 Topluluk 1: Bagging (karar ağacı)
# `BaggingClassifier`, karar ağaçlarını bootstrap örneklemlerinde eğitip olasılıkları ortalar; tek ağacın varyansını düşürür. Taban ağaç `class_weight="balanced"`. Ayar: ağaç sayısı, örneklem oranı ve taban ağacın yaprak büyüklüğü (`n_jobs=-1`).

# %%
BAG = BaggingClassifier(DecisionTreeClassifier(class_weight="balanced", random_state=RS),
                        n_jobs=-1, random_state=RS)
BAG_GRID = {"model__n_estimators": [50, 100], "model__max_samples": [0.5, 1.0],
            "model__estimator__min_samples_leaf": [1, 20]}
run_model("cls", "Bagging (karar ağacı)", BAG, BAG_GRID)

# %% [markdown]
# ### 2.6 Topluluk 2: AdaBoost (sığ ağaç)
# `AdaBoostClassifier`, sığ ağaçları (derinlik 1–3) ardışık eğitir; her adımda yanlış sınıflanan örneklerin ağırlığını artırır, yani yanlılığı düşürür. Izgara büyük olduğu için 10 adaylı `RandomizedSearchCV` (`n_iter=10`).

# %%
ADA = AdaBoostClassifier(DecisionTreeClassifier(class_weight="balanced", random_state=RS),
                         random_state=RS)
ADA_GRID = {"model__n_estimators": [100, 200, 400], "model__learning_rate": [0.1, 0.5, 1.0],
            "model__estimator__max_depth": [1, 2, 3]}
run_model("cls", "AdaBoost (sığ ağaç)", ADA, ADA_GRID, n_iter=10)

# %% [markdown]
# ### 2.7 MI'nin seçtiği öznitelikler (sınıflandırma)
# Seçici tam train'e bir kez uydurulur (`get_support()` + `pre.get_feature_names_out()`). ÇD'de seçim her katta yeniden yapıldığı için katlar arasında küçük farklar olabilir; burada raporlanan küme tam train'in kümesidir ve 5. bölümdeki test modelleri de aynı şekilde tam train'de seçer.

# %%
def selected_features(task):
    pipe = build_pipeline(task, DummyClassifier() if task == "cls" else DummyRegressor(),
                          selector=mi_selector(task, K[task]))
    pipe.fit(X[task], y[task])
    names = pipe["pre"].get_feature_names_out()
    sel = pipe["sel"]
    t = (pd.DataFrame({"öznitelik": names, "MI": sel.scores_, "seçildi": sel.get_support()})
           .sort_values("MI", ascending=False).reset_index(drop=True))
    print(f"{task}: {len(names)} öznitelikten {t['seçildi'].sum()} seçildi")
    top = t.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(top["öznitelik"], top["MI"], color=np.where(top["seçildi"], MAVI, GRI))
    ax.set_xlabel("karşılıklı bilgi (nat)"); ax.set_title(f"{task}: en yüksek MI'li 25 öznitelik")
    kaydet(fig, f"mi_{task}")
    return t

MI_TABLE = {"cls": selected_features("cls")}
print(MI_TABLE["cls"].loc[MI_TABLE["cls"]["seçildi"], "öznitelik"].tolist())

# %% [markdown]
# **Bulgu:** 159 öznitelikten 80'i seçildi. Seçilen 80 öznitelik arasında 12 sayısal sütunun tamamı, iki türetilmiş gösterge, 29 banka (`lei`) sütunu ve 37 kategorik düzey var; en yüksek MI borç/gelir oranında (≈ 0,085 nat), ardından kredi tutarı, gelir, LTV, mülk değeri ve satın alma amacı (`loan_purpose_1`) geliyor. Elenenler çoğunlukla tek tek ilçe ve metropol bölgesi kodları ile bankaların bir kısmı (51 `lei` sütunundan 22'si); ayrıca `occupancy_type`, `negative_amortization`, `interest_only_payment`, `balloon_payment` ve `other_nonamortizing_features` sütunlarının hiçbir düzeyi seçilmedi. Dikkat: `loan_type` sütunundan yalnız VA düzeyi kaldı; oysa 4. bölümde bu sütun modelin dördüncü en önemli girdisi. MI öznitelikleri tek tek ölçtüğü için etkileşimle işe yarayan bir sütunu eleyebiliyor.

# %% [markdown]
# ## 3. Regresyon: kredi verilirse faiz oranı? (`interest_rate_num`, %)
# Alt küme `in_regression == True` (verilen, sayısal faizli, birinci derece ipotek). `loan_term` girdidir; `lien_status` bu alt kümede sabit olduğu için çıkarılır (`get_xy` bunu yapar). Ölçütler: **MAE (birincil)**, RMSE, R². Öneride taahhüt edilen hedef: **kukla MAE'den en az %20 düşük MAE**.
# 
# ### 3.1 MI için k seçimi
# Sınıflandırmadaki kararın aynısı: k, regresyon ağacıyla birlikte `{20, 40, 80}` ızgarasında seçilir ve bütün regresyon modellerinde sabit tutulur.

# %%
DTR_GRID = {"model__max_depth": [6, 10, 14, None], "model__min_samples_leaf": [20, 100, 300]}
K["reg"] = choose_k("reg", DecisionTreeRegressor(random_state=RS), DTR_GRID)
MI_NAME["reg"] = f"MI seçimi (k={K['reg']})"
print("Seçilen k (regresyon):", K["reg"])

# %% [markdown]
# ### 3.2 Kukla model
# `DummyRegressor(strategy="mean")`: her krediye train katının ortalama faizini tahmin eder (R² ≈ 0).

# %%
run_model("reg", "Kukla (ortalama)", DummyRegressor(strategy="mean"),
          subsets=[("Kukla: öznitelik kullanmaz", None)])

# %% [markdown]
# ### 3.3 Temel 1: Doğrusal regresyon ve Ridge (W10)
# İki satır: cezasız `LinearRegression` (referans) ve L2 cezalı, `alpha`'sı ayarlanan `Ridge`. Temel model sayısında Ridge sayılır. Sayısal girdiler ortak ön işlemede ölçekli olduğu için ceza sütunlara adil uygulanır.

# %%
run_model("reg", "Doğrusal regresyon", LinearRegression())
RIDGE_GRID = {"model__alpha": [0.01, 0.1, 1, 10, 100, 1000]}
run_model("reg", "Ridge", Ridge(random_state=RS), RIDGE_GRID)

# %% [markdown]
# ### 3.4 Temel 2: Regresyon ağacı

# %%
run_model("reg", "Regresyon ağacı", DecisionTreeRegressor(random_state=RS), DTR_GRID)

# %% [markdown]
# ### 3.5 Topluluk 1: Rastgele orman
# 200 ağaç, `n_jobs=-1`. Süreyi sınırlamak için her bölünmede özniteliklerin %30'u denenir (`max_features=0.3`; regresyonda varsayılan 1,0 yani bagging'e eşdeğer ve çok yavaş). Makinede çok yavaşsa `n_estimators=100` ve `max_samples=0.5` yapılabilir (ekip kararı 16.12); değiştirilirse burada gerekçesiyle yazılmalı. Ayar: `max_depth`, `min_samples_leaf`.

# %%
RF = RandomForestRegressor(n_estimators=200, max_features=0.3, n_jobs=-1, random_state=RS)
RF_GRID = {"model__max_depth": [12, 20, None], "model__min_samples_leaf": [5, 20, 50]}
run_model("reg", "Rastgele orman", RF, RF_GRID)

# %% [markdown]
# ### 3.6 Topluluk 2: HistGradientBoosting
# Gradyan artırma; histogram tabanlı olduğu için büyük veride hızlıdır. Seyrek girdi kabul etmez → `dense=True`. Erken durdurma açık (`early_stopping=True`): eğitim katının %10'u iç doğrulama olarak ayrılır (test veya ÇD doğrulama katı kullanılmaz).

# %%
HGB = HistGradientBoostingRegressor(max_iter=500, early_stopping=True, random_state=RS)
HGB_GRID = {"model__learning_rate": [0.05, 0.1, 0.2], "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [20, 100]}
run_model("reg", "HistGradientBoosting", HGB, HGB_GRID, dense=True, n_iter=10)

# %% [markdown]
# ### 3.7 MI'nin seçtiği öznitelikler (regresyon)

# %%
MI_TABLE["reg"] = selected_features("reg")
print(MI_TABLE["reg"].loc[MI_TABLE["reg"]["seçildi"], "öznitelik"].tolist())

# %% [markdown]
# **Bulgu:** 159 öznitelikten 80'i seçildi. En yüksek MI konvansiyonel kredi türünde (`loan_type_1`) ve LTV'de; ardından bir banka, vade (`loan_term`), otomatik değerlendirme sisteminin "uygulanamaz" düzeyi (`aus-1_6`) ve FHA/VA kredi türleri geliyor. Sınıflandırmada ilk sırada olan borç/gelir oranı burada 11. sırada: faizi başvuranın borç yükünden çok kredinin türü ve koşulları belirliyor. 13 sayısal sütunun tamamı seçildi; elenenler yine çoğunlukla ilçe/metropol kodları ve bankaların bir kısmı (51 `lei` sütunundan 22'si). **Sınırlılık:** veride başvuru/kapanış tarihi yok; 2024 içinde piyasa faizinin değişimi modelce açıklanamaz ve hatanın bir kısmı buradan gelir.

# %% [markdown]
# ## 4. Permutation importance (W11)
# Her görevde **ÇD birincil ölçütü en iyi ağaç tabanlı model** seçilir. Önem, sızıntısız olsun diye ortak ÇD'nin **ilk katında** hesaplanır: model o katın eğitim kısmında eğitilir, önem o katın doğrulama kısmında (hız için 10.000 satırlık sabit tohumlu alt örneklem) ölçülür. Test kümesi kullanılmaz. Permütasyon Pipeline girdisinde, yani **ham sütunlarda** yapılır; böylece One-Hot sütunları tek bir değişken olarak değerlendirilir. 5 tekrar, birincil ölçüt.

# %%
TREE_MODELS = {"cls": ["Karar ağacı", "Bagging (karar ağacı)", "AdaBoost (sığ ağaç)"],
               "reg": ["Regresyon ağacı", "Rastgele orman", "HistGradientBoosting"]}

def best_row(task, models=None):
    rows = [r for r in RESULTS[task] if models is None or r["model"] in models]
    p = PRIMARY[task]
    return (min if task == "reg" else max)(rows, key=lambda r: r[f"{p}_mean"])

def perm_importance(task, n_val=10_000):
    r = best_row(task, TREE_MODELS[task])
    name, subset = r["model"], r["subset"]
    model, selector, dense = SPECS[task][(name, subset)]
    pipe = make_pipe(task, model, selector, dense, BEST[task][(name, subset)])
    tr_idx, va_idx = next(get_cv(task).split(X[task], y[task]))
    pipe.fit(X[task].iloc[tr_idx], y[task].iloc[tr_idx])
    Xv, yv = X[task].iloc[va_idx], y[task].iloc[va_idx]
    if len(yv) > n_val:
        Xv, _, yv, _ = train_test_split(Xv, yv, train_size=n_val, random_state=RS,
                                        stratify=yv if task == "cls" else None)
    pi = permutation_importance(pipe, Xv, yv, scoring=PRIMARY_SKLEARN[task], n_repeats=5,
                                random_state=RS, n_jobs=-1)
    t = (pd.DataFrame({"sütun": X[task].columns, "önem_ort": pi.importances_mean, "önem_ss": pi.importances_std})
           .sort_values("önem_ort", ascending=False).reset_index(drop=True))
    top = t.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["sütun"], top["önem_ort"], xerr=top["önem_ss"], color=MAVI, capsize=2)
    ax.set_xlabel(f"{PRIMARY[task]} düşüşü (permütasyonla)")
    ax.set_title(f"{name} | {subset}: permutation importance (1. kat)")
    kaydet(fig, f"permutation_{task}")
    return t

PI = {}
for task in ["cls", "reg"]:
    PI[task] = perm_importance(task)
    display(PI[task].head(10).round(4))

# %% [markdown]
# **Bulgu:** Ret modelinde (Bagging) en önemli girdi borç/gelir oranı: karıştırılınca PR-AUC 0,332 düşüyor. Ardından banka (`lei`, 0,165), kredi amacı (0,139), kredi türü (0,113) ve LTV (0,068) geliyor. Faiz modelinde (rastgele orman) kredi türü ilk sırada (MAE 0,137 artıyor); sonra `aus-1` (0,066), banka (0,060), LTV (0,031), kredi amacı (0,028) ve vade (0,026). **MI ile karşılaştırma:** iki yöntem ilk sırada aynı değişkeni buluyor (rette DTI, faizde kredi türü), ama devamı farklı. Rette kredi tutarı ve gelir MI'de 2. ve 3. sıradayken permutation'da yalnız 0,011 ve 0,016; taşıdıkları bilgi büyük ölçüde DTI, LTV ve mülk değerinde de var. Rette banka ve kredi türü ise MI'de geride, permutation'da önde: MI her One-Hot düzeyini ayrı ve tek başına ölçer, permutation sütunun tamamını modeldeki etkileşimleriyle birlikte ölçer. Permutation sonucu tek kata ve tek modele dayanır; nedensellik göstermez.

# %% [markdown]
# ## 5. Test kümesi (bir kez)
# Bu noktaya kadar tüm seçimler (hiperparametreler, k, seçilen öznitelikler, en iyi model) **yalnız train ve ÇD ile** yapıldı ve donduruldu. Şimdi test satırları ilk kez okunur. Her satırın modeli kendi ayarıyla **tam train'de** yeniden eğitilir (MI seçimi de tam train'de yapılır) ve test skorları `add_test` ile tabloya eklenir. Test sonucuna bakarak hiçbir ayar değiştirilmez.

# %%
X_te, y_te = {}, {}
for task in ["cls", "reg"]:
    X_te[task], y_te[task] = get_xy(df, task, split="test")
    print(f"{task} test: {X_te[task].shape} | y ort {y_te[task].mean():.4f}")
    for (name, subset), (model, selector, dense) in SPECS[task].items():
        t0 = time.perf_counter()
        fitted = make_pipe(task, model, selector, dense, BEST[task][(name, subset)]).fit(X[task], y[task])
        s = add_test(RESULTS[task], name, subset, fitted, X_te[task], y_te[task], task)
        print(f"  {name} | {subset} | test {PRIMARY[task]} {s[PRIMARY[task]]:.4f} | {time.perf_counter() - t0:.0f} sn")

# %% [markdown]
# ## 6. Karşılaştırma tabloları
# Ortak `comparison_table` fonksiyonu: ÇD ort ± ss (5 kat), birincil ölçütte eğitim skoru ve aşırı öğrenme farkı (pozitif = eğitimde daha iyi), test skorları ve kat başına eğitim süresi. ★ her sütunun en iyisi. **Model seçimi ÇD sütununa göre yapılır**; test sütunu yalnız son kontrol içindir. Ham sayılar Notebook 6'daki ekip tablosu için `reports/nb5_cls_sonuclar.json` ve `reports/nb5_reg_sonuclar.json` dosyalarına kaydedilir.
# 
# Tabloların altındaki yorum cümleleri tablodaki sayılardan otomatik üretilir (elle sayı yazılmaz).

# %%
pd.set_option("display.max_colwidth", 40, "display.width", 250)

def yorum(task):
    p = PRIMARY[task]
    lower = task == "reg"
    rows = RESULTS[task]
    dummy = next(r for r in rows if r["model"].startswith("Kukla"))
    best = best_row(task)
    d, b = dummy[f"{p}_mean"], best[f"{p}_mean"]
    gain = (d - b) / d * 100 if lower else b - d
    s1 = (f"ÇD'de en iyi model **{best['model']} ({best['subset']})**: {p} {b:.4f}; kukla modelde {d:.4f} "
          + (f"(MAE'de %{gain:.1f} düşüş; öneri hedefi %20 → {'karşılandı' if gain >= 20 else 'karşılanmadı'})."
             if lower else f"(+{gain:.4f} puan, kuklanın {b / d:.2f} katı)."))
    diffs = []
    for name in dict.fromkeys(r["model"] for r in rows if not r["model"].startswith("Kukla")):
        a = next((r for r in rows if r["model"] == name and r["subset"] == ALL), None)
        m = next((r for r in rows if r["model"] == name and r["subset"] == MI_NAME[task]), None)
        if a and m:
            diffs.append((name, m[f"{p}_mean"] - a[f"{p}_mean"], a["n_feat"], m["n_feat"]))
    better = [n for n, dd, *_ in diffs if (dd < 0 if lower else dd > 0)]
    s2 = (f"MI seçimi öznitelik sayısını azalttı ({diffs[0][2]:.0f} → {diffs[0][3]:.0f}); {p} farkı (MI − tüm) "
          + ", ".join(f"{n}: {dd:+.4f}" for n, dd, *_ in diffs)
          + f"; MI {len(better)}/{len(diffs)} modelde daha iyi.")
    gaps = sorted(((r["model"], r["subset"], overfit_gap(r[f"{p}_train"], r[f"{p}_mean"], p)) for r in rows),
                  key=lambda x: -x[2])
    s3 = (f"En büyük aşırı öğrenme farkı {gaps[0][0]} ({gaps[0][1]}): {gaps[0][2]:+.4f}; "
          f"en iyi modelde {overfit_gap(best[f'{p}_train'], b, p):+.4f}.")
    fast = sorted(rows, key=lambda r: -r["fit_s"])[0]
    s4 = (f"Kat başına eğitim süresi en uzun {fast['model']} ({fast['subset']}): {fast['fit_s']:.1f} sn; "
          f"en iyi model {best['fit_s']:.1f} sn.")
    if f"{p}_test" in best:
        s4 += f" En iyi modelin test {p}'si {best[f'{p}_test']:.4f} (ÇD {b:.4f})."
    display(Markdown(" ".join([s1, s2, s3, s4])))

for task in ["cls", "reg"]:
    results_frame(RESULTS[task]).to_json(ROOT / "reports" / f"nb5_{task}_sonuclar.json",
                                         orient="records", force_ascii=False, indent=1)

# %% [markdown]
# ### 6.1 Sınıflandırma karşılaştırma tablosu (ret, birincil ölçüt PR-AUC)

# %%
display(comparison_table(RESULTS["cls"], "cls"))
yorum("cls")

# %% [markdown]
# **Yorum:** En iyi model tüm özniteliklerle Bagging: ÇD PR-AUC 0,818 ± 0,003, yani kuklanın (0,237) 3,45 katı; testte de 0,821. Karar ağacı 0,792 ile ikinci; AdaBoost (0,648) ve naive Bayes (0,541) belirgin geride. MI seçimi öznitelik sayısını yarıya indirdi (159 → 80) ama başarıyı artırmadı: karar ağacında −0,010, Bagging'de −0,008; AdaBoost (−0,012) ve naive Bayes (+0,004) farkları kat sapmasının içinde. Aşırı öğrenme farkı en çok Bagging'de (+0,076; karar ağacında +0,027, diğerlerinde ≈ 0) ve bedeli süre: kat başına 300 sn, karar ağacında 12 sn. (Karar ağacı hücresi iki kez çalıştırıldığı için satırları tabloda iki kez görünüyor; sayılar aynıdır.)

# %% [markdown]
# ### 6.2 Regresyon karşılaştırma tablosu (faiz, birincil ölçüt MAE)

# %%
display(comparison_table(RESULTS["reg"], "reg"))
yorum("reg")

# %% [markdown]
# **Yorum:** En iyi model tüm özniteliklerle rastgele orman: ÇD MAE 0,435 ± 0,002 puan, kuklanın (0,623 ± 0,004) %30,2 altında, yani önerideki %20 hedefi aşıldı; testte de 0,432. HistGradientBoosting neredeyse eşit (0,436), doğrusal regresyon ve Ridge (0,504) geride: faiz ilişkisi büyük ölçüde doğrusal değil. MI seçimi 5 modelin hiçbirinde MAE'yi düşürmedi, ama kayıp küçük (en çok +0,005): özniteliklerin yarısı neredeyse aynı başarıyı veriyor. Aşırı öğrenme farkı ve süre rastgele ormanda büyük (0,125; 189 sn/kat), HistGradientBoosting'de küçük (0,018; 11 sn/kat), bu yüzden pratikte ikincisi daha verimli.

# %%

