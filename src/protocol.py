"""HMDA Georgia 2024: ortak değerlendirme protokolü (DataPulse, FET445).

Hocanın "Değerlendirme Ölçütleri — Modelleme Aşaması" belgesi (16.12.2026), §4 ve §6:
iki üye AYNI bölmeyi, AYNI katları ve AYNI ölçütleri kullanır. Notebook 4 (Muhammet)
ve Notebook 5 (Ram) bu dosyayı içe aktarır; burada değişiklik gerekirse önce konuşulur.

- Bölme: Notebook 2'nin `split` sütunu (tabakalı %20 test, random_state=42).
- ÇD: 5 kat, shuffle=True, random_state=42 (sınıflandırmada tabakalı).
- Sınıflandırma ölçütleri: PR-AUC (birincil), ROC-AUC, F1 (makro), dengeli doğruluk.
- Regresyon ölçütleri: MAE (birincil), RMSE, R².
- Sınıf dengesizliği: modelde class_weight="balanced" (destekleyen modellerde).
- Hiperparametre ayarı yalnız train'de; test her notebook'un son hücresinde bir kez.

Kullanım (özet):

    from src.protocol import build_pipeline, evaluate, comparison_table
    rows = []
    pipe = build_pipeline("cls", LogisticRegression(class_weight="balanced", max_iter=2000))
    rows.append(evaluate(pipe, X, y, "cls", model="LR", subset="Tüm öznitelikler"))
    comparison_table(rows, "cls")
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, mean_absolute_error, r2_score,
                             roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV,
                                     StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline

from src.preprocess import build_preprocessor

RANDOM_STATE = 42
N_SPLITS = 5

METRICS = {
    "cls": ["PR-AUC", "ROC-AUC", "F1 makro", "Dengeli doğruluk"],
    "reg": ["MAE", "RMSE", "R²"],
}
PRIMARY = {"cls": "PR-AUC", "reg": "MAE"}
PRIMARY_SKLEARN = {"cls": "average_precision", "reg": "neg_mean_absolute_error"}
TUNE_N = 50_000      # ayar alt örneklemi (W12 lab'ındaki gibi), yalnız train'den
TUNE_SPLITS = 3
LOWER_IS_BETTER = {"MAE", "RMSE"}
THRESHOLD = 0.5   # F1 makro ve dengeli doğruluk için varsayılan karar eşiği


# ---------------------------------------------------------------- katlar
def get_cv(task: str, n_splits: int = N_SPLITS, random_state: int = RANDOM_STATE):
    """Ortak ÇD katları. Herkes bunu kullanır; aynı tohum = aynı katlar."""
    if task == "cls":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    if task == "reg":
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    raise ValueError("task 'cls' veya 'reg' olmalı")


def tuning_sample(X, y, task: str, n: int = 50_000, random_state: int = RANDOM_STATE):
    """Yavaş modellerin ayarı için train'den (tabakalı) alt örneklem.

    Yalnız hiperparametre aramasında kullanılır; seçilen ayarla model, ortak
    5 katta TAM train ile yeniden değerlendirilir (evaluate).
    """
    if n >= len(y):
        return X, y
    Xs, _, ys, _ = train_test_split(
        X, y, train_size=n, random_state=random_state,
        stratify=y if task == "cls" else None)
    return Xs, ys


def tune(pipe, params: dict, X, y, task: str, n: int = TUNE_N,
         n_splits: int = TUNE_SPLITS, n_iter=None, n_jobs=None, verbose: bool = True):
    """Hiperparametre ayarı: train'den n satırlık alt örneklem, n_splits kat,
    birincil ölçüt (PR-AUC / MAE). n_iter verilirse RandomizedSearchCV, yoksa
    GridSearchCV. Test kümesi hiç kullanılmaz. Arama nesnesini döndürür;
    en iyi ayar: search.best_params_ -> pipe.set_params(**search.best_params_).
    """
    Xs, ys = tuning_sample(X, y, task, n)
    common = dict(scoring=PRIMARY_SKLEARN[task], cv=get_cv(task, n_splits),
                  n_jobs=n_jobs, refit=False, error_score="raise")
    if n_iter:
        search = RandomizedSearchCV(pipe, params, n_iter=n_iter,
                                    random_state=RANDOM_STATE, **common)
    else:
        search = GridSearchCV(pipe, params, **common)
    t0 = time.perf_counter()
    search.fit(Xs, ys)
    if verbose:
        best = search.best_score_ * (-1 if task == "reg" else 1)
        print(f"Ayar: {len(search.cv_results_['params'])} aday × {n_splits} kat, "
              f"{len(ys):,} satır, {time.perf_counter() - t0:.0f} sn")
        print(f"  en iyi {PRIMARY[task]} = {best:.4f} | {search.best_params_}")
    return search


# ---------------------------------------------------------------- Pipeline
def build_pipeline(task: str, model, selector=None, dense: bool = False,
                   use_proxy: bool = False, extra_drop=()) -> Pipeline:
    """Ortak ön işleme + (isteğe bağlı) öznitelik seçimi + model.

    Adım adları sabittir: "pre", "sel" (varsa), "model". Izgara anahtarları
    buna göre yazılır, ör. {"model__C": [...], "sel__estimator__C": [...]}.
    Seçim Pipeline içinde olduğu için her ÇD katında yeniden öğrenilir.
    """
    steps = [("pre", build_preprocessor(task, use_proxy=use_proxy,
                                        extra_drop=extra_drop, dense=dense))]
    if selector is not None:
        steps.append(("sel", selector))
    steps.append(("model", model))
    return Pipeline(steps)


def overfit_gap(train, cv, metric: str) -> float:
    """Aşırı öğrenme farkı; pozitif = eğitimde ÇD'den daha iyi (aşırı öğrenme)."""
    return (cv - train) if metric in LOWER_IS_BETTER else (train - cv)


def n_features(fitted) -> int:
    """Modelin gördüğü öznitelik sayısı (ön işleme ve seçimden sonra)."""
    final = fitted[-1] if isinstance(fitted, Pipeline) else fitted
    return int(getattr(final, "n_features_in_", np.nan))


# ---------------------------------------------------------------- ölçütler
def _cls_scores(y, proba) -> dict:
    pred = (proba >= THRESHOLD).astype(int)
    return {
        "PR-AUC": average_precision_score(y, proba),
        "ROC-AUC": roc_auc_score(y, proba),
        "F1 makro": f1_score(y, pred, average="macro"),
        "Dengeli doğruluk": balanced_accuracy_score(y, pred),
    }


def _reg_scores(y, pred) -> dict:
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": root_mean_squared_error(y, pred),
        "R²": r2_score(y, pred),
    }


def score(fitted, X, y, task: str) -> dict:
    """Eğitilmiş modelin ortak ölçütlerdeki skorları (+ öznitelik sayısı)."""
    if task == "cls":
        out = _cls_scores(np.asarray(y), fitted.predict_proba(X)[:, 1])
    else:
        out = _reg_scores(np.asarray(y), fitted.predict(X))
    out["n_feat"] = n_features(fitted)
    return out


def _scorer(task):
    # Tek çağrıda tüm ölçütler: olasılıklar katta bir kez hesaplanır (k-NN için önemli).
    return lambda est, X, y: score(est, X, y, task)


# ---------------------------------------------------------------- değerlendirme
def evaluate(pipe, X, y, task: str, model: str, subset: str = "Tüm öznitelikler",
             train_score: bool = True, n_jobs=None, verbose: bool = True) -> dict:
    """Ortak 5 katta ÇD. Karşılaştırma tablosunun bir satırını döndürür.

    train_score=True: eğitim katı skorları da hesaplanır (aşırı öğrenme farkı için).
    Satır: her ölçüt için ÇD ortalaması/ss'si, eğitim ortalaması, öznitelik sayısı,
    kat başına ortalama eğitim süresi (fit_time) ve kat skorları.
    """
    t0 = time.perf_counter()
    res = cross_validate(pipe, X, y, cv=get_cv(task), scoring=_scorer(task),
                         return_train_score=train_score, n_jobs=n_jobs,
                         error_score="raise")
    row = {"model": model, "subset": subset, "task": task,
           "n_feat": float(np.mean(res["test_n_feat"])),
           "n_feat_sd": float(np.std(res["test_n_feat"])),
           "fit_s": float(np.mean(res["fit_time"])),
           "cv_wall_s": time.perf_counter() - t0}
    for m in METRICS[task]:
        v = res[f"test_{m}"]
        row[f"{m}_mean"], row[f"{m}_sd"] = float(np.mean(v)), float(np.std(v))
        row[f"{m}_folds"] = [float(x) for x in v]
        row[f"{m}_train"] = float(np.mean(res[f"train_{m}"])) if train_score else np.nan
    if verbose:
        p = PRIMARY[task]
        gap = overfit_gap(row[f"{p}_train"], row[f"{p}_mean"], p)
        print(f"{model} | {subset} | {p} {row[f'{p}_mean']:.4f} ± {row[f'{p}_sd']:.4f}"
              f" | aşırı öğrenme farkı {gap:+.4f} | öznitelik {row['n_feat']:.0f}"
              f" | kat başı fit {row['fit_s']:.1f} sn | toplam {row['cv_wall_s']:.0f} sn")
    return row


def add_test(rows: list, model: str, subset: str, fitted, X_test, y_test,
             task: str) -> dict:
    """Son modelin TEST skorlarını ilgili satıra ekler. Notebook başına bir kez,
    son hücrede, tüm seçimler dondurulduktan sonra çağrılır."""
    s = score(fitted, X_test, y_test, task)
    for r in rows:
        if r["model"] == model and r["subset"] == subset:
            for m in METRICS[task]:
                r[f"{m}_test"] = s[m]
            return s
    raise KeyError(f"Satır yok: {model} / {subset}")


# ---------------------------------------------------------------- tablo
def comparison_table(rows: list, task: str, mark_best: bool = True) -> pd.DataFrame:
    """Notebook sonundaki karşılaştırma tablosu (ölçüt belgesi §6).

    Sütunlar: model, öznitelik alt kümesi (sayı), her ölçüt için ÇD ort ± ss,
    birincil ölçütte eğitim skoru ve aşırı öğrenme farkı (pozitif = eğitimde
    daha iyi), test skorları (varsa),
    kat başına eğitim süresi. Her ölçütte en iyi değer ★ ile işaretlenir
    (kukla model hariç tutulmaz; zaten en iyi olamaz).
    """
    p = PRIMARY[task]
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "Model": df["model"],
        "Öznitelik alt kümesi (sayı)": [
            f"{s} ({n:.0f}" + (f" ± {sd:.0f})" if sd >= 0.5 else ")")
            for s, n, sd in zip(df["subset"], df["n_feat"], df["n_feat_sd"])],
    })

    def best_idx(col):
        vals = df[col].astype(float)
        if vals.isna().all():
            return None
        return vals.idxmin() if col.split("_")[0] in LOWER_IS_BETTER else vals.idxmax()

    for m in METRICS[task]:
        b = best_idx(f"{m}_mean") if mark_best else None
        out[f"{m} ÇD"] = [
            f"{mu:.4f} ± {sd:.4f}" + (" ★" if i == b else "")
            for i, (mu, sd) in enumerate(zip(df[f"{m}_mean"], df[f"{m}_sd"]))]
    out[f"{p} eğitim"] = df[f"{p}_train"].round(4)
    out[f"{p} aşırı öğrenme farkı"] = overfit_gap(df[f"{p}_train"], df[f"{p}_mean"], p).round(4)
    for m in METRICS[task]:
        col = f"{m}_test"
        if col in df and df[col].notna().any():
            b = best_idx(col) if mark_best else None
            out[f"{m} test"] = [
                "" if pd.isna(v) else f"{v:.4f}" + (" ★" if i == b else "")
                for i, v in enumerate(df[col])]
    out["Eğitim süresi (sn/kat)"] = df["fit_s"].round(1)
    return out


def results_frame(rows: list) -> pd.DataFrame:
    """Ham sayısal sonuçlar (CSV'ye yazmak ve Notebook 6'da ekip tablosu için)."""
    return pd.DataFrame(rows)
