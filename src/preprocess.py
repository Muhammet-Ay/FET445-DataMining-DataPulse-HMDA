"""HMDA Georgia 2024: ortak ön işleme (DataPulse, FET445).

Notebook 4 (Muhammet: lojistik regresyon, k-NN) ve Notebook 5 (Ram: karar ağacı,
doğrusal regresyon, regresyon ağacı) AYNI ön işlemeyi buradan kullanır.

Kurallar (yol haritası §2, §6):
- Veriden bir şey öğrenen her adım (medyan, ölçek, One-Hot kategorileri, en büyük
  bankalar) ColumnTransformer içindedir; her CV katmanında yalnız o katmanın
  eğitim kısmından öğrenilir.
- add_features() ve log/kırpma adımları veriden bir şey öğrenmez (satır satır,
  sabit kurallar), bu yüzden Pipeline dışında da sızıntı yaratmaz.
- Eksik doldurmada eksiklik göstergesi EKLENMEZ (Notebook 2: eksiklik reddi ele veriyor).
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.columns import (BINARY, CATEGORICAL, CLS_EXCLUDE, DERIVED, NUMERIC,
                         ORDINAL, PROXY)

RANDOM_STATE = 42

LOG_COLS = ["income", "loan_amount", "property_value"]   # sağa çarpık (Notebook 3)
LTV_COL = "loan_to_value_ratio"
LTV_BOUNDS = (0, 150)                                     # sabit alan sınırı (Notebook 3)
LEI_TOP_N = 50                                            # en büyük 50 banka + "infrequent"
CAT_MIN_FREQ = 0.01                                       # %1'den nadir kategoriler birleşir

# Regresyon alt kümesinde (yalnız birinci derece ipotek) sabit kalan sütun
REG_EXCLUDE = ["lien_status"]


# ---------------------------------------------------------------- satır bazlı adımlar
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Türetilmiş göstergeleri ekler. Veriden bir şey öğrenmez."""
    out = df.copy()
    out["has_coapplicant"] = (out["co-applicant_credit_score_type"] != "10").astype(int)
    out["has_intro_rate"] = out["intro_rate_period"].notna().astype(int)
    return out


def _log1p_nonneg(X):
    # Gelir nadiren negatif olabilir; log için 0'dan küçükleri 0 kabul et.
    return np.log1p(np.clip(np.asarray(X, dtype=float), 0, None))


def _clip_ltv(X):
    X = np.asarray(X, dtype=float)
    return np.clip(X, *LTV_BOUNDS)   # NaN'lar NaN kalır, imputer doldurur


# ---------------------------------------------------------------- sütun listeleri
def feature_lists(task: str, use_proxy: bool = False, extra_drop=()) -> dict:
    """Göreve göre girdi sütunlarını gruplar halinde döndürür.

    task: "cls" (ret sınıflandırması) veya "reg" (faiz regresyonu)
    use_proxy: tract_minority_population_percent girsin mi. Varsayılan False
               (12.12 kararı: vekil ana modele girmez, yalnız ablasyonda True)
    extra_drop: ablasyonda çıkarılacak ek sütunlar (ör. ["applicant_credit_score_type"])
    """
    if task not in ("cls", "reg"):
        raise ValueError("task 'cls' veya 'reg' olmalı")
    drop = set(extra_drop) | set(CLS_EXCLUDE if task == "cls" else REG_EXCLUDE)
    if not use_proxy:
        drop |= set(PROXY)

    keep = lambda cols: [c for c in cols if c not in drop]
    num_all = keep(NUMERIC + PROXY + ORDINAL)
    return {
        "log": keep(LOG_COLS),
        "ltv": keep([LTV_COL]),
        "num": [c for c in num_all if c not in LOG_COLS + [LTV_COL]],
        "derived": keep(DERIVED),
        "lei": keep(["lei"]),
        "cat": [c for c in keep(CATEGORICAL + BINARY) if c != "lei"],
    }


def all_features(groups: dict) -> list:
    return [c for cols in groups.values() for c in cols]


# ---------------------------------------------------------------- ColumnTransformer
def build_preprocessor(task: str, use_proxy: bool = False, extra_drop=(),
                       dense: bool = False) -> ColumnTransformer:
    """Göreve göre ön işleme adımı. Bir Pipeline'ın ilk adımı olarak kullanılır:

        Pipeline([("pre", build_preprocessor("cls")), ("clf", LogisticRegression(...))])

    dense=True: çıktı her zaman yoğun (numpy) dizi olur. Seyrek girdi kabul etmeyen
    modeller (HistGradientBoosting, GaussianNB) için gerekir.
    """
    g = feature_lists(task, use_proxy, extra_drop)
    median = lambda: SimpleImputer(strategy="median")          # add_indicator=False (varsayılan)
    missing = lambda: SimpleImputer(strategy="constant", fill_value="Missing")

    transformers = [
        ("log", Pipeline([
            ("log1p", FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one")),
            ("imp", median()), ("sc", StandardScaler())]), g["log"]),
        ("ltv", Pipeline([
            ("clip", FunctionTransformer(_clip_ltv, feature_names_out="one-to-one")),
            ("imp", median()), ("sc", StandardScaler())]), g["ltv"]),
        ("num", Pipeline([("imp", median()), ("sc", StandardScaler())]), g["num"]),
        ("derived", "passthrough", g["derived"]),
        ("lei", Pipeline([
            ("imp", missing()),
            ("oh", OneHotEncoder(max_categories=LEI_TOP_N + 1,
                                 handle_unknown="infrequent_if_exist"))]), g["lei"]),
        ("cat", Pipeline([
            ("imp", missing()),
            ("oh", OneHotEncoder(min_frequency=CAT_MIN_FREQ,
                                 handle_unknown="infrequent_if_exist"))]), g["cat"]),
    ]
    transformers = [t for t in transformers if t[2]]   # boş grupları atla
    return ColumnTransformer(transformers, remainder="drop",
                             sparse_threshold=0.0 if dense else 0.3)


# ---------------------------------------------------------------- veri seçimi
def get_xy(df: pd.DataFrame, task: str, split: str = "train",
           use_proxy: bool = False, extra_drop=()):
    """Notebook 2'nin temiz verisinden X, y döndürür.

    split: "train" (CV ve ayar için) veya "test" (YALNIZ Notebook 6'da, bir kez)
    """
    rows = df["split"] == split
    if task == "reg":
        rows &= df["in_regression"]
    d = add_features(df.loc[rows])
    X = d[all_features(feature_lists(task, use_proxy, extra_drop))].copy()
    # Kategorik sütunlar metin kalsın (OneHotEncoder için tek tip)
    for c in X.columns:
        if X[c].dtype == "object" or pd.api.types.is_string_dtype(X[c]):
            X[c] = X[c].astype(object)
    y = d["denied"] if task == "cls" else d["interest_rate_num"]
    return X, y
