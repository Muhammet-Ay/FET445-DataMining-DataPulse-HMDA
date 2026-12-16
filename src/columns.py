"""HMDA Georgia 2024: sütun rolleri (DataPulse, FET445).

Her sütun tam olarak bir role atanır. Notebook'lar ve Pipeline bu listeleri kullanır,
böylece Muhammet ve Ram aynı girdi kümesiyle çalışır.
"""

# Hedefin kaynağı (denied ve regresyon alt kümesi buradan türetilir)
TARGET_SOURCE = ["action_taken"]

# Karar sonrası veya fiyatlama bilgisi: girdi olamaz (interest_rate regresyonda hedef)
LEAK = [
    "interest_rate", "rate_spread", "hoepa_status",
    "total_loan_costs", "total_points_and_fees", "origination_charges",
    "discount_points", "lender_credits", "purchaser_type",
    "denial_reason-1", "denial_reason-2", "denial_reason-3", "denial_reason-4",
    # 12.12.2026 (Notebook 4): başvuru anında bilinmeyen / sonucu ele veren alanlar
    "initially_payable_to_institution",   # 3 = "uygulanamaz": yalnız kullandırılmayan kredilerde
    "preapproval",                        # 1 = ön onay talebi: train'de hiç ret yok
                                          # (ön onaylı retler action_taken=7, kapsam dışı)
]

# Korunan özellikler: model girdisi olmaz, yalnız adalet analizinde kullanılır
PROTECTED = (
    ["derived_ethnicity", "derived_race", "derived_sex"]
    + [f"{p}_ethnicity-{i}" for p in ["applicant", "co-applicant"] for i in range(1, 6)]
    + [f"{p}_race-{i}" for p in ["applicant", "co-applicant"] for i in range(1, 6)]
    + [f"{p}_{k}_observed" for p in ["applicant", "co-applicant"] for k in ["ethnicity", "race", "sex"]]
    + ["applicant_sex", "co-applicant_sex", "applicant_age", "co-applicant_age",
       "applicant_age_above_62", "co-applicant_age_above_62"]
)

# Sabit, kimlik benzeri, tekrar eden veya neredeyse tamamen boş sütunlar
DROP = [
    "activity_year", "state_code",            # tek değer
    "census_tract",                           # 2.763 değer, kimlik benzeri
    "derived_loan_product_type",              # loan_type + lien_status'un birleşimi
    "derived_dwelling_category",              # construction_method + total_units'in birleşimi
    "aus-2", "aus-3", "aus-4", "aus-5",       # %94-99 boş
    "multifamily_affordable_units",           # %97 NA
    "prepayment_penalty_term",                # %99,7 boş, AUC ≈ 0,50 (Notebook 3 kararı)
    "intro_rate_period",                      # has_intro_rate göstergesine dönüştürüldü
]

# Aday sayısal girdiler
NUMERIC = [
    "loan_amount", "loan_to_value_ratio", "loan_term",
    "property_value", "income",
    "tract_population", "ffiec_msa_md_median_family_income",
    "tract_to_msa_income_percentage", "tract_owner_occupied_units",
    "tract_one_to_four_family_homes", "tract_median_age_of_housing_units",
]

# Irkla ilişkili olabilecek vekil değişken: ile/olmadan karşılaştırılacak
PROXY = ["tract_minority_population_percent"]

# Sıralı kategorikler (aralık metni, sıra koduna çevrilecek)
ORDINAL = ["debt_to_income_ratio", "total_units"]

# Kodlu kategorikler (sayı gibi görünse de kategori; ölçeklenmez)
CATEGORICAL = [
    "lei", "derived_msa-md", "county_code", "conforming_loan_limit",
    "loan_type", "loan_purpose", "lien_status", "construction_method", "occupancy_type",
    "manufactured_home_secured_property_type", "manufactured_home_land_property_interest",
    "applicant_credit_score_type", "co-applicant_credit_score_type",
    "submission_of_application", "aus-1",
]

# İkili (1 = evet, 2 = hayır, 1111 = Exempt)
BINARY = [
    "negative_amortization", "interest_only_payment",
    "balloon_payment", "other_nonamortizing_features",
]

# Kapsam filtresi sütunları: filtreden sonra sabit kalır, girdi olmaz
SCOPE = ["reverse_mortgage", "open-end_line_of_credit", "business_or_commercial_purpose"]

ROLES = {
    "target_source": TARGET_SOURCE, "leak": LEAK, "protected": PROTECTED, "drop": DROP,
    "numeric": NUMERIC, "proxy": PROXY, "ordinal": ORDINAL, "categorical": CATEGORICAL,
    "binary": BINARY, "scope": SCOPE,
}

# --- Notebook 2 kararları (05.12.2026) ---
# Sınıflandırmada girdi olmayacak sütunlar
CLS_EXCLUDE = [
    "loan_term",   # eksikliği reddi ele veriyor (ret %6,0 vs onay %0,1); regresyonda kalır
    "aus-1",       # kod 6 = "uygulanamaz" (%28, ret %47): karar süreci bilgisi; ablasyonda denenecek
]
# Ablasyon (ile/olmadan karşılaştırma) yapılacak sütunlar
ABLATION = ["aus-1", "applicant_credit_score_type"] + PROXY

# Eksiklik göstergesi EKLENMEDEN medyanla doldurulacak sütunlar (eksiklik sızıntısı riski)
IMPUTE_NO_INDICATOR = ["loan_to_value_ratio", "property_value", "debt_to_income_ratio"]

# --- Notebook 4 kararları (09.12.2026) ---
# Türetilmiş ikili göstergeler (src/preprocess.py: add_features)
DERIVED = [
    "has_coapplicant",   # co-applicant_credit_score_type != "10" (10 = eş başvuran yok)
    "has_intro_rate",    # intro_rate_period dolu = değişken faizli (ARM)
]
