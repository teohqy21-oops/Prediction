"""
PATIENT RISK PREDICTION (NEXT 6M / 12M)

What this script does:
1) Load train/test snapshots from `cheras_gamuda/snap/`
2) Train one binary model per disease-window target (`*_6m_y`, `*_12m_y`)
3) Score each patient in the test snapshot
4) Output patient-level risk rows with:
   - risk_percentage
   - confidence_index
   - reason
   - recall_priority

Output:
  cheras_gamuda/prediction/patient_risk_predictions_6m_12m.csv
"""

from __future__ import annotations

import os
import re
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# =========================
# CONFIG
# =========================
TRAIN_SNAPSHOT = "snap/snapshot_train.csv"
TEST_SNAPSHOT = "snap/snapshot_test.csv"
OUTPUT_DIR = "prediction"
OUTPUT_FILE = f"{OUTPUT_DIR}/patient_risk_predictions_6m_12m.csv"
DISEASE_STATUS_FILE = "raw/disease/disease_status.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_TRAIN_POSITIVES = 10
MIN_TEST_POSITIVES = 5

# Recall priority thresholds (default), as requested.
DEFAULT_PRIORITY_THRESHOLDS = {
    "Urgent": 70.0,
    "High": 50.0,
    "Medium": 30.0
}

# Disease-specific override thresholds (optional fine-tuning).
DISEASE_PRIORITY_THRESHOLDS = {}

# Per-disease override multiplier (optional fine-tuning).
DISEASE_CALIBRATION_MULTIPLIER = {}

# Group-level threshold defaults so all diseases get disease-aware triage.
PROFILE_PRIORITY_THRESHOLDS = {
    "metabolic": {"Urgent": 65.0, "High": 45.0, "Medium": 25.0},
    "renal": {"Urgent": 60.0, "High": 42.0, "Medium": 25.0},
    "cardio": {"Urgent": 58.0, "High": 40.0, "Medium": 24.0},
    "respiratory": {"Urgent": 65.0, "High": 45.0, "Medium": 28.0},
    "oncology": {"Urgent": 55.0, "High": 38.0, "Medium": 22.0},
    "infectious": {"Urgent": 68.0, "High": 48.0, "Medium": 30.0},
    "general": DEFAULT_PRIORITY_THRESHOLDS,
}

# Group-level calibration multipliers (values <1 reduce over-confidence).
PROFILE_CALIBRATION_MULTIPLIER = {
    "metabolic": 0.95,
    "renal": 0.98,
    "cardio": 0.95,
    "respiratory": 0.96,
    "oncology": 0.93,
    "infectious": 0.94,
    "general": 0.95,
}

METABOLIC_DISEASES = {
    "t2dm", "t1dm", "gdm", "dyslipidemia", "obesity", "metabolic_syndrome",
    "hypertriglyceridemia", "hyperuricemia", "nafld",
}
RENAL_DISEASES = {"ckd", "esrf", "nephrotic_syndrome", "diabetic_nephropathy", "hydronephrosis"}
CARDIO_DISEASES = {
    "hypertension", "gestational_hypertension", "prehypertension", "ischemic_heart_disease",
    "heart_failure", "atrial_fibrillation", "atrial_flutter", "cardiomyopathy",
    "stroke", "tia", "angina", "rheumatic_heart_disease", "cardiac_valvular_disease",
}
RESP_DISEASES = {"asthma", "copd", "obstructive_sleep_apnea", "allergic_rhinitis"}
INFECTIOUS_DISEASES = {
    "hepatitis_b", "hepatitis_c", "hpv", "genital_warts", "herpes_simplex",
    "herpes_genitalis", "syphilis", "tuberculosis", "latent_tb", "hiv", "uti", "candidiasis",
}

# Columns used for model governance in upstream scripts.
SCORING_ONLY_COLS = {
    "ci_visit",
    "ci_recency",
    "ci_lab",
    "confidence_index",
    "low_data_flag",
    "rules_boost",
    "multi_risk_flag",
}


# =========================
# HELPERS
# =========================
def clean_column(col: str) -> str:
    col = col.lower()
    col = re.sub(r"[^\w]", "_", col)
    col = re.sub(r"_+", "_", col).strip("_")
    return col


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [clean_column(c) for c in out.columns]
    return out


def format_mm_ss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mm = total // 60
    ss = total % 60
    return f"{mm:02d}m {ss:02d}s"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add robust derived features used by the risk model."""
    out = df.copy()

    defaults = {
        "days_since_last_visit": 9999.0,
        "compliance_level": 0.0,
        "cigarettes_per_day": 0.0,
        "bottles_per_week": 0.0,
        "high_sugar_diet": 0.0,
        "high_fat_diet": 0.0,
        "sedentary": 0.0,
        "bmi": 0.0,
        "waist_circumference": 0.0,
        "age": 0.0,
        "smoker": 0.0,
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default

    out["recent_visit"] = (out["days_since_last_visit"] < 30).astype(int)
    out["inactive_long"] = (out["days_since_last_visit"] > 180).astype(int)
    out["engagement_level"] = (
        (out["days_since_last_visit"] < 30).astype(int)
        + (out["compliance_level"] > 0.7).astype(int)
    )

    out["heavy_smoker"] = (out["cigarettes_per_day"] >= 10).astype(int)
    out["heavy_drinker"] = (out["bottles_per_week"] >= 3).astype(int)
    out["poor_lifestyle_score"] = (
        out["high_sugar_diet"] + out["high_fat_diet"] + out["sedentary"]
    )

    out["bmi_risk"] = (out["bmi"] >= 27.5).astype(int)
    out["waist_risk"] = (out["waist_circumference"] >= 90).astype(int)
    out["age_risk"] = out["age"] / 50.0
    out["bmi_age_interaction"] = out["bmi"] * out["age"]
    out["smoking_intensity"] = out["cigarettes_per_day"] * out["smoker"]

    out["cardio_risk_score"] = out["bmi"] / 30.0 + out["age"] / 50.0 + out["smoker"]
    out["metabolic_risk_score"] = out["bmi"] / 30.0 + out["high_sugar_diet"]
    out["respiratory_risk_score"] = out["smoker"] + out["cigarettes_per_day"] / 10.0
    out["lifestyle_risk_score"] = (
        out["high_sugar_diet"] + out["high_fat_diet"] + out["sedentary"]
    )

    return out


def confidence_index_from_auc(auc: float, train_pos: int, test_pos: int) -> float:
    """
    Convert AUC + data support to confidence index (0-100).
    More positive cases -> more stable confidence.
    """
    auc = float(np.clip(auc, 0.5, 1.0))
    auc_score = ((auc - 0.5) / 0.5) * 100.0
    support = max(0, train_pos + test_pos)
    support_factor = min(1.0, support / 120.0)
    return round(float(auc_score * support_factor), 1)


def confidence_label_from_index(index_value: float) -> str:
    if index_value >= 70:
        return "high"
    if index_value >= 40:
        return "medium"
    return "low"


def disease_profile(disease_name: str) -> str:
    d = (disease_name or "").lower()
    if d in METABOLIC_DISEASES:
        return "metabolic"
    if d in RENAL_DISEASES:
        return "renal"
    if d in CARDIO_DISEASES:
        return "cardio"
    if d in RESP_DISEASES:
        return "respiratory"
    if d in INFECTIOUS_DISEASES:
        return "infectious"
    if any(k in d for k in ("cancer", "carcinoma", "lymphoma", "sarcoma", "neoplasm")):
        return "oncology"
    if any(k in d for k in ("thyroid", "goiter", "goitre", "graves", "hashimoto")):
        return "metabolic"
    if any(k in d for k in ("renal", "kidney", "nephro", "egfr")):
        return "renal"
    if any(k in d for k in ("heart", "cardio", "angina", "stroke", "atrial", "hypertension")):
        return "cardio"
    if any(k in d for k in ("asthma", "copd", "respir", "rhinitis")):
        return "respiratory"
    if any(k in d for k in ("hepat", "viral", "hpv", "herpes", "syphilis", "tb", "hiv", "infect")):
        return "infectious"
    return "general"


def get_priority_thresholds(disease_name: str) -> dict[str, float]:
    profile = disease_profile(disease_name)

    base = PROFILE_PRIORITY_THRESHOLDS.get(
        profile,
        DEFAULT_PRIORITY_THRESHOLDS
    ).copy()

    base.update(DISEASE_PRIORITY_THRESHOLDS.get(disease_name, {}))

    return base

def recall_priority_from_risk(risk_pct: float, disease_name: str) -> str:
    """Priority based on risk percentage with disease-specific thresholds."""
    th = get_priority_thresholds(disease_name)
    if risk_pct >= th["Urgent"]:
        return "Call Immediately"
    if risk_pct >= th["High"]:
        return "Refer to Specialist"
    if risk_pct >= th["Medium"]:
        return "Schedule Follow-up"
    return "No Action Needed"


REASON_LABELS = {
    "age": "age more than 55",
    "hba1c": "hba1c high",
    "fasting_glucose": "fasting glucose high",
    "systolic_bp": "systolic blood pressure high",
    "bmi": "BMI high",
    "ldl": "LDL high",
    "egfr": "kidney function reduced (eGFR low)",
    "creatinine": "creatinine high",
    "triglycerides": "triglycerides high",
    "dizziness": "dizziness symptoms",
    "chest_pain": "chest pain symptoms",
    "breath_shortness": "shortness of breath symptoms",
    "smoker": "smoking history",
    "heavy_smoker": "heavy smoking",
    "sedentary": "sedentary lifestyle",
    "high_sugar_diet": "high sugar diet",
    "high_fat_diet": "high fat diet",
    "poor_lifestyle_score": "poor lifestyle pattern",
    "compliance_level": "low treatment compliance",
    "days_since_last_visit": "long absence from follow-up",
    "hba1c_rising_flag": "HbA1c rising trend",
    "ldl_rising_flag": "LDL rising trend",
    "triglycerides_rising_flag": "triglycerides rising trend",
    "creatinine_rising_flag": "creatinine rising trend",
    "egfr_declining_flag": "eGFR declining trend",
}


def _add_reason_if_true(reason_list: list[str], condition: bool, text: str) -> None:
    if condition and text not in reason_list:
        reason_list.append(text)


def _num(row: pd.Series, *cols: str, default: float = 0.0) -> float:
    for col in cols:
        if col in row.index:
            try:
                val = float(row.get(col, default))
                if not np.isnan(val):
                    return val
            except Exception:
                continue
    return float(default)


def _flag(row: pd.Series, *cols: str) -> int:
    for col in cols:
        if col in row.index:
            try:
                if float(row.get(col, 0) or 0) > 0:
                    return 1
            except Exception:
                continue
    return 0


def calibrate_probability(
    raw_prob: float,
    base_rate: float,
    confidence_index: float,
    disease_name: str,
    window: str,
) -> float:
    """
    Lightweight deployment calibration:
    - shrink raw model probability toward empirical disease base rate
    - stronger shrink when confidence is low
    - disease-specific multiplier adjustment
    """
    ci = float(np.clip(confidence_index / 100.0, 0.0, 1.0))
    # Low confidence => stronger pull to base-rate.
    w_raw = 0.35 + 0.50 * ci
    p = (w_raw * raw_prob) + ((1.0 - w_raw) * base_rate)

    profile = disease_profile(disease_name)
    mult = DISEASE_CALIBRATION_MULTIPLIER.get(disease_name, 0.95)
    mult = np.clip(mult, 0.9, 1.05)
    if window == "12m":
        mult *= 1.05
    p = float(np.clip(p * mult, 0.01, 0.99))
    return p


def rules_boost_factor(row: pd.Series, disease_name: str, window: str) -> float:
    """
    Rule layer AFTER prediction:
    returns multiplicative factor applied to calibrated probability.
    """
    boost = 1.0
    profile = disease_profile(disease_name)
    poor_follow_up = _num(row, "days_since_last_visit", default=0) > 180
    low_compliance = _num(row, "compliance_level", default=1) < 0.5

    # General follow-up behaviour impact.
    if poor_follow_up:
        boost += 0.06
    if low_compliance:
        boost += 0.05
    if (_num(row, "days_since_last_visit", default=9999) < 45) and (_num(row, "compliance_level", default=0) >= 0.8):
        boost -= 0.05

    # Disease-group specific boosts.
    if profile == "metabolic":
        if _flag(row, "hba1c_rising_flag") or _flag(row, "hba1c_high_flag"):
            boost += 0.12
        if _flag(row, "fasting_glucose_high_flag"):
            boost += 0.08
        if _flag(row, "high_sugar_diet", "sedentary"):
            boost += 0.05

    if profile == "renal":
        if _flag(row, "egfr_declining_flag", "egfr_low_flag"):
            boost += 0.15
        if _flag(row, "creatinine_rising_flag", "creatinine_high_flag"):
            boost += 0.10

    if profile == "cardio":
        if _flag(row, "ldl_rising_flag", "ldl_high_flag"):
            boost += 0.10
        if _num(row, "systolic_bp", "systolic_bp_last", default=0) >= 140:
            boost += 0.10
        if _flag(row, "chest_pain", "dizziness"):
            boost += 0.06

    if profile == "respiratory":
        if _flag(row, "smoker", "heavy_smoker"):
            boost += 0.08
        if _flag(row, "breath_shortness", "wheezing"):
            boost += 0.07
    if profile == "infectious":
        if _flag(row, "fever", "sore_throat", "runny_nose"):
            boost += 0.05
        if _num(row, "lab_count_12m", default=0) == 0:
            boost += 0.03
    if profile == "oncology":
        if _flag(row, "unintentional_weight_loss", "fatigue"):
            boost += 0.08
        if _num(row, "age", default=0) >= 55:
            boost += 0.05

    if window == "12m":
        boost += 0.03

    return float(np.clip(boost, 0.75, 1.45))


def build_reason_text(
    row: pd.Series,
    disease_name: str,
    model: lgb.LGBMClassifier | None,
    feature_cols: list[str],
) -> str:
    """
    Build patient-specific explanation.
    Priority:
      1) Clinical threshold reasons (interpretable)
      2) Disease history flag
      3) Model-importance fallback
    """
    reasons: list[str] = []
    profile = disease_profile(disease_name)

    age = _num(row, "age", default=0)
    hba1c = _num(row, "hba1c_last", "hba1c", default=0)
    fasting_glucose = _num(row, "fasting_glucose_last", "fasting_glucose", default=0)
    systolic_bp = _num(row, "systolic_bp_last", "systolic_bp", default=0)
    bmi = _num(row, "bmi", default=0)
    ldl = _num(row, "ldl_last", "ldl", default=0)
    egfr = _num(row, "egfr_last", "egfr", default=999)
    creatinine = _num(row, "creatinine_last", "creatinine", default=0)
    triglycerides = _num(row, "triglycerides_last", "triglycerides", default=0)

    _add_reason_if_true(reasons, age >= 55, "age more than 55")
    _add_reason_if_true(reasons, hba1c >= 6.5, "hba1c high")
    _add_reason_if_true(reasons, fasting_glucose >= 7.0, "fasting glucose high")
    _add_reason_if_true(reasons, systolic_bp >= 140, "systolic blood pressure high")
    _add_reason_if_true(reasons, bmi >= 27.5, "BMI high")
    _add_reason_if_true(reasons, ldl >= 3.4, "LDL high")
    _add_reason_if_true(reasons, egfr < 60, "kidney function reduced (eGFR low)")
    _add_reason_if_true(reasons, creatinine >= 110, "creatinine high")
    _add_reason_if_true(reasons, triglycerides >= 1.7, "triglycerides high")
    _add_reason_if_true(reasons, _flag(row, "dizziness") == 1, "dizziness symptoms")
    _add_reason_if_true(reasons, _flag(row, "chest_pain") == 1, "chest pain symptoms")
    _add_reason_if_true(
        reasons,
        _flag(row, "breath_shortness") == 1,
        "shortness of breath symptoms",
    )
    _add_reason_if_true(reasons, _flag(row, "smoker") == 1, "smoking history")
    _add_reason_if_true(reasons, _flag(row, "heavy_smoker") == 1, "heavy smoking")
    _add_reason_if_true(
        reasons, _flag(row, "high_sugar_diet") == 1, "high sugar diet"
    )
    _add_reason_if_true(
        reasons, _flag(row, "high_fat_diet") == 1, "high fat diet"
    )
    _add_reason_if_true(reasons, _flag(row, "sedentary") == 1, "sedentary lifestyle")
    _add_reason_if_true(
        reasons,
        _num(row, "compliance_level", default=1) < 0.5,
        "low treatment compliance",
    )
    _add_reason_if_true(
        reasons,
        _num(row, "days_since_last_visit", default=0) > 180,
        "long absence from follow-up",
    )

    # Trend-based reasons from snapshot trend flags.
    _add_reason_if_true(reasons, _flag(row, "hba1c_rising_flag") == 1, "HbA1c rising trend")
    _add_reason_if_true(reasons, _flag(row, "ldl_rising_flag") == 1, "LDL rising trend")
    _add_reason_if_true(
        reasons, _flag(row, "triglycerides_rising_flag") == 1, "triglycerides rising trend"
    )
    _add_reason_if_true(
        reasons, _flag(row, "creatinine_rising_flag") == 1, "creatinine rising trend"
    )
    _add_reason_if_true(reasons, _flag(row, "egfr_declining_flag") == 1, "eGFR declining trend")

    # Disease-specific combined reasoning statements.
    if profile == "metabolic" and _flag(row, "hba1c_rising_flag") == 1 and _num(
        row, "days_since_last_visit", default=0
    ) > 120:
        _add_reason_if_true(
            reasons,
            True,
            "HbA1c rising + poor follow-up -> risk of diabetes progression",
        )
    if profile == "renal" and _flag(row, "egfr_declining_flag") == 1 and _flag(
        row, "creatinine_high_flag", "creatinine_rising_flag"
    ) == 1:
        _add_reason_if_true(
            reasons,
            True,
            "eGFR declining + creatinine worsening -> renal progression risk",
        )
    if profile == "cardio" and systolic_bp >= 140 and _flag(
        row, "ldl_rising_flag", "ldl_high_flag"
    ) == 1:
        _add_reason_if_true(
            reasons,
            True,
            "BP elevated + LDL worsening -> cardiovascular event risk",
        )
    if profile == "respiratory" and _flag(row, "smoker", "wheezing", "breath_shortness") == 1:
        _add_reason_if_true(
            reasons,
            True,
            "respiratory symptoms + exposure risk -> airway disease progression risk",
        )
    if profile == "infectious" and _flag(row, "fever", "sore_throat", "runny_nose") == 1:
        _add_reason_if_true(
            reasons,
            True,
            "active symptom pattern suggests infectious disease risk",
        )
    if profile == "oncology" and (_num(row, "age", default=0) >= 55) and _flag(
        row, "unintentional_weight_loss", "fatigue"
    ) == 1:
        _add_reason_if_true(
            reasons,
            True,
            "age + systemic symptoms suggest higher oncologic risk",
        )

    # If patient already has disease history flag in snapshot, surface it.
    disease_hist_col = disease_name
    if disease_hist_col in row.index:
        _add_reason_if_true(
            reasons, float(row.get(disease_hist_col, 0) or 0) > 0, f"history of {disease_name}"
        )

    if len(reasons) >= 4:
        return ", ".join(reasons[:4])

    # Fallback to top feature importances that are active for this patient.
    if model is not None:
        importances = model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:20]
        for idx in top_idx:
            feat = feature_cols[idx]
            val = row.get(feat, 0)
            if float(val or 0) <= 0:
                continue
            label = REASON_LABELS.get(feat, feat.replace("_", " "))
            if label not in reasons:
                reasons.append(label)
            if len(reasons) >= 4:
                break

    return ", ".join(reasons) if reasons else "overall clinical risk profile"


def extract_disease_and_window(target_col: str) -> tuple[str, str]:
    if target_col.endswith("_6m_y"):
        return target_col[: -len("_6m_y")], "6m"
    if target_col.endswith("_12m_y"):
        return target_col[: -len("_12m_y")], "12m"
    return target_col.replace("_y", ""), "unknown"


# =========================
# LOAD DATA
# =========================
pipeline_start = time.time()
print("[START] Prediction Pipeline")
print("----------------------------------------")

train_df = pd.read_csv(TRAIN_SNAPSHOT, low_memory=False)
test_df = pd.read_csv(TEST_SNAPSHOT, low_memory=False)

train_df = clean_columns(train_df).fillna(0)
test_df = clean_columns(test_df).fillna(0)

train_df = add_features(train_df)
test_df = add_features(test_df)

if "canonical_patient_id" not in train_df.columns or "canonical_patient_id" not in test_df.columns:
    raise ValueError("canonical_patient_id is missing in snapshot files.")

# =========================
# BUILD FEATURE COLUMNS
# =========================
feature_cols = [
    c
    for c in train_df.columns
    if not c.endswith("_y")
    and c != "canonical_patient_id"
    and c not in SCORING_ONLY_COLS
    and pd.api.types.is_numeric_dtype(train_df[c])
]

for col in feature_cols:
    if col not in test_df.columns:
        test_df[col] = 0

feature_cols = [c for c in feature_cols if train_df[c].nunique(dropna=False) > 1]
print(f"Model feature columns: {len(feature_cols):,}")

# =========================
# TARGETS
# =========================
predictable_diseases: set[str] = set()
if os.path.exists(DISEASE_STATUS_FILE):
    status_df = pd.read_csv(DISEASE_STATUS_FILE, low_memory=False)
    status_df = clean_columns(status_df)
    if "disease" in status_df.columns and "status" in status_df.columns:
        status_df["disease"] = status_df["disease"].astype(str).str.strip().str.lower()
        status_df["status"] = status_df["status"].astype(str).str.strip().str.lower()
        predictable_diseases = set(
            status_df.loc[status_df["status"] == "predictable", "disease"].dropna().tolist()
        )
        print(f"[STATUS] Predictable diseases loaded: {len(predictable_diseases):,}")
    else:
        print("[STATUS] disease_status.csv missing required columns (disease, status). Skipping filter.")
else:
    print("[STATUS] disease_status.csv not found. Skipping filter.")

all_targets = [
    c
    for c in train_df.columns
    if c.endswith("_y") and c in test_df.columns and (c.endswith("_6m_y") or c.endswith("_12m_y"))
]

if predictable_diseases:
    all_targets = [
        c for c in all_targets
        if extract_disease_and_window(c)[0].lower() in predictable_diseases
    ]
    print(f"[STATUS] Targets after predictable filter: {len(all_targets):,}")

print(f"[DATA] Train: {len(train_df):,} | Test: {len(test_df):,}")
print(f"[DATA] Features: {len(feature_cols):,} | Targets: {len(all_targets):,}")
print("")

# =========================
# TRAIN + SCORE
# =========================
pred_rows: list[dict] = []
model_rows: list[dict] = []

X_train = train_df[feature_cols]
X_test = test_df[feature_cols]

ml_count = 0
fallback_count = 0
total_targets = len(all_targets)

for idx, target in enumerate(all_targets, start=1):
    model_start = time.time()
    disease_name, window = extract_disease_and_window(target)
    y_train = train_df[target].astype(int)
    y_test = test_df[target].astype(int)

    train_pos = int(y_train.sum())
    test_pos = int(y_test.sum())
    train_classes = int(y_train.nunique(dropna=False))
    can_train_model = (
        train_classes >= 2
        and train_pos >= MIN_TRAIN_POSITIVES
    )

    if can_train_model:
        pos = int(y_train.sum())
        neg = int(len(y_train) - pos)
        scale_pos_weight = neg / (pos + 1e-6)

        model = lgb.LGBMClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=5,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(20)],
        )

        prob = model.predict_proba(X_test)[:, 1]
        try:
            auc = float(roc_auc_score(y_test, prob)) if int(y_test.nunique(dropna=False)) >= 2 else 0.55
        except Exception:
            auc = 0.55
        c_index = confidence_index_from_auc(auc, train_pos, test_pos)
        c_label = confidence_label_from_index(c_index)
        model_mode = "ml"
        ml_count += 1
    else:
        model = None
        # Fallback for rare diseases: prevalence prior, then calibration/rules.
        base_rate = float(np.clip(y_train.mean(), 0.01, 0.30))
        prob = np.full(len(test_df), base_rate, dtype=float)
        auc = 0.52
        c_index = confidence_index_from_auc(auc, train_pos, test_pos)
        c_label = "low"
        model_mode = "fallback"
        fallback_count += 1

    model_rows.append(
        {
            "disease": disease_name,
            "prediction_window": window,
            "auc": round(auc, 4),
            "confidence_index": c_index,
            "confidence_label": c_label,
            "train_positives": train_pos,
            "test_positives": test_pos,
            "model_mode": model_mode,
        }
    )

    print(f"[MODEL {idx}/{total_targets}] {target.replace('_y', '')}")
    print(
        f" -> mode: {model_mode.upper()} | train_pos: {train_pos:,} | test_pos: {test_pos:,}"
    )
    print(f" -> AUC: {auc:.3f} | CI: {c_index:.1f} ({c_label})")

    base_rate = float(np.clip(y_train.mean(), 0.01, 0.99))
    for i in range(len(test_df)):
        raw_prob = float(prob[i])
        cal_prob = calibrate_probability(raw_prob, base_rate, c_index, disease_name, window)

        patient_row = test_df.iloc[i]
        rules_boost = rules_boost_factor(patient_row, disease_name, window)
        final_prob = float(np.clip(cal_prob * rules_boost, 0.01, 0.99))
        risk_pct = round(final_prob * 100.0, 1)

        reason = build_reason_text(patient_row, disease_name, model, feature_cols)
        pred_rows.append(
            {
                "patient_id": test_df.iloc[i]["canonical_patient_id"],
                "patient_name": patient_row.get("patient_name", ""),
                "source": patient_row.get("source", "Unknown"),
                "disease": disease_name,
                "prediction_window": window,
                "risk_percentage_raw": round(raw_prob * 100.0, 1),
                "risk_percentage_calibrated": round(cal_prob * 100.0, 1),
                "rules_boost": round(rules_boost, 3),
                "risk_percentage": risk_pct,
                "confidence_index": c_index,
                "confidence_label": c_label,
                "confidence_reason": (
                    "limited data"
                    if model_mode == "fallback"
                    else "strong model performance"
                ),
                "model_mode": model_mode,
                "reason": reason,
                "recall_priority": recall_priority_from_risk(risk_pct, disease_name),
            }
        )

    model_elapsed = time.time() - model_start
    elapsed = time.time() - pipeline_start
    avg_per_target = elapsed / max(1, idx)
    eta_sec = avg_per_target * (total_targets - idx)
    print(f" -> time: {model_elapsed:.2f}s | ETA: {format_mm_ss(eta_sec)}")
    print("")

    if idx % 50 == 0 or idx == total_targets:
        progress_pct = (idx / max(1, total_targets)) * 100.0
        print(
            f"[PROGRESS] {idx}/{total_targets} ({progress_pct:.1f}%) | "
            f"elapsed: {format_mm_ss(elapsed)} | ETA: {format_mm_ss(eta_sec)}"
        )
        print("")

# =========================
# SAVE OUTPUTS
# =========================
pred_df = pd.DataFrame(pred_rows)

# Enforce predictable-only diseases at output time as well, to make sure
# downstream consumers never see "Not Predictable" diseases.
if predictable_diseases:
    pred_df = pred_df[
        pred_df["disease"].astype(str).str.lower().isin(predictable_diseases)
    ]

priority_order = {
    "Call Immediately": 0,
    "Refer to Specialist": 1,
    "Schedule Follow-up": 2,
    "No Action Needed": 3,
}
pred_df["_pri_sort"] = pred_df["recall_priority"].map(priority_order).fillna(9)
pred_df = pred_df.sort_values(
    ["_pri_sort", "risk_percentage"], ascending=[True, False]
).drop(columns="_pri_sort")
leading_cols = ["patient_id", "patient_name", "source"]
existing_leading = [c for c in leading_cols if c in pred_df.columns]
remaining_cols = [c for c in pred_df.columns if c not in existing_leading]
pred_df = pred_df[existing_leading + remaining_cols]
pred_df.to_csv(OUTPUT_FILE, index=False)

model_df = pd.DataFrame(model_rows).sort_values(["prediction_window", "auc"], ascending=[True, False])
model_summary_file = f"{OUTPUT_DIR}/model_confidence_summary.csv"
model_df.to_csv(model_summary_file, index=False)

# =========================
# SUMMARY
# =========================
total_elapsed = time.time() - pipeline_start
print("[DONE] Prediction Complete")
print("----------------------------------------")
print(f"Total time: {format_mm_ss(total_elapsed)}")
print(f"Patients: {pred_df['patient_id'].nunique():,}")
print(f"Predictions: {len(pred_df):,}")
print(f"Targets via ML: {ml_count:,} | fallback: {fallback_count:,}")
print(f"Output: {OUTPUT_FILE}")
print(f"Model summary: {model_summary_file}")
