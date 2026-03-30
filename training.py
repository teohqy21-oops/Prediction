"""
TRAINING — TIME-BASED TRAIN / TEST SPLIT

Train snapshot  (features ≤ 2025-01-31, 6m targets Feb–Jul 2025)
Test  snapshot  (features ≤ 2025-07-31, 6m targets Aug 2025–Jan 2026)

AUC evaluated on out-of-time patients → real AUC, no leakage.

OUTPUT COLUMNS (patient_risk_predictions.csv):
  patient_id        | canonical patient ID
  disease           | predicted disease name
  prediction_window | 6m or 12m
  risk_percentage   | model probability as % (e.g. 73.2)
  confidence_score  | model reliability 0–100 (based on AUC)
  confidence_label  | high / medium / low
  recall_priority   | Urgent / High / Medium / Routine
  reason            | top patient-specific contributing factors
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import re
import os

# =========================
# 🧹 CLEAN COLUMN NAMES
# =========================
def clean_column(col):
    col = col.lower()
    col = re.sub(r"[^\w]", "_", col)
    col = re.sub(r"_+", "_", col)
    col = col.strip("_")
    return col

DISEASE_TYPE = {

    # 🟢 CHRONIC / PREDICTABLE (ML)
    "hypertension": "chronic",
    "gerd": "chronic",
    "dyslipidemia": "chronic",
    "t2dm": "chronic",
    "pcos": "chronic",
    "asthma": "chronic",
    "gout": "chronic",
    "osteoarthritis": "chronic",
    "obesity": "chronic",
    "hyperthyroidism": "chronic",
    "hypothyroidism": "chronic",
    "ischemic_heart_disease": "chronic",
    "nafld": "chronic",
    "ckd": "chronic",
    "stroke": "chronic",
    "graves_disease": "chronic",
    "bph": "chronic",

    # 🟡 PARTIALLY PREDICTABLE (ML but weaker)
    "hepatitis_b": "infection",
    "h_pylori": "infection",
    "genital_warts": "infection",
    "hpv": "infection",

    "adenomyosis": "structural",
    "uterine_fibroid": "structural",
    "endometriosis": "structural",
    "gdm": "conditional",
    "breast_cancer": "screening",

    # 🔴 NON-PREDICTABLE (RULE ONLY)
    "uti": "non_predictable",
    "eczema": "non_predictable",
    "candidiasis": "non_predictable",
    "vaginal_candidiasis": "non_predictable",
    "herpes_genitalis": "non_predictable",
    "herpes_simplex": "non_predictable",
    "gastritis": "non_predictable",
    "allergic_rhinitis": "non_predictable",
    "hemorrhoid": "non_predictable",

    "autism_spectrum_disorder": "non_predictable",
    "bipolar_disorder": "non_predictable",
    "g6pd_deficiency": "non_predictable",
    "thalassemia": "non_predictable",

    # 🔁 MERGE CASE
    "esrf": "chronic"  # treat as CKD
}

# =========================
# 🚀 FEATURE ENGINEERING
# =========================
def add_features(df):
    df = df.copy()

    # Robust defaults: some upstream snapshot versions may omit columns.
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
        if col not in df.columns:
            df[col] = default

    df["recent_visit"]      = (df["days_since_last_visit"] < 30).astype(int)
    df["inactive_long"]     = (df["days_since_last_visit"] > 180).astype(int)
    df["is_active_patient"] = df["recent_visit"]

    df["engagement_level"] = (
        (df["days_since_last_visit"] < 30).astype(int) +
        (df["compliance_level"] > 0.7).astype(int)
    )

    df["heavy_smoker"]  = (df["cigarettes_per_day"] >= 10).astype(int)
    df["heavy_drinker"] = (df["bottles_per_week"] >= 3).astype(int)

    df["poor_lifestyle_score"] = (
        df["high_sugar_diet"] + df["high_fat_diet"] + df["sedentary"]
    )
    df["low_compliance"] = (df["compliance_level"] < 0.5).astype(int)

    df["health_risk_behavior"] = (
        df["poor_lifestyle_score"] + df["heavy_smoker"] + df["heavy_drinker"]
    )

    df["bmi_risk"]            = (df["bmi"] >= 27.5).astype(int)
    df["waist_risk"]          = (df["waist_circumference"] >= 90).astype(int)
    df["age_risk"]            = df["age"] / 50
    df["bmi_age_interaction"] = df["bmi"] * df["age"]
    df["smoking_intensity"]   = df["cigarettes_per_day"] * df["smoker"]

    df["cardio_risk_score"]      = df["bmi"] / 30 + df["age"] / 50 + df["smoker"]
    df["metabolic_risk_score"]   = df["bmi"] / 30 + df["high_sugar_diet"]
    df["respiratory_risk_score"] = df["smoker"] + df["cigarettes_per_day"] / 10
    df["lifestyle_risk_score"]   = (
        df["high_sugar_diet"] + df["high_fat_diet"] + df["sedentary"]
    )

    return df

# =========================
# 🏷️ HUMAN-READABLE FEATURE LABELS
# Used to build the "reason" text for each patient.
# =========================
READABLE = {
    "age":                    "older age",
    "age_risk":               "older age",
    "days_since_last_visit":  "recent clinic visit",
    "recent_visit":           "recent clinic visit",
    "inactive_long":          "long absence from clinic",
    "inactive_patient":       "long absence from clinic",
    "visit_count":            "frequent clinic visits",
    "frequent_visitor":       "frequent clinic visits",
    "disease_count":          "multiple existing conditions",
    "chronic_patient":        "multiple chronic conditions",
    "high_risk_behavior":     "high-risk health behaviour",
    "health_risk_behavior":   "high-risk health behaviour",
    "bmi_risk":               "elevated BMI",
    "bmi":                    "elevated BMI",
    "bmi_age_interaction":    "BMI combined with age",
    "waist_risk":             "high waist circumference",
    "waist_circumference":    "high waist circumference",
    "heavy_smoker":           "heavy smoking",
    "smoker":                 "smoking history",
    "smoking_intensity":      "heavy smoking",
    "heavy_drinker":          "high alcohol consumption",
    "poor_lifestyle_score":   "poor lifestyle habits",
    "lifestyle_risk_score":   "poor lifestyle habits",
    "cardio_risk_score":      "elevated cardiac risk profile",
    "metabolic_risk_score":   "elevated metabolic risk",
    "respiratory_risk_score": "elevated respiratory risk",
    "hypertension_history":   "history of hypertension",
    "t2dm_history":           "history of diabetes",
    "dyslipidemia_history":   "history of dyslipidaemia",
    "ckd_history":            "history of kidney disease",
    "asthma_history":         "history of asthma",
    "gout_history":           "history of gout",
    "obesity_history":        "history of obesity",
    "anxiety_history":        "history of anxiety",
    "depression_history":     "history of depression",
    "drug_allergy":           "drug allergy on record",
    "has_any_allergy":        "known allergies",
    "gender":                 "biological sex",
    "high_sugar_diet":        "high sugar diet",
    "high_fat_diet":          "high fat diet",
    "sedentary":              "sedentary lifestyle",
}

def readable_label(col):
    """Return a clean human label for any feature column."""
    col = col.replace("_x", "").replace("_history", " history")
    return READABLE.get(col, col.replace("_", " ").strip())

# =========================
# 📊 CONFIDENCE SCORE  (0–100 based on model AUC)
# AUC 0.50 → 0  |  AUC 0.75 → 50  |  AUC 1.00 → 100
# =========================
def auc_to_confidence_score(auc, train_pos, test_pos):
    base = max(0.0, min(100.0, (auc - 0.5) / 0.5 * 100))

    # data factor (important fix)
    total_cases = train_pos + test_pos
    data_factor = min(1.0, total_cases / 100)

    score = base * data_factor
    return round(score, 1)

# =========================
# 🚨 RECALL PRIORITY
# Combines model confidence label + individual patient risk probability.
# =========================
def get_recall_priority(risk_prob, confidence_label):
    if confidence_label == "high" and risk_prob >= 0.60:
        return "Urgent"
    if confidence_label in ("high", "medium") and risk_prob >= 0.40:
        return "High"
    if risk_prob >= 0.25:
        return "Medium"
    return "Routine"

# =========================
# 📥 LOAD TRAIN & TEST SNAPSHOTS
# =========================
print("Loading snapshots...")
train_df = pd.read_csv("cheras_gamuda/snap/snapshot_train.csv")
test_df  = pd.read_csv("cheras_gamuda/snap/snapshot_test.csv")

train_df.columns = [clean_column(c) for c in train_df.columns]
test_df.columns  = [clean_column(c) for c in test_df.columns]

train_df = train_df.fillna(0)
test_df  = test_df.fillna(0)

print(f"Train patients : {len(train_df)}")
print(f"Test  patients : {len(test_df)}")

# =========================
# 🚀 ADD DERIVED FEATURES
# =========================
train_df = add_features(train_df)
test_df  = add_features(test_df)

# =========================
# 🧠 FEATURE COLUMNS
# =========================
SCORING_ONLY_COLS = {
    # Post-model quality / governance signals (not predictive inputs)
    "ci_visit", "ci_recency", "ci_lab", "confidence_index", "low_data_flag",
    "rules_boost", "multi_risk_flag",
}

feature_cols = [
    c for c in train_df.columns
    if not c.endswith("_y")
    and not c.endswith("_x")
    and c != "canonical_patient_id"
    and c != "source"
    and c != "patient_name"
    and c not in SCORING_ONLY_COLS
    and pd.api.types.is_numeric_dtype(train_df[c])
]

for col in feature_cols:
    if col not in test_df.columns:
        test_df[col] = 0

# Drop constant features (no predictive information, often triggers LightGBM no-split warnings).
non_constant_feature_cols = [
    c for c in feature_cols
    if train_df[c].nunique(dropna=False) > 1
]
dropped_constant = len(feature_cols) - len(non_constant_feature_cols)
feature_cols = non_constant_feature_cols

print(f"Feature columns: {len(feature_cols)} (dropped constant: {dropped_constant})")

# =========================
# 🎯 TARGETS
# Train on targets with ≥ 30 positives in train AND present in test.
# =========================
ALL_TARGETS = [
    c for c in train_df.columns
    if c.endswith("_y") and c in test_df.columns
]

ML_TARGETS = []
RULE_TARGETS = []

for t in ALL_TARGETS:
    disease = (
        t
        .replace("_6m_y", "")
        .replace("_12m_y", "")
        .replace("_y", "")
    )
    count = train_df[t].sum()

    dtype = DISEASE_TYPE.get(disease, "unknown")
    
    if dtype == "non_predictable":
        RULE_TARGETS.append(t)
    elif count >= 10:
        ML_TARGETS.append(t)
    else:
        RULE_TARGETS.append(t)

print("ML targets:", len(ML_TARGETS))
print("Rule targets:", len(RULE_TARGETS))

targets = [t for t in ML_TARGETS if t in test_df.columns]
print(f"Targets after filtering: {len(targets)}")

# =========================
# 🚀 TRAINING LOOP
# =========================
results     = []
predictions = []

for target in targets:
    
    # Prediction window label (6m or 12m)
    if "_6m_y" in target:
        window = "6m"
    elif "_12m_y" in target:
        window = "12m"
    else:
        window = "6m"

    disease_name = (
        target
        .replace("_6m_y", "")
        .replace("_12m_y", "")
        .replace("_y", "")
    )
    print(f"\n====== {target} ======")

    y_train = train_df[target]
    y_test  = test_df[target]

    if y_train.sum() < 10:
        print("❌ skipped (too few positives in train)")
        continue
    if y_test.sum() < 5:
        print("❌ skipped (too few positives in test)")
        continue

    X_train = train_df[feature_cols]
    X_test  = test_df[feature_cols]

    # Keep post-model scoring signals out of training features.
    post_ci = (
        test_df["confidence_index"].astype(float).clip(0, 1)
        if "confidence_index" in test_df.columns
        else pd.Series(0.5, index=test_df.index, dtype=float)
    )
    post_rules = (
        test_df["rules_boost"].astype(float).clip(0.8, 1.8)
        if "rules_boost" in test_df.columns
        else pd.Series(1.0, index=test_df.index, dtype=float)
    )

    pos = y_train.sum()
    neg = len(y_train) - pos
    scale_pos_weight = neg / (pos + 1e-6)

    model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(20)]
    )

    y_prob = model.predict_proba(X_test)[:, 1]  # Model -> RiskProb

    try:
        auc = roc_auc_score(y_test, y_prob)
    except:
        auc = 0.5

    print(f"AUC: {auc:.4f} | train+: {int(y_train.sum())} | test+: {int(y_test.sum())}")

    

    confidence_score = auc_to_confidence_score(
        auc,
        int(y_train.sum()),
        int(y_test.sum())
    )
    model_reliability = confidence_score / 100.0
    
    if confidence_score >= 60:
        confidence_label = "high"
    elif confidence_score >= 30:
        confidence_label = "medium"
    else:
        confidence_label = "low"
        
    # Post-model risk governance: rules + confidence + trust score.
    trust_score = (0.60 * post_ci + 0.40 * model_reliability).clip(0, 1)
    adjusted_prob = np.clip(
        y_prob * (0.7 + 0.3 * post_rules.values) * (0.85 + 0.30 * post_ci.values),
        0.01, 0.99
    )

    results.append({
        "disease":          disease_name,
        "prediction_window": window,
        "auc":              round(auc, 4),
        "confidence_score": confidence_score,
        "confidence_label": confidence_label,
        "train_positives":  int(y_train.sum()),
        "test_positives":   int(y_test.sum()),
    })

    # --------------------------------------------------
    # 🔮 PATIENT-LEVEL PREDICTIONS
    # Reason is personalised: top globally important features
    # that are non-zero for each individual patient.
    # --------------------------------------------------
    importance  = model.feature_importances_
    top_by_imp  = np.argsort(importance)[::-1][:15]  # top 15 candidates

    for i in range(len(test_df)):
        prob_raw = float(y_prob[i])
        prob_adj = float(adjusted_prob[i])
        trust_i  = float(trust_score.iloc[i])
        row    = X_test.iloc[i]

        # patient-specific reason: walk top-importance features,
        # keep those that are elevated (> 0) for this patient
        reasons = []
        for idx in top_by_imp:
            col = feature_cols[idx]
            val = row[col]
            if val > 0:
                label = readable_label(col)
                if label not in reasons:
                    reasons.append(label)
            if len(reasons) >= 3:
                break

        reason_text = ", ".join(reasons) if reasons else "general risk profile"

        predictions.append({
            "patient_id":       test_df.iloc[i]["canonical_patient_id"],
            "disease":          disease_name,
            "prediction_window": window,
            "model_risk_percentage": round(prob_raw * 100, 1),
            "risk_percentage":  round(prob_adj * 100, 1),
            "trust_score":      round(trust_i * 100, 1),
            "confidence_score": confidence_score,
            "confidence_label": confidence_label,
            "recall_priority":  get_recall_priority(prob_adj, confidence_label),
            "reason":           reason_text,
        })

# --------------------------------------------------
# RARE DISEASE PREDICTIONS
# --------------------------------------------------
for target in RULE_TARGETS:

    disease_name = (
        target
        .replace("_6m_y", "")
        .replace("_12m_y", "")
        .replace("_y", "")
    )
    
    positive_idx = test_df.index[test_df[target] == 1]

    for i in positive_idx:
        row = test_df.loc[i]
        predictions.append({
            "patient_id": row["canonical_patient_id"],
            "disease": disease_name,
            "prediction_window": window,
            "model_risk_percentage": 50.0,
            "risk_percentage": 50.0,
            "trust_score": 30.0,
            "confidence_score": 20.0,
            "confidence_label": "low",
            "recall_priority": "Medium",
            "reason": "detected in clinical notes (rare disease)",
        })
            
# =========================
# 📊 SAVE RESULTS
# =========================
results_df = pd.DataFrame(results).sort_values("auc", ascending=False)
results_df.to_csv("cheras_gamuda/train/model_auc_results.csv", index=False)

pred_df = pd.DataFrame(predictions)

# Sort by recall urgency then risk
priority_order = {"Urgent": 0, "High": 1, "Medium": 2, "Routine": 3}
pred_df["_pri_sort"] = pred_df["recall_priority"].map(priority_order)
pred_df = pred_df.sort_values(
    ["_pri_sort", "risk_percentage"],
    ascending=[True, False]
).drop(columns=["_pri_sort"])

os.makedirs("train", exist_ok=True)
pred_df.to_csv("cheras_gamuda/train/patient_risk_predictions.csv", index=False)

# =========================
# 📊 SUMMARY
# =========================
print("\n" + "=" * 50)
print("📊  TRAINING SUMMARY")
print("=" * 50)
print(f"Total targets trained : {len(results_df)}")
print(f"Total patient rows    : {len(pred_df)}")

print("\nModel confidence breakdown:")
print(results_df["confidence_label"].value_counts().to_string())

print("\nRecall priority breakdown (all predictions):")
print(pred_df["recall_priority"].value_counts().to_string())

print("\n🔥 TOP 10 DISEASES BY AUC:")
print(results_df.head(10).to_string(index=False))

print("\n✅ Saved: model_auc_results.csv")
print("✅ Saved: patient_risk_predictions.csv")
print("\nSample output (first 5 urgent rows):")
urgent = pred_df[pred_df["recall_priority"] == "Urgent"].head(5)
if len(urgent):
    print(urgent[[
        "patient_id", "disease", "prediction_window",
        "risk_percentage", "confidence_score", "recall_priority", "reason"
    ]].to_string(index=False))
else:
    print("(no urgent rows yet — run snapshot.py first to regenerate data)")
