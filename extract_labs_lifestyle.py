# ======================================================
# TEXT EXTRACTION MODULE — PRODUCTION V2 (TKS SYSTEM)
# ======================================================

import re
import numpy as np
import pandas as pd

INPUT_FILE = "cheras_gamuda/clean/cheras_gamuda_llm_labels_final.csv"
OUTPUT_FILE = "cheras_gamuda/clean/cheras_gamuda_extracted_labs_lifestyle.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

# normalize
df["doctor_notes_clean"] = df["doctor_notes_clean"].astype(str).str.lower()

# ======================================================
# 🔧 HELPER
# ======================================================

def extract_number(text, pattern):
    match = re.search(pattern, text)
    if match:
        try:
            return float(match.group(1))
        except:
            return np.nan
    return np.nan


def extract_lab_loose(text, keyword):
    pattern = rf"{keyword}\s*[\(:\-]?\s*(\d+\.?\d*)"
    match = re.search(pattern, text)
    if match:
        return float(match.group(1))
    return np.nan


# ======================================================
# 🧪 LAB EXTRACTION (STANDARD + MESSY)
# ======================================================

print("Extracting labs...")

LAB_PATTERNS = {
    "hba1c_from_text": r"hba1c\s*[:\-]?\s*(\d+\.?\d*)",
    "ldl_from_text": r"ldl\s*[:\-]?\s*(\d+\.?\d*)",
    "hdl_from_text": r"hdl\s*[:\-]?\s*(\d+\.?\d*)",
    "tsh_from_text": r"tsh\s*[:\-]?\s*(\d+\.?\d*)",
}

for col, pattern in LAB_PATTERNS.items():
    df[col] = df["doctor_notes_clean"].apply(lambda x: extract_number(x, pattern))

# messy formats
df["triglycerides_from_text"] = df["doctor_notes_clean"].apply(
    lambda x: extract_number(x, r"(?:tg|triglycerides)\s*[:\-]?\s*(\d+\.?\d*)")
)

df["total_cholesterol_from_text"] = df["doctor_notes_clean"].apply(
    lambda x: extract_number(x, r"(?:tc|total cholesterol)\s*[:\-]?\s*(\d+\.?\d*)")
)

df["egfr_from_text"] = df["doctor_notes_clean"].apply(
    lambda x: extract_number(x, r"(?:egfr|e g f r)\s*[:\-]?\s*(\d+\.?\d*)")
)

# advanced labs
df["albumin_from_text"] = df["doctor_notes_clean"].apply(lambda x: extract_lab_loose(x, "albumin"))
df["total_protein_from_text"] = df["doctor_notes_clean"].apply(lambda x: extract_lab_loose(x, "total protein"))
df["uric_acid_from_text"] = df["doctor_notes_clean"].apply(lambda x: extract_lab_loose(x, "uric acid"))
df["creatinine_from_text"] = df["doctor_notes_clean"].apply(lambda x: extract_lab_loose(x, "creatinine"))

# liver flags
df["alt_high_flag"] = df["doctor_notes_clean"].str.contains("alt.*high").astype(int)
df["ast_high_flag"] = df["doctor_notes_clean"].str.contains("ast.*high").astype(int)
df["alp_high_flag"] = df["doctor_notes_clean"].str.contains("alkaline phosphatase.*high").astype(int)

# ======================================================
# ❤️ VITALS EXTRACTION
# ======================================================

print("Extracting vitals...")

def extract_bp(text):
    match = re.search(r"bp[:\s]*(\d{2,3})/(\d{2,3})", text)
    if match:
        return int(match.group(1)), int(match.group(2))
    return np.nan, np.nan

def extract_sbp_range(text):
    match = re.search(r"sbp[:\s]*(\d{2,3})[-–](\d{2,3})", text)
    if match:
        low = int(match.group(1))
        high = int(match.group(2))
        return (low + high) / 2
    return np.nan

df["sbp_range_from_text"] = df["doctor_notes_clean"].apply(extract_sbp_range)

def extract_pulse(text):
    match = re.search(r"(pr|pulse)[:\s]*(\d{2,3})", text)
    if match:
        return int(match.group(2))
    return np.nan

df[["sbp_from_text", "dbp_from_text"]] = df["doctor_notes_clean"].apply(
    lambda x: pd.Series(extract_bp(x))
)

df["pulse_from_text"] = df["doctor_notes_clean"].apply(extract_pulse)

# ======================================================
# 🚬 LIFESTYLE
# ======================================================

print("Extracting lifestyle...")

def extract_smoking(text):
    if "non smoker" in text or "non-smoker" in text:
        return 0
    if "smoker" in text:
        return 1
    return np.nan

def extract_alcohol(text):
    if "non alcoholic" in text or "non-alcoholic" in text:
        return 0
    if "alcohol" in text:
        return 1
    return np.nan

df["smoker"] = df["doctor_notes_clean"].apply(extract_smoking)
df["alcohol"] = df["doctor_notes_clean"].apply(extract_alcohol)

# ======================================================
# 🧬 FAMILY HISTORY
# ======================================================

print("Extracting family history...")

df["family_htn"] = df["doctor_notes_clean"].str.contains("family.*htn|mother.*htn|father.*htn").astype(int)
df["family_dm"] = df["doctor_notes_clean"].str.contains("family.*dm|diabetes").astype(int)
df["family_cancer"] = df["doctor_notes_clean"].str.contains("family.*cancer|ca").astype(int)

# ======================================================
# 💊 DISEASE SIGNALS
# ======================================================

print("Extracting disease signals...")

DISEASE_PATTERNS = {
    "dm_flag": r"\bdm\b|\bdiabetes\b",
    "htn_flag": r"\bhtn\b|\bhypertension\b",
    "dyslipidemia_flag": r"dyslipidemia|hyperlipidemia",
    "ckd_flag": r"ckd|chronic kidney disease",
    "thyroid_flag": r"hypothyroid|hyperthyroid",
}

for col, pattern in DISEASE_PATTERNS.items():
    df[col] = df["doctor_notes_clean"].str.contains(pattern).astype(int)

# ======================================================
# 🧠 CLINICAL FLAGS
# ======================================================

print("Extracting clinical severity...")

df["edema_flag"] = df["doctor_notes_clean"].str.contains("swelling|edema|oedema").astype(int)
df["bloating_flag"] = df["doctor_notes_clean"].str.contains("bloating").astype(int)
df["malnutrition_flag"] = df["doctor_notes_clean"].str.contains("low protein|low albumin").astype(int)

# ======================================================
# 🔗 MERGE INTO MAIN FEATURES
# ======================================================

print("Merging extracted values...")

def merge_value(structured, text):
    if pd.notna(structured):
        return structured
    return text

# labs
for lab in [
    "hba1c","ldl","hdl","triglycerides",
    "total_cholesterol","tsh","egfr",
    "creatinine","albumin","total_protein","uric_acid"
]:
    text_col = f"{lab}_from_text"
    if text_col in df.columns:
        df[lab] = df.apply(
            lambda row: merge_value(row.get(lab, np.nan), row[text_col]),
            axis=1
        )

# vitals
df["systolic_bp"] = df.apply(
    lambda row: row["systolic_bp"]
    if pd.notna(row.get("systolic_bp"))
    else (
        row["sbp_from_text"]
        if pd.notna(row["sbp_from_text"])
        else row["sbp_range_from_text"]
    ),
    axis=1
)

df["diastolic_bp"] = df.apply(
    lambda row: merge_value(row.get("diastolic_bp", np.nan), row["dbp_from_text"]),
    axis=1
)

# ======================================================
# SAVE
# ======================================================

df.to_csv(OUTPUT_FILE, index=False)

print(f"\nDONE - saved to {OUTPUT_FILE}")