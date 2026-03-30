"""
SNAPSHOT BUILDER — PRODUCTION VERSION (TKS SYSTEM)

✔ Uses CLEANED dataset (FINAL)
✔ NO double explode
✔ NO leakage (strict ≤ snapshot_date)
✔ Includes:
    - Visit features
    - Lab features (last, mean, slope)
    - Allergy parsing
    - Lifestyle placeholders
    - Chronic history flags
    - Behaviour flags
    
✔ Outputs:
    snap/snapshot_train.csv
    snap/snapshot_test.csv
"""

import pandas as pd
import numpy as np
import json
import os
import re
import html
import warnings

# ======================================================
# 📁 CONFIG
# ======================================================
INPUT_FILE = "cheras_gamuda/clean/cheras_gamuda_extracted_labs_lifestyle.csv"
RAW_MAPPED_FILE = "cheras_gamuda/raw/consultations_mapped.csv"
OUTPUT_DIR = "cheras_gamuda/snap"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ======================================================
# 🧪 LAB COLUMNS
# ======================================================
LAB_COLUMNS = [
    "hba1c", "fasting_glucose", "random_glucose",
    "total_cholesterol", "ldl", "hdl", "triglycerides",
    "creatinine", "egfr", "urea",
    "alt", "ast", "alp", "bilirubin",
    "tsh", "ft4", "ft3",
    "hemoglobin", "wbc", "platelet",
    "crp", "esr", 
    "sodium", "potassium",
    "uric_acid", "vitamin_d", "vitamin_b12"
]

# ======================================================
# 🩺 SYMPTOM SIGNALS FROM DOCTOR NOTES
# These are lightweight, primary-care oriented symptom flags.
# ======================================================
SYMPTOM_KEYWORDS = {
    "dizziness": [" dizzy ", " dizziness ", " vertigo ", " lightheaded ", " light headed "],
    "chest_pain": [" chest pain ", " angina "],
    "chest_tightness_during_exertion": [
        " chest tightness ", " exertional chest pain ", " chest pain on exertion ",
        " chest discomfort on exertion ", " angina "
    ],
    "syncope": [" faint ", " syncope "],
    "breath_shortness": [" shortness of breath ", " breathless "],
    "breath_shortness_climbing_stairs": [
        " shortness of breath on exertion ", " breathless on exertion ",
        " dyspnea on exertion ", " breathless climbing stairs ", " sob on exertion "
    ],
    "wheezing": [" wheeze ", " wheezing "],
    "polyuria": [" polyuria ", " frequent urination ", " urinating often ", " passing urine often "],
    "polydipsia": [" polydipsia ", " excessive thirst ", " very thirsty "],
    "unintentional_weight_loss": [" unintentional weight loss ", " losing weight ", " loss of weight ", " weight loss"],
    "fatigue": [" fatigue ", " tiredness ", " lethargy ", " easily tired "],
    "blurred_vision": [" blurred vision ", " blurry vision "],
    "palpitations": [" palpitations ", " palpitation "],
    "edema": [" leg swelling ", " ankle swelling ", " pedal edema ", " oedema ", " edema "],
    "chronic_cough": [" chronic cough ", " prolonged cough ", " persistent cough "],
    "sputum": [" sputum ", " phlegm "],
    "headache": [" headache "],
    "foamy_urine": [" foamy urine "],
    "abdominal_pain": [" abdominal pain ", " stomach pain "],
    "epigastric_pain": [" epigastric pain ", " gastric pain "],
    "bloating": [" bloating "],
    "nausea": [" nausea "],
    "heat_intolerance": [" heat intolerance "],
    "cold_intolerance": [" cold intolerance "],
    "low_mood": [" depressed ", " low mood "],
    "anxiety_symptom": [" anxiety ", " anxious "],
    "sleep_disturbance": [" insomnia ", " poor sleep "],
    "fever": [" fever ", " febrile ", " pyrexia "],
    "sore_throat": [" sore throat ", " throat pain "],
    "runny_nose": [" runny nose ", " rhinorrhea ", " rhinorrhoea "],
    "nasal_congestion": [" nasal congestion ", " blocked nose ", " stuffy nose "],
    "sneezing": [" sneezing ", " sneeze "],
    "dysuria": [" dysuria ", " painful urination ", " burning urination ", " burning micturition "],
    "urinary_frequency": [" urinary frequency ", " frequent urination ", " urine frequency "],
    "hematuria": [" hematuria ", " blood in urine ", " bloody urine "],
    "flank_pain": [" flank pain ", " loin pain ", " renal angle pain "],
    "nocturia": [" nocturia ", " waking up to urinate "],
    "diarrhea": [" diarrhea ", " diarrhoea ", " loose stool ", " loose motion "],
    "constipation": [" constipation ", " hard stool "],
    "vomiting": [" vomiting ", " vomit "],
    "heartburn_reflux": [" heartburn ", " acid reflux ", " reflux ", " regurgitation "],
    "rectal_bleeding": [" rectal bleeding ", " blood per rectum ", " fresh blood in stool "],
    "joint_pain": [" joint pain ", " arthralgia ", " painful joints "],
    "back_pain": [" back pain ", " low back pain ", " lumbago "],
    "muscle_pain": [" muscle pain ", " myalgia "],
    "rash": [" rash ", " skin eruption ", " erythematous patches "],
    "itching": [" itching ", " itch ", " pruritus "],
    "hair_loss": [" hair loss ", " alopecia ", " hair fall "],
    "pelvic_pain": [" pelvic pain ", " lower pelvic pain "],
    "vaginal_discharge": [" vaginal discharge ", " pv discharge "],
    "menstrual_irregularity": [" irregular menses ", " irregular menstruation ", " menstrual irregularity "],
    "snoring": [" snoring ", " loud snore "],
    "witnessed_apnea": [" witnessed apnea ", " witnessed apnoea ", " stop breathing during sleep "],
    "daytime_sleepiness": [" daytime sleepiness ", " excessive daytime sleepiness ", " sleepy during day "],
    "weakness": [" weakness ", " generalized weakness ", " generalised weakness "],
    "numbness": [" numbness ", " paraesthesia ", " paresthesia ", " tingling "],
    "seizure_symptom": [" seizure ", " fits ", " convulsion "],
    "tremor": [" tremor ", " shaking "],
    "memory_problem": [" memory loss ", " forgetful ", " poor memory "],
    "jaundice_symptom": [" jaundice ", " yellow eyes ", " yellow skin "],
}

# If any of these raw columns appear in future datasets, they are merged into
# the same canonical symptom features used by the model.
SYMPTOM_ALIAS_MAP = {
    "shortness_of_breath_climbing_stairs": "breath_shortness_climbing_stairs",
    "shortness_of_breath_when_walking_uphill": "breath_shortness_climbing_stairs",
    "blurred_vision_that_fluctuates": "blurred_vision",
    "blurred_vision_in_severe_cases": "blurred_vision",
    "daytime_sleepiness": "fatigue",
    "persistent_fatigue": "fatigue",
    "ankle_swelling": "edema",
    "leg_swelling_evening": "edema",
    "foamy_urine": "edema",
    "wheezing": "wheezing",
    "palpitations_during_stress": "palpitations",
    "dizziness_when_standing": "dizziness",
    "weight_loss_unintentionally": "unintentional_weight_loss",
    "painful_urination": "dysuria",
    "frequent_urination": "urinary_frequency",
    "blood_in_urine": "hematuria",
    "recurrent_fever": "fever",
    "shortness_of_breath": "breath_shortness",
    "acid_reflux": "heartburn_reflux",
    "joint_pain": "joint_pain",
    "back_pain": "back_pain",
    "skin_rash": "rash",
    "itchy_skin": "itching",
    "daytime_sleepiness": "daytime_sleepiness",
}

# These are merged with text-derived symptoms so that low-frequency diseases
# still contribute clinically relevant symptom evidence.
DISEASE_EXACT_SYMPTOM_MAP = {
    "t2dm": ["polyuria", "polydipsia", "fatigue", "blurred_vision", "unintentional_weight_loss"],
    "gdm": ["polyuria", "polydipsia", "fatigue", "blurred_vision"],
    "hypertension": ["headache", "dizziness"],
    "dyslipidemia": ["chest_pain", "chest_tightness_during_exertion"],
    "ckd": ["edema", "foamy_urine", "fatigue", "breath_shortness"],
    "esrf": ["edema", "foamy_urine", "fatigue", "breath_shortness", "nausea"],
    "uti": ["dysuria", "urinary_frequency", "abdominal_pain", "fever", "hematuria"],
    "nephrolithiasis": ["flank_pain", "hematuria", "nausea"],
    "gout": ["joint_pain"],
    "osteoarthritis": ["joint_pain", "back_pain"],
    "rheumatoid_arthritis": ["joint_pain", "fatigue"],
    "gerd": ["heartburn_reflux", "epigastric_pain", "nausea", "chronic_cough"],
    "gastritis": ["epigastric_pain", "nausea", "bloating"],
    "h_pylori": ["epigastric_pain", "bloating", "nausea"],
    "ibs": ["abdominal_pain", "bloating", "diarrhea", "constipation"],
    "colitis": ["abdominal_pain", "diarrhea", "rectal_bleeding"],
    "ulcerative_colitis": ["abdominal_pain", "diarrhea", "rectal_bleeding"],
    "peptic_ulcer_disease": ["epigastric_pain", "nausea"],
    "asthma": ["breath_shortness", "wheezing", "chronic_cough"],
    "copd": ["breath_shortness", "wheezing", "chronic_cough", "sputum"],
    "allergic_rhinitis": ["runny_nose", "nasal_congestion", "sneezing"],
    "eczema": ["rash", "itching"],
    "psoriasis": ["rash", "itching"],
    "vaginal_candidiasis": ["vaginal_discharge", "itching"],
    "candidiasis": ["itching", "rash"],
    "bph": ["urinary_frequency", "nocturia"],
    "obstructive_sleep_apnea": ["snoring", "witnessed_apnea", "daytime_sleepiness", "fatigue"],
    "hyperthyroidism": ["palpitations", "heat_intolerance", "unintentional_weight_loss", "anxiety_symptom"],
    "hypothyroidism": ["fatigue", "cold_intolerance", "constipation", "low_mood", "hair_loss"],
    "graves_disease": ["palpitations", "heat_intolerance", "unintentional_weight_loss", "anxiety_symptom"],
    "hashimoto_thyroiditis": ["fatigue", "cold_intolerance", "constipation", "hair_loss"],
    "mdd": ["low_mood", "sleep_disturbance", "fatigue"],
    "anxiety": ["anxiety_symptom", "palpitations", "sleep_disturbance"],
    "generalized_anxiety_disorder": ["anxiety_symptom", "palpitations", "sleep_disturbance"],
    "stroke": ["weakness", "numbness", "dizziness"],
    "tia": ["weakness", "numbness", "dizziness"],
    "epilepsy": ["seizure_symptom"],
    "parkinson_disease": ["tremor", "dizziness", "memory_problem"],
    "liver_cirrhosis": ["edema", "abdominal_pain", "jaundice_symptom", "fatigue"],
    "cholelithiasis": ["abdominal_pain", "nausea"],
    "nafld": ["abdominal_pain", "fatigue"],
    "hepatitis_b": ["fatigue", "abdominal_pain", "jaundice_symptom", "nausea"],
    "hepatitis_c": ["fatigue", "abdominal_pain", "jaundice_symptom", "nausea"],
}

DISEASE_PATTERN_SYMPTOM_RULES = [
    (["cancer", "carcinoma", "neoplasm", "lymphoma"], ["unintentional_weight_loss", "fatigue", "low_mood"]),
    (["thyroid", "goiter", "goitre"], ["palpitations", "fatigue", "heat_intolerance", "cold_intolerance"]),
    (["renal", "nephro", "kidney", "ckd", "esrf"], ["edema", "foamy_urine", "fatigue"]),
    (["hepat", "liver", "cirrhosis"], ["fatigue", "abdominal_pain", "jaundice_symptom"]),
    (["asthma", "copd", "tb", "lung"], ["breath_shortness", "chronic_cough", "sputum"]),
    (["arthritis", "spondyl", "spine", "disc"], ["joint_pain", "back_pain"]),
    (["dermat", "eczema", "psoriasis", "pemphigoid", "lichen", "rosacea"], ["rash", "itching"]),
    (["depress", "anxiety", "bipolar"], ["low_mood", "anxiety_symptom", "sleep_disturbance"]),
    (["arrhythmia", "atrial", "cardio", "heart", "angina", "ihd"], ["palpitations", "chest_pain", "breath_shortness"]),
]

RAW_NOTE_EXCLUDE = {"note_possible_leakage_statement", "note_signal_count"}
RAW_NOTE_TO_CANONICAL = {
    "note_polyuria": "polyuria",
    "note_thirst": "polydipsia",
    "note_blurred_vision": "blurred_vision",
    "note_tingling_feet": "numbness",
    "note_headache": "headache",
    "note_dizziness": "dizziness",
    "note_chest_pain": "chest_pain",
    "note_exertional_chest_pain": "chest_tightness_during_exertion",
    "note_palpitations": "palpitations",
    "note_shortness_of_breath": "breath_shortness",
    "note_snoring": "snoring",
    "note_wheeze": "wheezing",
    "note_nocturnal_cough": "chronic_cough",
    "note_heartburn": "heartburn_reflux",
    "note_acid_regurgitation": "heartburn_reflux",
    "note_bloating": "bloating",
    "note_epigastric_pain": "epigastric_pain",
    "note_foamy_urine": "foamy_urine",
    "note_ankle_swelling": "edema",
    "note_podagra": "joint_pain",
    "note_red_swollen_joint": "joint_pain",
    "note_heat_intolerance": "heat_intolerance",
    "note_cold_intolerance": "cold_intolerance",
    "note_weight_loss": "unintentional_weight_loss",
    "note_tremor": "tremor",
    "note_fatigue": "fatigue",
    "note_fever": "fever",
    "note_sore_throat": "sore_throat",
    "note_cough": "chronic_cough",
    "note_runny_nose": "runny_nose",
}

NOTE_RISK_KEYWORDS = {
    # HPV / sexual health context
    "hpv_positive_history": [" hpv+ ", " hpv positive ", " hpv type ", " human papillomavirus "],
    "pap_smear_screening": [" pap smear ", " pap test ", " cervical screening ", " colposcopy "],
    "std_screening": [" std screen ", " std test ", " sti screen ", " sti test ", " vdrl ", " hiv test "],
    "sexual_exposure_risk": [" unprotected sex ", " multiple partners ", " new partner ", " partner has ", " oral sex "],

    # General chronic-risk context across diseases
    "smoking_exposure_risk": [" smoker ", " smoking ", " pack year "],
    "alcohol_exposure_risk": [" alcohol use ", " alcoholic ", " binge drinking "],
    "tb_exposure_risk": [" tb contact ", " contact with tb ", " household tb ", " tuberculosis exposure "],
    "hepatitis_exposure_risk": [" needle stick ", " blood transfusion ", " iv drug ", " tattoo exposure "],

    # Screening/monitoring context for non-HPV diseases
    "metabolic_screening": [" hba1c ", " fasting glucose ", " lipid profile ", " cholesterol panel "],
    "renal_screening": [" egfr ", " creatinine ", " urine acr ", " uacr "],
    "thyroid_screening": [" tsh ", " ft4 ", " thyroid function "],
    "cardio_screening": [" ecg ", " echocardiogram ", " stress test ", " treadmill test "],
    "cancer_screening": [" mammogram ", " colonoscopy ", " fit test ", " psa ", " pap smear "],
}

NEGATION_TERMS = [
    " no ", " not ", " denies ", " deny ", " denied ", " without ",
    " nil ", " no c/o ", " no complain ", " no complaint ",
]

# ======================================================
# 🧠 SNAPSHOT CONFIG
# ======================================================
CONFIGS = [
    {"snapshot_date": "2025-04-30", "name": "TRAIN"},
    {"snapshot_date": "2025-07-31", "name": "TEST"},
]

# ======================================================
# 📊 LOAD DATA
# ======================================================
print("Loading cleaned dataset...")
df = pd.read_csv(INPUT_FILE, encoding="latin1", low_memory=False)

df["record_date"] = pd.to_datetime(df["record_date"], errors="coerce")
df = df[df["record_date"].notna()].copy()

# Optional enrichment: ingest all structured note_* symptom signals from
# mapped raw consultations, then merge by visit id if available.
if os.path.exists(RAW_MAPPED_FILE) and "id" in df.columns:
    try:
        raw_head = pd.read_csv(RAW_MAPPED_FILE, nrows=1, low_memory=False, encoding="latin1")
        raw_note_cols = [c for c in raw_head.columns if c.startswith("note_")]
        if raw_note_cols:
            use_cols = ["consultation_id"] + raw_note_cols
            raw_notes = pd.read_csv(
                RAW_MAPPED_FILE,
                usecols=lambda c: c in use_cols,
                low_memory=False,
                encoding="latin1",
            ).rename(columns={"consultation_id": "id"})

            raw_notes["id"] = raw_notes["id"].astype(str).str.strip()
            df["id"] = df["id"].astype(str).str.strip()

            for c in raw_note_cols:
                raw_notes[c] = pd.to_numeric(raw_notes[c], errors="coerce").fillna(0)
            raw_notes = raw_notes.groupby("id", as_index=False)[raw_note_cols].max()

            df = df.merge(raw_notes, on="id", how="left")
            for c in raw_note_cols:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
            print(f"Merged structured note symptoms: {len(raw_note_cols)} columns from {RAW_MAPPED_FILE}")
    except Exception as e:
        print(f"Warning: could not merge mapped note symptom columns ({e})")

# ======================================================
# 🧠 HELPER FUNCTIONS
# ======================================================

def compute_slope(x, col):
    """
    Robust linear slope per patient for a given column.
    Returns 0 when there is insufficient or unstable data.
    """
    if col not in x.columns or "record_date" not in x.columns or len(x) < 2:
        return 0.0

    tmp = x[["record_date", col]].copy()
    tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
    tmp = tmp.dropna(subset=["record_date", col])
    if len(tmp) < 2:
        return 0.0

    tmp = tmp.sort_values("record_date")
    tmp["days"] = (tmp["record_date"] - tmp["record_date"].min()).dt.days.astype(float)
    tmp = tmp[np.isfinite(tmp["days"]) & np.isfinite(tmp[col])]
    if len(tmp) < 2:
        return 0.0

    # Multiple measurements on the same day can destabilize fitting.
    daily = tmp.groupby("days", as_index=False)[col].mean()
    if len(daily) < 2:
        return 0.0

    xv = daily["days"].to_numpy(dtype=float)
    yv = daily[col].to_numpy(dtype=float)

    # Zero variance in x cannot define a slope.
    if np.nanmax(xv) == np.nanmin(xv):
        return 0.0

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=np.RankWarning)
            slope = np.polyfit(xv, yv, 1)[0]
        if not np.isfinite(slope):
            return 0.0
        return float(slope)
    except Exception:
        return 0.0

def count_visits(df_dedup, pid, days, SNAPSHOT_DATE):
    start = SNAPSHOT_DATE - pd.Timedelta(days=days)
    return df_dedup[
        (df_dedup["canonical_patient_id"] == pid) &
        (df_dedup["record_date"] >= start) &
        (df_dedup["record_date"] <= SNAPSHOT_DATE)
    ].shape[0]

def normalize_status(s):
    x = str(s).strip().lower()
    if x in {"attended", "seen", "completed"}:
        return "attended"
    if x in {"cancelled", "canceled", "no_show", "noshow"}:
        return "cancelled"
    return x

# ======================================================
# 🤧 ALLERGY PARSING
# ======================================================
def extract_allergy_names(text):
    if pd.isna(text):
        return []
    try:
        data = json.loads(text)
        return [str(x.get("name", "")).lower() for x in data]
    except:
        return []

def has_severe_reaction(text):
    try:
        data = json.loads(text)
        for item in data:
            r = str(item.get("reaction", "")).lower()
            if "anaphylaxis" in r or "angioedema" in r:
                return 1
    except:
        pass
    return 0

def _has_non_negated_term(text, term):
    """Return True if term appears without nearby negation."""
    start = 0
    while True:
        idx = text.find(term, start)
        if idx == -1:
            return False
        left = max(0, idx - 35)
        context = text[left: idx + len(term)]
        if not any(neg in context for neg in NEGATION_TERMS):
            return True
        start = idx + 1

def extract_symptoms(text):
    if pd.isna(text):
        return {k: 0 for k in SYMPTOM_KEYWORDS}

    txt = f" {str(text).lower()} "

    def has_term(term):
        start = 0
        while True:
            idx = txt.find(term, start)
            if idx == -1:
                return False

            # check ONLY nearby context
            left = max(0, idx - 30)
            context = txt[left: idx + len(term)]

            if not any(n in context for n in NEGATION_TERMS):
                return True

            start = idx + 1

    return {
        k: int(any(has_term(t) for t in terms))
        for k, terms in SYMPTOM_KEYWORDS.items()
    }

def normalize_note_text(text):
    if pd.isna(text):
        return " "
    t = html.unescape(str(text).lower())
    t = t.replace("<br />", " ").replace("<br/>", " ").replace("<br>", " ")
    t = re.sub(r"<[^>]+>", " ", t)
    t = t.replace("&nbsp;", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return f" {t} "

def _pick_last_number(matches, low=None, high=None):
    vals = []
    for m in matches:
        try:
            v = float(m)
        except Exception:
            continue
        if low is not None and v < low:
            continue
        if high is not None and v > high:
            continue
        vals.append(v)
    return vals[-1] if vals else np.nan

def extract_labs_from_notes(text):
    t = normalize_note_text(text)
    return {
        "hba1c": _pick_last_number(re.findall(r"(?:hba1c|hb\s*a1c)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 3, 20),
        "fasting_glucose": _pick_last_number(re.findall(r"(?:fasting(?:\s+blood\s+sugar|\s+glucose)?|fbs)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 2, 30),
        "total_cholesterol": _pick_last_number(re.findall(r"(?:\btc\b|total cholesterol)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 1, 20),
        "ldl": _pick_last_number(re.findall(r"(?:\bldl\b)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 0.5, 15),
        "hdl": _pick_last_number(re.findall(r"(?:\bhdl\b)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 0.2, 5),
        "triglycerides": _pick_last_number(re.findall(r"(?:\btg\b|triglycerides?)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 0.2, 25),
        "egfr": _pick_last_number(re.findall(r"(?:\begfr\b)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 1, 200),
        "creatinine": _pick_last_number(re.findall(r"(?:\bcreatinine\b)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 10, 2000),
        "ast": _pick_last_number(re.findall(r"(?:\bast\b)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 1, 2000),
        "tsh": _pick_last_number(re.findall(r"(?:\btsh\b)\s*[:=]?\s*(\d+(?:\.\d+)?)", t), 0.01, 200),
    }

def extract_social_family_from_notes(text):
    t = normalize_note_text(text)
    out = {
        "smoker": np.nan,
        "bottles_per_week": np.nan,
        "family_history_htn": np.nan,
        "family_history_dm": np.nan,
        "family_history_cvd": np.nan,
        "family_history_cancer": np.nan,
    }

    if any(x in t for x in [" non smoker ", " nonsmoker ", " non-smoking ", " never smoker "]):
        out["smoker"] = 0.0
    elif " smoker " in t or " smoking " in t:
        out["smoker"] = 1.0

    if any(x in t for x in [" non alcoholic ", " non-alcoholic ", " no alcohol "]):
        out["bottles_per_week"] = 0.0
    else:
        alc = re.findall(r"(\d+(?:\.\d+)?)\s*(?:bottles?|units?)\s*(?:/|per)?\s*week", t)
        if alc:
            out["bottles_per_week"] = float(alc[-1])

    if " family history " in t:
        i = t.find(" family history ")
        window = t[i:i + 360]
        out["family_history_htn"] = float(any(k in window for k in [" htn ", " hypertension "]))
        out["family_history_dm"] = float(any(k in window for k in [" dm ", " diabetes ", " t2dm ", " t1dm "]))
        out["family_history_cvd"] = float(any(k in window for k in [" heart attack ", " cad ", " ihd ", " stroke "]))
        out["family_history_cancer"] = float(any(k in window for k in [" cancer ", " carcinoma ", " tumour ", " tumor ", " ca "]))

    return out

def extract_risk_context_from_notes(text):
    t = normalize_note_text(text)
    out = {}
    for feat, terms in NOTE_RISK_KEYWORDS.items():
        out[feat] = int(any(_has_non_negated_term(t, term) for term in terms))
    return out

# ======================================================
# EXTRACT SYMPTOMS
# ======================================================
# Symptom flags from free-text notes (per visit row)
symptom_df = df["doctor_notes_clean"].apply(extract_symptoms).apply(pd.Series)
df = pd.concat([df, symptom_df], axis=1)

def structured_symptom_value(series):
    """Convert structured symptom column into binary signal."""
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().any():
        return int((s.fillna(0) > 0).any())
    txt = series.astype(str).str.strip().str.lower()
    truthy = {"1", "true", "yes", "y", "present", "positive"}
    return int(txt.isin(truthy).any())

def to_binary_series(series):
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().any():
        return (s.fillna(0) > 0).astype(int)
    txt = series.astype(str).str.strip().str.lower()
    truthy = {"1", "true", "yes", "y", "present", "positive"}
    return txt.isin(truthy).astype(int)

def infer_symptoms_from_disease(disease_name):
    out = {k: 0 for k in SYMPTOM_KEYWORDS}
    if pd.isna(disease_name):
        return out

    d = str(disease_name).strip().lower()

    for sym in DISEASE_EXACT_SYMPTOM_MAP.get(d, []):
        if sym in out:
            out[sym] = 1

    for patterns, symptoms in DISEASE_PATTERN_SYMPTOM_RULES:
        if any(p in d for p in patterns):
            for sym in symptoms:
                if sym in out:
                    out[sym] = 1
    return out

allergy_map = {
    "drug_allergy": ["paracetamol", "ibuprofen", "aspirin", "penicillin"],
    "food_allergy": ["peanut", "milk", "egg", "seafood"],
}

# preprocess once
if "status" in df.columns:
    df["status"] = df["status"].apply(normalize_status)

# Parse labs + social/family clues from free-text notes and merge into dataset.
note_col = "doctor_notes" if "doctor_notes" in df.columns else "doctor_notes_clean"
note_labs = df[note_col].apply(extract_labs_from_notes).apply(pd.Series)
for c in note_labs.columns:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").combine_first(note_labs[c])
    else:
        df[c] = note_labs[c]

note_social = df[note_col].apply(extract_social_family_from_notes).apply(pd.Series)
for c in note_social.columns:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").combine_first(note_social[c])
    else:
        df[c] = note_social[c]

note_risk = df[note_col].apply(extract_risk_context_from_notes).apply(pd.Series)
for c in note_risk.columns:
    if c in df.columns:
        base = pd.to_numeric(df[c], errors="coerce").fillna(0)
        inc = pd.to_numeric(note_risk[c], errors="coerce").fillna(0)
        df[c] = np.maximum(base, inc)
    else:
        df[c] = pd.to_numeric(note_risk[c], errors="coerce").fillna(0)

df["allergy_names"] = df["allergies"].apply(extract_allergy_names)

for cat, keys in allergy_map.items():
    df[cat] = df["allergy_names"].apply(
        lambda x: int(any(any(k in n for k in keys) for n in x))
    )

df["has_any_allergy"] = df["allergy_names"].apply(lambda x: int(len(x) > 0))
df["severe_allergy"] = df["allergies"].apply(has_severe_reaction)

# ======================================================
# 🧠 MAIN SNAPSHOT LOOP
# ======================================================

for cfg in CONFIGS:

    SNAPSHOT_DATE = pd.to_datetime(cfg["snapshot_date"])
    print(f"\n===== BUILDING {cfg['name']} SNAPSHOT =====")

    # ==================================================
    # 📊 HISTORY (NO LEAKAGE)
    # ==================================================
    history = df[df["record_date"] <= SNAPSHOT_DATE].copy()

    # Deduplicate by visit id for features that must count visits once.
    # After exploding multi-disease visits in cleaning.py, a single visit
    # may appear as multiple rows (one per disease). history_dedup ensures
    # visit counts, lab values, and demographics are not inflated.
    history_dedup = history.drop_duplicates(subset=["id"])

    # Rows with a confirmed chronic disease label
    disease_history = history[history["final_disease"].notna()]

    patients = history_dedup["canonical_patient_id"].unique()
    snapshot = pd.DataFrame({"canonical_patient_id": patients})

    # ==================================================
    # 🧾 DISEASE FEATURES
    # Uses only rows with a disease label; NaN rows are ignored.
    # ==================================================
    if len(disease_history) > 0:
        disease_counts = pd.crosstab(
            disease_history["canonical_patient_id"],
            disease_history["final_disease"]
        )
        disease_counts = (disease_counts > 0).astype(int)
        snapshot = snapshot.merge(
            disease_counts,
            left_on="canonical_patient_id",
            right_index=True,
            how="left"
        ).fillna(0)

    # ==================================================
    # 👤 DEMOGRAPHICS
    # Uses deduplicated history so each visit counts once.
    # ==================================================
    latest = history_dedup.sort_values("record_date").groupby("canonical_patient_id").last()

    snapshot["age"] = snapshot["canonical_patient_id"].map(latest["age"])
    snapshot["gender"] = snapshot["canonical_patient_id"].map(
        latest["gender"].astype(str).str.lower().map({"male": 1, "female": 0})
    ).fillna(-1)
    if "patient_name" in latest.columns:
        snapshot["patient_name"] = snapshot["canonical_patient_id"].map(latest["patient_name"]).fillna("")
    else:
        snapshot["patient_name"] = ""

    if "source_norm" in latest.columns:
        source_map = latest["source_norm"]
    elif "Source_norm" in latest.columns:
        source_map = latest["Source_norm"]
    elif "source" in latest.columns:
        source_map = latest["source"]
    elif "Source" in latest.columns:
        source_map = latest["Source"]
    elif "source_norm_clean" in latest.columns:
        source_map = latest["source_norm_clean"]
    else:
        source_map = pd.Series(index=latest.index, dtype="object")

    source_text = (
        snapshot["canonical_patient_id"]
        .map(source_map)
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    snapshot["source"] = np.where(
        source_text.str.contains("gamuda", na=False),
        "Gamuda",
        np.where(
            source_text.str.contains("cheras", na=False),
            "Cheras",
            "Unknown",
        ),
    )

    # ==================================================
    # 📅 VISITS
    # visit_count  → all visits (deduplicated)
    # disease_count → unique chronic diseases per patient
    # ==================================================
    visit_count_series = history_dedup.groupby("canonical_patient_id").size()
    disease_count_series = disease_history.groupby("canonical_patient_id")["final_disease"].nunique()
    last_visit = history_dedup.groupby("canonical_patient_id")["record_date"].max()

    snapshot["visit_count"] = snapshot["canonical_patient_id"].map(visit_count_series).fillna(0).astype(int)
    snapshot["disease_count"] = snapshot["canonical_patient_id"].map(disease_count_series).fillna(0).astype(int)
    snapshot["days_since_last_visit"] = snapshot["canonical_patient_id"].map(
        (SNAPSHOT_DATE - last_visit).dt.days
    )
    
    # ======================================================
    # VITALS (NEW)
    # ======================================================
    for col in ["systolic_bp","diastolic_bp","bmi"]:
        if col in history_dedup.columns:
            last_v = history_dedup.groupby("canonical_patient_id")[col].last()
            mean_v = history_dedup.groupby("canonical_patient_id")[col].mean()
            slope_v = history_dedup.groupby("canonical_patient_id").apply(lambda x: compute_slope(x, col))
            snapshot[f"{col}_last"] = snapshot["canonical_patient_id"].map(last_v)
            snapshot[f"{col}_mean"] = snapshot["canonical_patient_id"].map(mean_v)
            snapshot[f"{col}_slope"] = snapshot["canonical_patient_id"].map(slope_v)
        else:
            snapshot[f"{col}_last"] = np.nan
    if "bmi_last" in snapshot.columns:
        snapshot["bmi"] = snapshot["bmi_last"]

    # Vectorised visit window counts (faster than row-wise apply)
    hist_6m  = history_dedup[
        (history_dedup["record_date"] >= SNAPSHOT_DATE - pd.Timedelta(days=180)) &
        (history_dedup["record_date"] <= SNAPSHOT_DATE)
    ]
    hist_12m = history_dedup[
        (history_dedup["record_date"] >= SNAPSHOT_DATE - pd.Timedelta(days=365)) &
        (history_dedup["record_date"] <= SNAPSHOT_DATE)
    ]
    snapshot["visits_6m"]  = snapshot["canonical_patient_id"].map(
        hist_6m.groupby("canonical_patient_id").size()
    ).fillna(0).astype(int)
    snapshot["visits_12m"] = snapshot["canonical_patient_id"].map(
        hist_12m.groupby("canonical_patient_id").size()
    ).fillna(0).astype(int)

    # Optional visit status quality metrics (if status is available).
    if "status" in history_dedup.columns:
        attended_12m = hist_12m[hist_12m["status"] == "attended"].groupby("canonical_patient_id").size()
        cancelled_12m = hist_12m[hist_12m["status"] == "cancelled"].groupby("canonical_patient_id").size()
        snapshot["attended_visits_12m"] = snapshot["canonical_patient_id"].map(attended_12m).fillna(0).astype(int)
        snapshot["cancelled_visits_12m"] = snapshot["canonical_patient_id"].map(cancelled_12m).fillna(0).astype(int)
    else:
        snapshot["attended_visits_12m"] = snapshot["visits_12m"]
        snapshot["cancelled_visits_12m"] = 0

    # ==================================================
    # 🧾 DISEASE RECENCY + FREQUENCY FEATURES
    # days_since_last_<disease>, <disease>_visits_12m
    # ==================================================
    unique_diseases = sorted(disease_history["final_disease"].dropna().unique().tolist())
    for d in unique_diseases:
        d_hist = disease_history[disease_history["final_disease"] == d]
        d_last = d_hist.groupby("canonical_patient_id")["record_date"].max()
        d_v12 = hist_12m[hist_12m["final_disease"] == d].groupby("canonical_patient_id").size()

        snapshot[f"days_since_last_{d}"] = snapshot["canonical_patient_id"].map(
            (SNAPSHOT_DATE - d_last).dt.days
        )
        snapshot[f"{d}_visits_12m"] = snapshot["canonical_patient_id"].map(d_v12).fillna(0).astype(int)

    # ==================================================
    # 🧪 LAB FEATURES
    # Uses deduplicated history to avoid double-counting labs
    # from exploded multi-disease visit rows.
    # ==================================================
    for lab in LAB_COLUMNS:
        if lab in history_dedup.columns:
            lab_df = history_dedup.dropna(subset=[lab])
            last_lab = lab_df.groupby("canonical_patient_id")[lab].last()
            mean_lab = lab_df.groupby("canonical_patient_id")[lab].mean()
            slope = lab_df.groupby("canonical_patient_id").apply(
                lambda x: compute_slope(x, lab)
            )
            snapshot[f"{lab}_last"] = snapshot["canonical_patient_id"].map(last_lab)
            snapshot[f"{lab}_mean"] = snapshot["canonical_patient_id"].map(mean_lab)
            snapshot[f"{lab}_slope"] = snapshot["canonical_patient_id"].map(slope)
        else:
            # Keep a stable schema even when raw table does not have this lab.
            snapshot[f"{lab}_last"] = np.nan
            snapshot[f"{lab}_mean"] = np.nan
            snapshot[f"{lab}_slope"] = np.nan

    # Lab recency/count in last 12 months
    available_lab_cols = [lab for lab in LAB_COLUMNS if lab in history_dedup.columns]
    if available_lab_cols:
        has_any_lab_all = history_dedup[available_lab_cols].notna().any(axis=1)
        has_any_lab_12m = hist_12m[available_lab_cols].notna().any(axis=1)

        last_lab_date = history_dedup.loc[has_any_lab_all].groupby("canonical_patient_id")["record_date"].max()
        snapshot["days_since_last_lab"] = snapshot["canonical_patient_id"].map(
            (SNAPSHOT_DATE - last_lab_date).dt.days
        )

        lab_count_12m = hist_12m.loc[has_any_lab_12m].groupby("canonical_patient_id").size()
        snapshot["lab_count_12m"] = snapshot["canonical_patient_id"].map(lab_count_12m).fillna(0).astype(int)
    else:
        snapshot["days_since_last_lab"] = np.nan
        snapshot["lab_count_12m"] = 0

    # Trend flags for clinically meaningful worsening trends.
    trend_thresholds = {
        "hba1c_slope": 0.0005,            # rising glycaemia
        "ldl_slope": 0.0010,              # rising LDL
        "triglycerides_slope": 0.0020,    # rising TG
        "creatinine_slope": 0.0005,       # worsening renal function
    }
    for slope_col, th in trend_thresholds.items():
        flag_col = slope_col.replace("_slope", "_rising_flag")
        if slope_col in snapshot.columns:
            snapshot[flag_col] = (snapshot[slope_col] > th).fillna(False).astype(int)
        else:
            snapshot[flag_col] = 0
    if "egfr_slope" in snapshot.columns:
        snapshot["egfr_declining_flag"] = (snapshot["egfr_slope"] < -0.01).fillna(False).astype(int)
    else:
        snapshot["egfr_declining_flag"] = 0

    # Abnormal latest lab flags (primary care thresholding).
    if "hba1c_last" in snapshot.columns:
        snapshot["hba1c_high_flag"] = (snapshot["hba1c_last"] >= 6.5).fillna(False).astype(int)
    else:
        snapshot["hba1c_high_flag"] = 0
    if "fasting_glucose_last" in snapshot.columns:
        snapshot["fasting_glucose_high_flag"] = (snapshot["fasting_glucose_last"] >= 7.0).fillna(False).astype(int)
    else:
        snapshot["fasting_glucose_high_flag"] = 0
    if "ldl_last" in snapshot.columns:
        snapshot["ldl_high_flag"] = (snapshot["ldl_last"] >= 3.4).fillna(False).astype(int)
    else:
        snapshot["ldl_high_flag"] = 0
    if "triglycerides_last" in snapshot.columns:
        snapshot["triglycerides_high_flag"] = (snapshot["triglycerides_last"] >= 2.3).fillna(False).astype(int)
    else:
        snapshot["triglycerides_high_flag"] = 0
    if "hdl_last" in snapshot.columns:
        snapshot["hdl_low_flag"] = (snapshot["hdl_last"] < 1.0).fillna(False).astype(int)
    else:
        snapshot["hdl_low_flag"] = 0
    if "egfr_last" in snapshot.columns:
        snapshot["egfr_low_flag"] = (snapshot["egfr_last"] < 60).fillna(False).astype(int)
    else:
        snapshot["egfr_low_flag"] = 0
    if "creatinine_last" in snapshot.columns:
        snapshot["creatinine_high_flag"] = (snapshot["creatinine_last"] > 120).fillna(False).astype(int)
    else:
        snapshot["creatinine_high_flag"] = 0
    if "tsh_last" in snapshot.columns:
        snapshot["tsh_abnormal_flag"] = (
            (snapshot["tsh_last"] > 4.5) | (snapshot["tsh_last"] < 0.4)
        ).fillna(False).astype(int)
    else:
        snapshot["tsh_abnormal_flag"] = 0

    # ==================================================
    # 🤧 ALLERGY FEATURES
    # ==================================================
    allergy_cols = ["drug_allergy","food_allergy","has_any_allergy","severe_allergy"]

    allergy_feat = history_dedup.groupby("canonical_patient_id")[allergy_cols].max()
    snapshot = snapshot.merge(allergy_feat, left_on="canonical_patient_id", right_index=True, how="left")
    snapshot[allergy_cols] = snapshot[allergy_cols].fillna(0)

    # ==================================================
    # 🏃 LIFESTYLE (PLACEHOLDER)
    # ==================================================
    lifestyle_cols = [
        "smoker", "cigarettes_per_day", "bmi", "waist_circumference",
        "high_sugar_diet", "high_fat_diet", "sedentary",
        # Extra columns referenced by training.py add_features()
        "compliance_level", "bottles_per_week",
    ]

    for col in lifestyle_cols:
        if col in history_dedup.columns:
            tmp = pd.to_numeric(history_dedup[col], errors="coerce")
            if col in {"smoker", "high_sugar_diet", "high_fat_diet", "sedentary"}:
                agg = history_dedup.assign(_v=tmp).groupby("canonical_patient_id")["_v"].max()
            else:
                agg = history_dedup.assign(_v=tmp).groupby("canonical_patient_id")["_v"].last()
            snapshot[col] = snapshot["canonical_patient_id"].map(agg)
        else:
            snapshot[col] = np.nan

    # Explicit missingness indicators for primary-care data quality.
    lifestyle_missing_cols = []
    for col in lifestyle_cols:
        miss_col = f"{col}_missing"
        snapshot[miss_col] = snapshot[col].isna().astype(int)
        lifestyle_missing_cols.append(miss_col)
    snapshot["any_lifestyle_missing"] = snapshot[lifestyle_missing_cols].max(axis=1)
    snapshot["lifestyle_available_count"] = snapshot[lifestyle_cols].notna().sum(axis=1)

    # Family history flags parsed from notes.
    family_cols = ["family_history_htn", "family_history_dm", "family_history_cvd", "family_history_cancer"]
    for col in family_cols:
        if col in history_dedup.columns:
            fam = pd.to_numeric(history_dedup[col], errors="coerce").fillna(0)
            agg = history_dedup.assign(_v=fam).groupby("canonical_patient_id")["_v"].max()
            snapshot[col] = snapshot["canonical_patient_id"].map(agg).fillna(0).astype(int)
        else:
            snapshot[col] = 0

    # ==================================================
    # ⚠️ RISK / SCREENING / EXPOSURE CONTEXT FEATURES
    # ==================================================
    risk_cols = [c for c in NOTE_RISK_KEYWORDS if c in history_dedup.columns]
    if risk_cols:
        risk_any = history_dedup.groupby("canonical_patient_id")[risk_cols].max()
        snapshot = snapshot.merge(risk_any, left_on="canonical_patient_id", right_index=True, how="left")
        snapshot[risk_cols] = snapshot[risk_cols].fillna(0).astype(int)

        risk_recent = hist_12m.groupby("canonical_patient_id")[risk_cols].max()
        risk_recent.columns = [f"{c}_12m" for c in risk_recent.columns]
        snapshot = snapshot.merge(risk_recent, left_on="canonical_patient_id", right_index=True, how="left")
        risk_recent_cols = risk_recent.columns.tolist()
        snapshot[risk_recent_cols] = snapshot[risk_recent_cols].fillna(0).astype(int)

        risk_count = hist_12m.groupby("canonical_patient_id")[risk_cols].sum()
        risk_count.columns = [f"{c}_count_12m" for c in risk_count.columns]
        snapshot = snapshot.merge(risk_count, left_on="canonical_patient_id", right_index=True, how="left")
        risk_count_cols = risk_count.columns.tolist()
        snapshot[risk_count_cols] = snapshot[risk_count_cols].fillna(0).astype(int)

    # ==================================================
    # 🩺 SYMPTOM FEATURES (from doctor notes)
    # any-history + recent(12m) + mention count(12m)
    # ==================================================
    symptom_cols = list(SYMPTOM_KEYWORDS.keys())

    symptom_any = history_dedup.groupby("canonical_patient_id")[symptom_cols].max()
    snapshot = snapshot.merge(symptom_any, left_on="canonical_patient_id", right_index=True, how="left")
    snapshot[symptom_cols] = snapshot[symptom_cols].fillna(0).astype(int)

    # Merge optional structured symptom columns (if present) into the same
    # canonical symptom features using alias mapping from 9_snap.py.
    for raw_col, canonical_col in SYMPTOM_ALIAS_MAP.items():
        if raw_col in history_dedup.columns and canonical_col in symptom_cols:
            tmp = history_dedup.groupby("canonical_patient_id")[raw_col].apply(structured_symptom_value)
            merged = snapshot["canonical_patient_id"].map(tmp).fillna(0).astype(int)
            snapshot[canonical_col] = np.maximum(snapshot[canonical_col], merged)

    # Disease-informed symptom priors from ALL disease labels in history
    # (including low-frequency diseases). No minimum case threshold.
    if len(disease_history) > 0:
        dfx = disease_history[["canonical_patient_id", "final_disease"]].copy()
        inferred = dfx["final_disease"].apply(infer_symptoms_from_disease).apply(pd.Series)
        dfx = pd.concat([dfx[["canonical_patient_id"]], inferred], axis=1)
        inferred_any = dfx.groupby("canonical_patient_id")[symptom_cols].max()
        for c in symptom_cols:
            merged = snapshot["canonical_patient_id"].map(inferred_any[c]).fillna(0).astype(int)
            snapshot[c] = np.maximum(snapshot[c], merged)

    symptom_recent = hist_12m.groupby("canonical_patient_id")[symptom_cols].max()
    symptom_recent.columns = [f"{c}_12m" for c in symptom_recent.columns]
    snapshot = snapshot.merge(symptom_recent, left_on="canonical_patient_id", right_index=True, how="left")
    recent_cols = symptom_recent.columns.tolist()
    snapshot[recent_cols] = snapshot[recent_cols].fillna(0).astype(int)

    symptom_count = hist_12m.groupby("canonical_patient_id")[symptom_cols].sum()
    symptom_count.columns = [f"{c}_count_12m" for c in symptom_count.columns]
    snapshot = snapshot.merge(symptom_count, left_on="canonical_patient_id", right_index=True, how="left")
    count_cols = symptom_count.columns.tolist()
    snapshot[count_cols] = snapshot[count_cols].fillna(0).astype(int)

    # Include all written structured note_* symptom flags from raw table
    # (if present after optional merge above), including rare symptoms.
    raw_note_cols = [
        c for c in history_dedup.columns
        if c.startswith("note_") and c not in RAW_NOTE_EXCLUDE
    ]
    if raw_note_cols:
        h_notes = history_dedup.copy()
        h12_notes = hist_12m.copy()
        for c in raw_note_cols:
            h_notes[c] = to_binary_series(h_notes[c])
            h12_notes[c] = to_binary_series(h12_notes[c]) if c in h12_notes.columns else 0

        raw_note_any = h_notes.groupby("canonical_patient_id")[raw_note_cols].max()
        snapshot = snapshot.merge(raw_note_any, left_on="canonical_patient_id", right_index=True, how="left")
        snapshot[raw_note_cols] = snapshot[raw_note_cols].fillna(0).astype(int)

        raw_note_recent = h12_notes.groupby("canonical_patient_id")[raw_note_cols].max()
        raw_note_recent.columns = [f"{c}_12m" for c in raw_note_recent.columns]
        snapshot = snapshot.merge(raw_note_recent, left_on="canonical_patient_id", right_index=True, how="left")
        rn_recent_cols = raw_note_recent.columns.tolist()
        snapshot[rn_recent_cols] = snapshot[rn_recent_cols].fillna(0).astype(int)

        raw_note_count = h12_notes.groupby("canonical_patient_id")[raw_note_cols].sum()
        raw_note_count.columns = [f"{c}_count_12m" for c in raw_note_count.columns]
        snapshot = snapshot.merge(raw_note_count, left_on="canonical_patient_id", right_index=True, how="left")
        rn_count_cols = raw_note_count.columns.tolist()
        snapshot[rn_count_cols] = snapshot[rn_count_cols].fillna(0).astype(int)

        # Also merge note_* flags back into canonical symptom features.
        for raw_col, canonical_col in RAW_NOTE_TO_CANONICAL.items():
            if raw_col in snapshot.columns and canonical_col in symptom_cols:
                snapshot[canonical_col] = np.maximum(snapshot[canonical_col], snapshot[raw_col].astype(int))

    # Aggregate symptom evidence score for downstream ranking/explanations.
    snapshot["symptom_evidence_score"] = (
        snapshot[recent_cols].sum(axis=1) / max(1, len(recent_cols))
    )

    # ==================================================
    # 🧠 BEHAVIOUR FLAGS
    # ==================================================
    snapshot["frequent_visitor"] = (snapshot["visit_count"] > 5).astype(int)
    snapshot["inactive_patient"] = (snapshot["days_since_last_visit"] > 180).astype(int)
    snapshot["chronic_patient"] = (snapshot["disease_count"] > 2).astype(int)

    # ==================================================
    # 🎯 TARGETS (NO LEAKAGE)
    # Only rows with a confirmed disease label are used as targets.
    # Acute/non-labelled visits are excluded.
    # ==================================================
    future_6m = df[
        (df["record_date"] > SNAPSHOT_DATE) &
        (df["record_date"] <= SNAPSHOT_DATE + pd.Timedelta(days=180)) &
        (df["final_disease"].notna())
    ]

    future_6m = pd.crosstab(
        future_6m["canonical_patient_id"],
        future_6m["final_disease"]
    )

    future_6m = (future_6m > 0).astype(int)
    future_6m.columns = [c + "_6m_y" for c in future_6m.columns]

    future_12m = df[
        (df["record_date"] > SNAPSHOT_DATE) &
        (df["record_date"] <= SNAPSHOT_DATE + pd.Timedelta(days=365)) &
        (df["final_disease"].notna())
    ]

    future_12m = pd.crosstab(
        future_12m["canonical_patient_id"],
        future_12m["final_disease"]
    )

    future_12m = (future_12m > 0).astype(int)
    future_12m.columns = [c + "_12m_y" for c in future_12m.columns]

    snapshot = snapshot.merge(future_6m, left_on="canonical_patient_id", right_index=True, how="left")
    snapshot = snapshot.merge(future_12m, left_on="canonical_patient_id", right_index=True, how="left")

    target_cols = [c for c in snapshot.columns if c.endswith("_y")]
    snapshot[target_cols] = snapshot[target_cols].fillna(0)

    # ==================================================
    # 🚫 FIX LEAKAGE IN TARGETS
    #
    # Goal: predict NEW onset of chronic disease.
    # For each disease feature column, set future target to 0
    # if patient already had that disease before snapshot.
    # ==================================================
    disease_feature_cols = [
        d for d in disease_history["final_disease"].dropna().unique().tolist()
        if d in snapshot.columns
    ]

    for disease in disease_feature_cols:
        for suffix in ("_6m_y", "_12m_y"):
            target_col = disease + suffix
            if target_col in snapshot.columns:
                already_has = snapshot[disease] > 0
                snapshot.loc[already_has, target_col] = 0

    # ==================================================
    # 🧹 FINAL CLEAN
    # Keep true missingness (NaN) for lifestyle/labs so downstream
    # models can distinguish "unknown" from an actual value of zero.
    # ==================================================
    leading_cols = ["canonical_patient_id", "patient_name", "source"]
    existing_leading = [c for c in leading_cols if c in snapshot.columns]
    remaining_cols = [c for c in snapshot.columns if c not in existing_leading]
    snapshot = snapshot[existing_leading + remaining_cols]

    # ==================================================
    # 💾 SAVE
    # ==================================================
    output_file = f"{OUTPUT_DIR}/snapshot_{cfg['name'].lower()}.csv"
    legacy_output_file = f"cheras_gamuda/snap/snapshot_{cfg['name'].lower()}.csv"
    snapshot.to_csv(output_file, index=False)
    if legacy_output_file != output_file:
        snapshot.to_csv(legacy_output_file, index=False)

    print(f"Saved: {output_file}")
    if legacy_output_file != output_file:
        print(f"Saved (legacy path): {legacy_output_file}")
    print(f"Rows: {len(snapshot)} | Columns: {len(snapshot.columns)}")

print("\nSNAPSHOT BUILD COMPLETE")