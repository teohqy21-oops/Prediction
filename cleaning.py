"""
FINAL LLM DISEASE EXTRACTION PIPELINE (SNAPSHOT-READY)

WHAT THIS VERSION DOES:
✔ Parses JSON diagnosis array — each disease looked up individually in cache
✔ Keyword extraction from doctor notes — catches diseases not in diagnosis
✔ UNION of diagnosis + notes sources (not fallback)
✔ Normalizes all aliases / typos → canonical labels
✔ CHRONIC_DISEASES whitelist — authoritative definition of what is chronic
✔ Keeps ALL rows (acute visits kept with final_disease = NaN)
✔ OpenAI canonicalization pass on unique labels (1 API call)
✔ Ready for snapshot (y label)

TO ADD A NEW CHRONIC DISEASE:
  1. Add its canonical name to CHRONIC_DISEASES below
  2. Add its aliases to normalize_disease() if needed
  That's it — it flows automatically through snapshot → training.

OUTPUT:
  clean/cheras_gamuda_llm_labels_final.csv
  (all visits; final_disease = NaN for non-chronic rows)
"""

import ast
import json
import os
import re

import pandas as pd
from openai import OpenAI

# =========================
# 🔑 API KEY
# =========================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# =========================
# 📁 FILE PATHS
# =========================
INPUT_FILE  = "cheras_gamuda/canonical/cheras_gamuda_with_canonical_id.xlsx"
CACHE_FILE  = "llm_cache.json"
OUTPUT_FILE = "cheras_gamuda/clean/cheras_gamuda_llm_labels_final.csv"
OUTPUT_DISEASE_ONLY_FILE = "cheras_gamuda/clean/cheras_gamuda_final_disease_only.csv"

os.makedirs("cheras_gamuda/clean", exist_ok=True)

# ============================================================
# 📋 CHRONIC DISEASE REGISTRY
#
# THIS IS THE SINGLE SOURCE OF TRUTH for what counts as a
# chronic disease in this pipeline.
#
# Rules:
#  - Only conditions that are PERSISTENT and require ongoing
#    management belong here.
#  - Acute conditions (fever, URTI, pneumonia, dengue, etc.)
#    do NOT belong here.
#  - Use the CANONICAL name (lowercase, underscores).
#
# TO ADD A NEW DISEASE: just append the canonical name below.
# ============================================================
CHRONIC_DISEASES = {

    # ── METABOLIC ─────────────────────────────────────────────────────
    "t2dm",               # Type 2 Diabetes Mellitus (includes prediabetes)
    "t1dm",               # Type 1 Diabetes Mellitus
    "gdm",                # Gestational Diabetes Mellitus
    "metabolic_syndrome",
    "obesity",
    "hyperuricemia",      # High uric acid (gout precursor)
    "hypertriglyceridemia",

    # ── CARDIOVASCULAR ────────────────────────────────────────────────
    "hypertension",
    "gestational_hypertension",
    "prehypertension",
    "dyslipidemia",
    "ischemic_heart_disease",   # IHD / CAD / angina pectoris
    "heart_failure",
    "atrial_fibrillation",
    "atrial_flutter",
    "cardiomyopathy",
    "pulmonary_arterial_hypertension",
    "rheumatic_heart_disease",
    "wolf_parkinson_white",
    "stroke",                   # Ischaemic + haemorrhagic
    "tia",                      # Transient Ischaemic Attack
    "angina",
    "cardiac_valvular_disease",

    # ── RESPIRATORY ───────────────────────────────────────────────────
    "asthma",
    "copd",
    "obstructive_sleep_apnea",
    "allergic_rhinitis",

    # ── ENDOCRINE / THYROID ───────────────────────────────────────────
    "hypothyroidism",
    "hyperthyroidism",
    "subclinical_hypothyroidism",
    "subclinical_hyperthyroidism",
    "graves_disease",
    "hashimoto_thyroiditis",
    "thyroiditis",
    "autoimmune_thyroiditis",
    "goiter",
    "thyroid_nodule",
    "toxic_goitre",
    "cushing_syndrome",
    "addisons_disease",
    "hypogonadism",
    "prolactinoma",
    "parathyroid_hyperplasia",

    # ── RENAL ─────────────────────────────────────────────────────────
    "ckd",                # Chronic Kidney Disease
    "esrf",               # End-Stage Renal Failure / ESRD / ESKD
    "nephrotic_syndrome",
    "nephrolithiasis",    # Kidney stones
    "iga_nephropathy",
    "glomerulonephritis",
    "hydronephrosis",
    "diabetic_nephropathy",

    # ── HEPATIC ───────────────────────────────────────────────────────
    "nafld",              # Non-Alcoholic Fatty Liver Disease
    "liver_cirrhosis",
    "hepatitis_b",
    "hepatitis_c",
    "alcoholic_liver_disease",
    "chronic_liver_disease",

    # ── GASTROINTESTINAL ──────────────────────────────────────────────
    "gerd",
    "gastritis",
    "peptic_ulcer_disease",
    "ibs",                # Irritable Bowel Syndrome
    "ulcerative_colitis",
    "colitis",
    "h_pylori",           # H. Pylori (chronic)
    "cholelithiasis",     # Gallstones
    "gallbladder_polyps",
    "hiatal_hernia",
    "dyspepsia",
    "chronic_constipation",
    "hemorrhoid",

    # ── RHEUMATOLOGICAL ───────────────────────────────────────────────
    "osteoarthritis",
    "rheumatoid_arthritis",
    "gout",
    "sle",                # Systemic Lupus Erythematosus
    "ankylosing_spondylitis",
    "dermatomyositis",
    "scleroderma",
    "behcets_disease",
    "mixed_connective_tissue_disease",
    "anca_vasculitis",
    "lupus_nephritis",

    # ── MUSCULOSKELETAL ───────────────────────────────────────────────
    "osteoporosis",
    "cervical_spondylosis",
    "degenerative_spine_disease",
    "herniated_disc",
    "spinal_stenosis",
    "spondylosis",

    # ── NEUROLOGICAL ──────────────────────────────────────────────────
    "epilepsy",
    "parkinson_disease",
    "multiple_sclerosis",
    "charcot_marie_tooth_disease",
    "myasthenia_gravis",
    "autism_spectrum_disorder",
    "global_developmental_delay",
    "meniere_disease",

    # ── MENTAL HEALTH ─────────────────────────────────────────────────
    "mdd",                # Major Depressive Disorder
    "anxiety",
    "bipolar_disorder",
    "generalized_anxiety_disorder",

    # ── DERMATOLOGICAL ────────────────────────────────────────────────
    "eczema",
    "psoriasis",
    "atopic_dermatitis",
    "seborrheic_dermatitis",
    "rosacea",
    "lichen_sclerosus",
    "alopecia_areata",
    "bullous_pemphigoid",
    "onychomycosis",

    # ── HAEMATOLOGICAL ────────────────────────────────────────────────
    "anemia",
    "thalassemia",
    "thalassemia_trait",
    "beta_thalassemia",
    "beta_thalassemia_trait",
    "g6pd_deficiency",
    "itp",                # Immune Thrombocytopenia
    "aplastic_anemia",
    "iron_deficiency_anemia",
    "polycythemia",
    "myelodysplastic_neoplasm",
    "protein_s_deficiency",

    # ── INFECTIOUS (CHRONIC) ──────────────────────────────────────────
    "hiv",
    "tuberculosis",
    "latent_tb",
    "hpv",
    "herpes_simplex",
    "herpes_genitalis",
    "genital_warts",
    "syphilis",
    "hansens_disease",    # Leprosy

    # ── GYNAECOLOGICAL ────────────────────────────────────────────────
    "pcos",               # Polycystic Ovary Syndrome
    "endometriosis",
    "adenomyosis",
    "uterine_fibroid",
    "endometrial_hyperplasia",
    "aub",                # Abnormal Uterine Bleeding
    "ovarian_cyst",
    "cervical_polyps",
    "endometrial_polyp",
    "hydrosalpinx",
    "dysmenorrhea",
    "bacterial_vaginosis",
    "vaginal_candidiasis", # Recurrent

    # ── UROLOGICAL ────────────────────────────────────────────────────
    "bph",                # Benign Prostatic Hyperplasia
    "uti",                # Recurrent UTI
    "candidiasis",        # Recurrent

    # ── ONCOLOGICAL ───────────────────────────────────────────────────
    "breast_cancer",
    "lung_cancer",
    "colon_cancer",
    "colorectal_cancer",
    "ovarian_cancer",
    "cervical_cancer",
    "bladder_cancer",
    "kidney_cancer",
    "liver_cancer",
    "thyroid_cancer",
    "endometrial_cancer",
    "prostate_cancer",
    "lymphoma",
    "hepatocellular_carcinoma",
    "paraganglioma",
    "neuroendocrine_carcinoma",
    "hodgkin_lymphoma",
    "urothelial_carcinoma",
    "testicular_cancer",
    "bone_cancer",
    "npc_cancer",         # Nasopharyngeal Carcinoma

    # ── GENETIC / CONGENITAL ──────────────────────────────────────────
    "klinefelter_syndrome",
    "down_syndrome",
    "marfan_syndrome",
    "turner_syndrome",
    "congenital_heart_disease",
    "hirschsprung_disease",
    "cleft_palate",
    "laryngomalacia",
    "didelphys_uterus",
    "ddh",                # Developmental Dysplasia of Hip
    "ctev",               # Congenital Talipes Equinovarus

    # ── OTHER CHRONIC ─────────────────────────────────────────────────
    "vitamin_d_deficiency",
    "gingivitis",
    "diabetic_foot_ulcer",
    "diabetic_nephropathy",
}

# ============================================================
# 🔍 NOTES KEYWORD EXTRACTOR
# Keyword → canonical disease mapping for free-text notes.
# Keys must be present in CHRONIC_DISEASES above.
# ============================================================
NOTES_KEYWORDS = {
    "t2dm":                     ["diabetes mellitus", "type 2 diabetes", "t2dm",
                                  "diabetic", "dm type 2", "type ii diabetes", "niddm",
                                  "prediabetes", "pre-diabetes", "pre diabetes",
                                  "impaired fasting glucose", "predm", "nprediabetes",
                                  "pre dm", "borderline diabetes"],
    "t1dm":                     ["type 1 diabetes", "t1dm", "iddm"],
    "gdm":                      ["gestational diabetes", " gdm "],
    "hypertension":             ["hypertension", " htn ", " hpt ",
                                  "high blood pressure"],
    "gestational_hypertension": ["gestational hypertension", "gestational hpt",
                                  "gestational htn"],
    "dyslipidemia":             ["dyslipidemia", "dyslipidaemia", "hyperlipidemia",
                                  "high cholesterol", "hypercholesterol"],
    "obesity":                  ["obesity", " obese ", "morbid obesity", "overweight"],
    "asthma":                   ["asthma", "bronchial asthma", "reactive airway"],
    "copd":                     ["copd", "chronic obstructive pulmonary"],
    "obstructive_sleep_apnea":  ["obstructive sleep apn", " osa ", "sleep apnea",
                                  "obstructive sleep apnoea"],
    "allergic_rhinitis":        ["allergic rhinitis"],
    "ckd":                      ["chronic kidney disease", " ckd ", "renal failure",
                                  "kidney disease"],
    "esrf":                     ["end stage renal", "esrf", "esrd", "eskd", "esld"],
    "nafld":                    ["nafld", "fatty liver", "non alcoholic fatty liver",
                                  "non-alcoholic fatty liver", "hepatic steatosis"],
    "liver_cirrhosis":          ["liver cirrhosis", "cirrhosis"],
    "hepatitis_b":              ["hepatitis b", "hep b", "chronic hepatitis b", "hbv"],
    "hepatitis_c":              ["hepatitis c", "hep c", "chronic hepatitis c"],
    "gerd":                     ["gerd", "gastroesophageal reflux", "acid reflux",
                                  "gastro-oesophageal reflux"],
    "gastritis":                ["gastritis"],
    "h_pylori":                 ["h pylori", "helicobacter pylori"],
    "ibs":                      [" ibs ", "irritable bowel"],
    "ulcerative_colitis":       ["ulcerative colitis"],
    "cholelithiasis":           ["cholelithiasis", "gallstone", "gallbladder stone"],
    "pcos":                     ["pcos", "polycystic ovary"],
    "gdm":                      ["gestational diabetes", " gdm "],
    "hypothyroidism":           ["hypothyroidism", "hypothyroid"],
    "hyperthyroidism":          ["hyperthyroidism", "hyperthyroid",
                                  "graves disease", "graves' disease",
                                  "toxic goitre"],
    "graves_disease":           ["graves disease", "graves' disease", "grave disease"],
    "hashimoto_thyroiditis":    ["hashimoto"],
    "mdd":                      ["major depressive disorder", " depression ",
                                  " mdd "],
    "anxiety":                  [" anxiety "],
    "bipolar_disorder":         ["bipolar"],
    "uti":                      ["urinary tract infection", " uti ",
                                  "cystitis", "pyelonephritis"],
    "ischemic_heart_disease":   ["ischemic heart disease", "ischaemic heart disease",
                                  " ihd ", "coronary artery disease", " cad ",
                                  "ischaemic heart"],
    "heart_failure":            ["heart failure", " hf ", " ccf ", "cardiac failure",
                                  "hfref", "hfpef"],
    "atrial_fibrillation":      ["atrial fibrillation", " af "],
    "stroke":                   [" stroke ", " cva ", "cerebrovascular accident",
                                  "ischaemic stroke", "ischemic stroke",
                                  "haemorrhagic stroke", "hemorrhagic stroke"],
    "tia":                      [" tia "],
    "hiv":                      ["hiv positive", "hiv reactive", "hiv infection",
                                  "known hiv", "retroviral", " aids "],
    "tuberculosis":             ["tuberculosis", " ptb ", " ltbi ",
                                  "tb positive", "active tb"],
    # HPV: use specific infection patterns, NOT just " hpv " which
    # matches vaccination visits ("given HPV vaccine", "HPV screening").
    "hpv":                      ["hpv positive", "hpv infection",
                                  "hpv genital", "condyloma",
                                  "human papillomavirus infection"],
    "sle":                      ["systemic lupus", " sle "],
    "rheumatoid_arthritis":     ["rheumatoid arthritis"],
    "ankylosing_spondylitis":   ["ankylosing spondylitis"],
    "osteoarthritis":           ["osteoarthritis", "knee oa"],
    "epilepsy":                 ["epilepsy", "seizure"],
    "parkinson_disease":        ["parkinson"],
    "multiple_sclerosis":       [" multiple sclerosis", " ms "],
    "autism_spectrum_disorder": ["autism", "autistic spectrum", "autistic spectrum disorder"],
    "gout":                     ["gout", "gouty"],
    "herpes_simplex":           ["herpes simplex", " hsv "],
    "herpes_genitalis":         ["genital herpes", "herpes genitalis"],
    "genital_warts":            ["genital warts"],
    "syphilis":                 ["syphilis"],
    "endometriosis":            ["endometriosis"],
    "adenomyosis":              ["adenomyosis", "adenomyoma"],
    "uterine_fibroid":          ["uterine fibroid"],
    "pcos":                     ["pcos", "polycystic ovary"],
    "bph":                      ["benign prostat", " bph ", "prostatomegaly"],
    "breast_cancer":            ["breast cancer", "breast ca", "ca breast"],
    "lung_cancer":              ["lung cancer", "lung ca", "lung carcinoma"],
    "colon_cancer":             ["colon cancer", "colon ca", "colorectal"],
    "lymphoma":                 ["lymphoma"],
    "eczema":                   ["eczema"],
    "psoriasis":                ["psoriasis"],
    "thalassemia":              ["thalassemia", "thalassaemia"],
    "g6pd_deficiency":          ["g6pd"],
    "osteoporosis":             ["osteoporosis"],
    "nephrolithiasis":          ["kidney stone", "nephrolithiasis", "renal calcul",
                                  "urolithiasis"],
    "diabetic_nephropathy":     ["diabetic nephropathy"],
    "nafld":                    ["nafld", "fatty liver"],
    "vitamin_d_deficiency":     ["vitamin d insuff", "vitamin d defici"],
    "onychomycosis":            ["onychomycosis", "tinea unguium", "onycomycosis"],
    "hemorrhoid":               ["hemorrhoid", "haemorrhoid"],
}

# ============================================================
# 🧠 NORMALIZE DISEASE → CANONICAL NAME
#
# Maps raw LLM cache values / keyword hits to canonical names.
# All canonical names MUST exist in CHRONIC_DISEASES above.
# ============================================================
NORMALIZE_MAP = {

    # ── Diabetes (all diabetes-spectrum → t2dm) ───────────────────────
    "diabetes": "t2dm",                    "type 2 diabetes": "t2dm",
    "type ii diabetes": "t2dm",            "diabetes mellitus": "t2dm",
    "dm": "t2dm",                          "dm2": "t2dm",
    "dm type 2": "t2dm",                   "diabetic": "t2dm",
    "type 2 dm": "t2dm",                   "newly diagnosed dm type 2": "t2dm",
    "niddm": "t2dm",
    # Prediabetes → t2dm (same risk group, same management pathway)
    "prediabetes": "t2dm",                 "pre diabetes": "t2dm",
    "pre-diabetes": "t2dm",               "pre dm": "t2dm",
    "impaired fasting glucose": "t2dm",   "predm": "t2dm",
    "nprediabetes": "t2dm",               "borderline diabetes": "t2dm",
    "prehypertension": "prehypertension",
    "t1dm": "t1dm",                        "iddm": "t1dm",
    "gestational diabetes": "gdm",         "gestational dm": "gdm",
    "h o gdm": "gdm",                      "history of gdm": "gdm",

    # ── Cardiovascular ────────────────────────────────────────────────
    "high blood pressure": "hypertension", "htn": "hypertension",
    "hpt": "hypertension",                 "hta": "hypertension",
    "hypertensive disease": "hypertension","hypertensive": "hypertension",
    "essential hypertension": "hypertension",
    "gestational hpt": "gestational_hypertension",
    "gestational hypertension": "gestational_hypertension",
    "gestational htn": "gestational_hypertension",
    "pre eclampsia": "gestational_hypertension",
    "hyperlipidemia": "dyslipidemia",      "dyslipidaemia": "dyslipidemia",
    "high cholesterol": "dyslipidemia",    "lipid disorder": "dyslipidemia",
    "hypercholesterolaemia": "dyslipidemia","hypercholesterolemia": "dyslipidemia",
    "familial hypercholesterolemia": "dyslipidemia",
    "hypertriglyceridemia": "hypertriglyceridemia",
    "fatty liver with dyslipidemia": "dyslipidemia",
    "ihd": "ischemic_heart_disease",       "cad": "ischemic_heart_disease",
    "ischaemic heart disease": "ischemic_heart_disease",
    "coronary artery disease": "ischemic_heart_disease",
    "ischemic heart disease": "ischemic_heart_disease",
    "acs": "ischemic_heart_disease",       "stemi": "ischemic_heart_disease",
    "mi": "ischemic_heart_disease",        "unstable angina": "angina",
    "angina": "angina",
    "hf": "heart_failure",                 "ccf": "heart_failure",
    "hfref": "heart_failure",              "hfpef": "heart_failure",
    "cardiac failure": "heart_failure",    "heart failure": "heart_failure",
    "congestive cardiac failure": "heart_failure",
    "af": "atrial_fibrillation",           "atrial fibrillation": "atrial_fibrillation",
    "flutter": "atrial_flutter",           "atrial flutter": "atrial_flutter",
    "pah": "pulmonary_arterial_hypertension",
    "rhd": "rheumatic_heart_disease",
    "wolf parkinson white syndrome": "wolf_parkinson_white",
    "wpw": "wolf_parkinson_white",
    "cardiac valvular disease": "cardiac_valvular_disease",
    "cva": "stroke",                       "cerebrovascular accident": "stroke",
    "ischemic stroke": "stroke",           "ischaemic stroke": "stroke",
    "hemorrhagic stroke": "stroke",        "haemorrhagic stroke": "stroke",
    "minor stroke": "stroke",              "tia": "tia",
    "bradycardia": "atrial_fibrillation",  # grouped under arrhythmia

    # ── Respiratory ───────────────────────────────────────────────────
    "bronchial asthma": "asthma",          "reactive airway disease": "asthma",
    "chronic obstructive pulmonary disease": "copd",
    "aecopd": "copd",
    "obstructive sleep apnoea": "obstructive_sleep_apnea",
    "osa": "obstructive_sleep_apnea",
    "allergic rhinitis": "allergic_rhinitis",

    # ── Endocrine / Thyroid ───────────────────────────────────────────
    "hypothyroid": "hypothyroidism",       "hyperthyroid": "hyperthyroidism",
    "subclinical hypothyroidism": "subclinical_hypothyroidism",
    "subclinical hyperthyroidism": "subclinical_hyperthyroidism",
    "hyperthyrodism": "hyperthyroidism",   "hypothyrodism": "hypothyroidism",
    "grave disease": "graves_disease",     "graves disease": "graves_disease",
    "graves' disease": "graves_disease",   "grave's disease": "graves_disease",
    "toxic goitre": "toxic_goitre",        "toxic goiter": "toxic_goitre",
    "hashimoto thyroiditis": "hashimoto_thyroiditis",
    "hashimoto's thyroiditis": "hashimoto_thyroiditis",
    "hashimoto": "hashimoto_thyroiditis",
    "autoimmune thyroiditis": "autoimmune_thyroiditis",
    "thyroid disease": "thyroiditis",
    "goitre": "goiter",                    "multinodular goiter": "goiter",
    "multinodular goitre": "goiter",       "thyroid goiter": "goiter",
    "thyroid goitre": "goiter",
    "cushing syndrome": "cushing_syndrome",
    "secondary addison's": "addisons_disease",
    "prolactinoma": "prolactinoma",        "hypogonadism": "hypogonadism",
    "parathyroid hyperplasia": "parathyroid_hyperplasia",
    "hyperuricemia": "hyperuricemia",      "hyperuricaemia": "hyperuricemia",
    "metabolic syndrome": "metabolic_syndrome",

    # ── Renal ─────────────────────────────────────────────────────────
    "ckd stage 3": "ckd",                  "ckd stage 4": "ckd",
    "ckd stage 5": "esrf",
    "chronic kidney disease": "ckd",       "renal failure": "ckd",
    "kidney disease": "ckd",
    "end stage renal failure": "esrf",     "end stage renal disease": "esrf",
    "esrd": "esrf",                        "eskd": "esrf",
    "esld": "esrf",
    "nephrotic syndrome": "nephrotic_syndrome",
    "nephrolithiasis": "nephrolithiasis",  "kidney stones": "nephrolithiasis",
    "urolithiasis": "nephrolithiasis",     "bladder calculi": "nephrolithiasis",
    "renal calculi": "nephrolithiasis",    "renal calculus": "nephrolithiasis",
    "urinary stones": "nephrolithiasis",   "bladder stones": "nephrolithiasis",
    "iga nephropathy": "iga_nephropathy",
    "glomerulonephritis": "glomerulonephritis",
    "hydronephrosis": "hydronephrosis",
    "diabetic nephropathy": "diabetic_nephropathy",

    # ── Hepatic ───────────────────────────────────────────────────────
    "fatty liver": "nafld",
    "non alcoholic fatty liver disease": "nafld",
    "non-alcoholic fatty liver disease": "nafld",
    "hepatic steatosis": "nafld",          "fatty liver disease": "nafld",
    "liver cirrhosis": "liver_cirrhosis",  "cirrhosis": "liver_cirrhosis",
    "hep b": "hepatitis_b",               "hepatitis b": "hepatitis_b",
    "chronic hep b": "hepatitis_b",        "chronic hepatitis b": "hepatitis_b",
    "hbv": "hepatitis_b",                  "hep b infection": "hepatitis_b",
    "hep c": "hepatitis_c",               "hepatitis c": "hepatitis_c",
    "chronic hepatitis c": "hepatitis_c",
    "alcoholic liver disease": "alcoholic_liver_disease",
    "chronic liver disease": "chronic_liver_disease",
    "liver ds": "chronic_liver_disease",

    # ── GI ────────────────────────────────────────────────────────────
    "gastroesophageal reflux disease": "gerd",
    "gastro-oesophageal reflux": "gerd",
    "gastroesophageal reflux": "gerd",     "acid reflux": "gerd",
    "reflux": "gerd",
    "gastric ulcer": "peptic_ulcer_disease",
    "pud": "peptic_ulcer_disease",
    "h pylori infection": "h_pylori",      "h pylori positive": "h_pylori",
    "cholelithiasis": "cholelithiasis",    "gallstone": "cholelithiasis",
    "gallstones": "cholelithiasis",        "gallbladder polyps": "gallbladder_polyps",
    "hiatal hernia": "hiatal_hernia",      "hiatus hernia": "hiatal_hernia",
    "dyspepsia": "dyspepsia",              "chronic constipation": "chronic_constipation",
    "hemorrhoid": "hemorrhoid",            "haemorrhoid": "hemorrhoid",
    "ibs": "ibs",                          "colitis": "colitis",
    "ulcerative colitis": "ulcerative_colitis",

    # ── Rheumatological ───────────────────────────────────────────────
    "oa": "osteoarthritis",               "knee oa": "osteoarthritis",
    "left knee oa": "osteoarthritis",     "arthritis": "osteoarthritis",
    "osteoarthritis": "osteoarthritis",
    "rheumatoid arthritis": "rheumatoid_arthritis",
    "ra": "rheumatoid_arthritis",
    "lupus": "sle",                        "sle": "sle",
    "ankylosing spondylitis": "ankylosing_spondylitis",
    "dermatomyositis": "dermatomyositis",  "scleroderma": "scleroderma",
    "behcet's disease": "behcets_disease",
    "mixed connective tissue disease": "mixed_connective_tissue_disease",
    "anca vasculitis": "anca_vasculitis",
    "lupus nephritis": "lupus_nephritis",
    "gout": "gout",                        "gouty arthritis": "gout",
    "acute gout flare": "gout",            "acute gouty athritis": "gout",

    # ── Musculoskeletal ───────────────────────────────────────────────
    "osteoporosis": "osteoporosis",
    "cervical spondylosis": "cervical_spondylosis",
    "degenerative spine disease": "degenerative_spine_disease",
    "prolapsed intervertebral disc": "herniated_disc",
    "herniated nucleus pulposus": "herniated_disc",
    "spinal stenosis": "spinal_stenosis",
    "spondylosis": "spondylosis",

    # ── Neurological ──────────────────────────────────────────────────
    "epilepsy": "epilepsy",
    "parkinson": "parkinson_disease",     "parkinson disease": "parkinson_disease",
    "parkinson's disease": "parkinson_disease",
    "parkinsons disease": "parkinson_disease",
    "parkinson syndrome": "parkinson_disease",
    "ms": "multiple_sclerosis",           "multiple sclerosis": "multiple_sclerosis",
    "charcot marie tooth disease": "charcot_marie_tooth_disease",
    "myasthenia gravis": "myasthenia_gravis",
    "autistic spectrum disorder": "autism_spectrum_disorder",
    "autism": "autism_spectrum_disorder",
    "global developmental delay": "global_developmental_delay",
    "meniere's disease": "meniere_disease",
    "meniere disease": "meniere_disease",
    "m\x83\xa9ni\x83\xa8re's disease": "meniere_disease",  # encoding variant

    # ── Mental health ─────────────────────────────────────────────────
    "depression": "mdd",
    "major depressive disorder": "mdd",
    "anxiety disorder": "anxiety",         "gad": "generalized_anxiety_disorder",
    "bipolar disorder": "bipolar_disorder",

    # ── Dermatological ────────────────────────────────────────────────
    "atopic eczema": "eczema",             "seborrheic eczema": "eczema",
    "atopic dermatitis": "eczema",
    "seborrheic dermatitis": "seborrheic_dermatitis",
    "lichen sclerosus": "lichen_sclerosus",
    "lichen sclerosis": "lichen_sclerosus",
    "alopecia areata": "alopecia_areata",
    "bullous pemphigoid": "bullous_pemphigoid",
    "onychomycosis": "onychomycosis",      "onycomycosis": "onychomycosis",
    "tinea unguium": "onychomycosis",

    # ── Haematological ────────────────────────────────────────────────
    "thalassemia minor": "thalassemia_trait",
    "thalassemia trait": "thalassemia_trait",
    "thalassaemia": "thalassemia",         "thalasemia": "thalassemia",
    "thalassaemia minor": "thalassemia_trait",
    "thalassemia carrier": "thalassemia_trait",
    "beta thalassemia": "beta_thalassemia",
    "beta thalassaemia": "beta_thalassemia",
    "beta thalassemia trait": "beta_thalassemia_trait",
    "beta thalassaemia trait": "beta_thalassemia_trait",
    "g6pd deficiency": "g6pd_deficiency",  "g6pd": "g6pd_deficiency",
    "itp": "itp",                          "aplastic anemia": "aplastic_anemia",
    "iron deficiency anemia": "iron_deficiency_anemia",
    "iron deficiency": "iron_deficiency_anemia",
    "ida": "iron_deficiency_anemia",       "anemia": "anemia",
    "polycythemia": "polycythemia",
    "myelodysplastic neoplasm": "myelodysplastic_neoplasm",
    "protein s deficiency": "protein_s_deficiency",

    # ── Infectious (chronic) ──────────────────────────────────────────
    "hiv": "hiv",                          "aids": "hiv",
    "tuberculosis": "tuberculosis",        "tb": "tuberculosis",
    "ptb": "tuberculosis",                 "ltbi": "latent_tb",
    "latent tb": "latent_tb",
    "genital herpes": "herpes_genitalis",
    "herpes genitalis": "herpes_genitalis",
    "herpes simplex infection": "herpes_simplex",
    "herpes simplex": "herpes_simplex",
    "herpes simplex genitalia": "herpes_genitalis",
    "herpes simplex genital infection": "herpes_genitalis",
    "gential herpes": "herpes_genitalis",  # typo
    "hsv": "herpes_simplex",              "hsv type 1": "herpes_simplex",
    "hsv1": "herpes_simplex",             "hsv 1": "herpes_simplex",
    "hsv type 1 infection": "herpes_simplex",
    "herpes simplex type 1": "herpes_simplex",
    "herpes simplex virus infection": "herpes_simplex",
    "herpes labialis": "herpes_simplex",
    "hsv type 2": "herpes_genitalis",     "hsv 2": "herpes_genitalis",
    "herpes type 2": "herpes_genitalis",  "herpes": "herpes_simplex",
    "hsv infection": "herpes_simplex",    "hsv1": "herpes_simplex",
    "genital warts": "genital_warts",
    "syphilis": "syphilis",               "syphillis": "syphilis",  # typo
    "hansens disease": "hansens_disease",

    # ── Gynaecological ────────────────────────────────────────────────
    "pcos": "pcos",
    "endometriosis": "endometriosis",     "endoemtriosis": "endometriosis",  # typo
    "adenomyosis": "adenomyosis",         "adenomyoma": "adenomyosis",
    "fibroid": "uterine_fibroid",         "uterine fibroids": "uterine_fibroid",
    "fibroids": "uterine_fibroid",        "lipoleiomyoma": "uterine_fibroid",
    "endometrial hyperplasia": "endometrial_hyperplasia",
    "aub": "aub",
    "ovarian cyst": "ovarian_cyst",       "left ovarian cyst": "ovarian_cyst",
    "right ovarian cyst": "ovarian_cyst", "left ovarian cysts": "ovarian_cyst",
    "endometrioma": "ovarian_cyst",       "dermoid cyst": "ovarian_cyst",
    "corpus luteal cyst": "ovarian_cyst", "hemorrhagic cyst": "ovarian_cyst",
    "mucinous cystadenoma": "ovarian_cyst",
    "cervical polyps": "cervical_polyps",
    "endometrial polyp": "endometrial_polyp",
    "hydrosalpinx": "hydrosalpinx",
    "dysmenorrhea": "dysmenorrhea",
    "bacterial vaginosis": "bacterial_vaginosis",
    "bv": "bacterial_vaginosis",
    "vaginal candidiasis": "vaginal_candidiasis",
    "vulvovaginal candidiasis": "vaginal_candidiasis",
    "vulvavaginal candidiasis": "vaginal_candidiasis",  # typo
    "vagina candidiasis": "vaginal_candidiasis",        # typo

    # ── Urological ────────────────────────────────────────────────────
    "bph": "bph",
    "benign prostate hyperplasia": "bph",
    "benign prostatic hyperplasia": "bph",
    "prostatomegaly": "bph",
    "urinary tract infection": "uti",     "cystitis": "uti",
    "pyelonephritis": "uti",              "urethritis": "uti",
    "candida": "candidiasis",             "candida infection": "candidiasis",

    # ── Oncological ───────────────────────────────────────────────────
    "breast ca": "breast_cancer",         "breast cancer": "breast_cancer",
    "left breast ca": "breast_cancer",    "ca breast": "breast_cancer",
    "lung ca": "lung_cancer",             "lung cancer": "lung_cancer",
    "lung squamous cell carcinoma": "lung_cancer",
    "colon ca": "colon_cancer",           "colon cancer": "colon_cancer",
    "colorectal ca": "colorectal_cancer", "colorectal cancer": "colorectal_cancer",
    "ovarian ca": "ovarian_cancer",       "ovarian cancer": "ovarian_cancer",
    "cervical cancer": "cervical_cancer",
    "bladder ca": "bladder_cancer",       "bladder cancer": "bladder_cancer",
    "renal ca": "kidney_cancer",          "renal cancer": "kidney_cancer",
    "kidney mass": "kidney_cancer",
    "liver ca": "liver_cancer",           "liver cancer": "liver_cancer",
    "hcc": "hepatocellular_carcinoma",
    "hepatocellular carcinoma": "hepatocellular_carcinoma",
    "thyroid ca": "thyroid_cancer",       "thyroid cancer": "thyroid_cancer",
    "thyroid malignancy": "thyroid_cancer",
    "thyroid carcinoma": "thyroid_cancer",
    "endometrial cancer": "endometrial_cancer",
    "uterine ca": "endometrial_cancer",
    "prostate cancer": "prostate_cancer",
    "lymphoma": "lymphoma",               "hodgkin lymphoma": "hodgkin_lymphoma",
    "paraganglioma": "paraganglioma",
    "neuroendocrine carcinoma": "neuroendocrine_carcinoma",
    "urothelial carcinoma": "urothelial_carcinoma",
    "testicular cancer": "testicular_cancer",
    "bone cancer": "bone_cancer",
    "npc cancer": "npc_cancer",
    "benign brain tumour": "npc_cancer",  # reclassify if needed
    "myelodysplastic neoplasm": "myelodysplastic_neoplasm",
    "ca": None,          # too vague — drop
    "cancer": None,      # too vague — drop

    # ── Genetic / Congenital ──────────────────────────────────────────
    "klinefelter syndrome": "klinefelter_syndrome",
    "klinefelter": "klinefelter_syndrome",
    "down syndrome": "down_syndrome",
    "marfan syndrome": "marfan_syndrome",
    "turner syndrome": "turner_syndrome",
    "congenital heart disease": "congenital_heart_disease",
    "hirschprung disease": "hirschsprung_disease",
    "hirschsprung disease": "hirschsprung_disease",
    "cleft palate": "cleft_palate",       "laryngomalacia": "laryngomalacia",
    "didelphys uterus": "didelphys_uterus",
    "ddh": "ddh",                         "ctev": "ctev",
    "charcot marie tooth disease": "charcot_marie_tooth_disease",

    # ── Other chronic ─────────────────────────────────────────────────
    "vitamin d insufficiency": "vitamin_d_deficiency",
    "vitamin d deficiency": "vitamin_d_deficiency",
    "gingivitis": "gingivitis",
    "diabetic foot ulcer": "diabetic_foot_ulcer",
    "dfu": "diabetic_foot_ulcer",
    "obesity": "obesity",                 "morbid obesity": "obesity",
    "overweight": "obesity",
    "cholelithiasis": "cholelithiasis",

    # ── ACUTE → explicitly drop ───────────────────────────────────────
    # (in case any of these sneak through the cache as non-None)
    "urti": None,         "upper respiratory tract infection": None,
    "pharyngitis": None,  "acute pharyngitis": None,
    "tonsillitis": None,  "acute tonsillitis": None,
    "tonsilitis": None,   "sinusitis": None,
    "otitis media": None, "otitis externa": None,
    "conjunctivitis": None, "bacterial conjunctivitis": None,
    "pneumonia": None,    "bronchopneumonia": None,
    "bronchiolitis": None,"acute bronchiolitis": None,
    "croup": None,        "bronchitis": None,
    "dengue": None,       "dengue fever": None,
    "hfmd": None,         "hand foot mouth disease": None,
    "hand foot mouth disease hfmd": None,
    "varicella": None,    "varicella zoster": None,
    "varicella zoster infection": None,   "chicken pox": None,
    "herpes zoster": None,"shingles": None,
    "herpes zoster infection": None,
    "kawasaki disease": None,
    "gastroenteritis": None, "acute gastroenteritis": None,
    "gatroenteritis": None,
    "influenza": None,    "influenza a": None,  "influenza b": None,
    "influenza a infection": None,
    "cellulitis": None,   "preseptal cellulitis": None,
    "folliculitis": None, "impetigo": None,
    "ectopic pregnancy": None,
    "threatened miscarriage": None,
    "hyperemesis gravidarum": None,
    "molar pregnancy": None,
    "appendicitis": None, "acute appendicitis": None,
    "aki": None,          "anaphylaxis": None,
    "scarlet fever": None,"mumps": None,
    "measles": None,      "leptospirosis": None,
    "typhoid": None,      "cholera": None,
    "rheumatic fever": None,
    "mastitis": None,     "lymphadenitis": None,
    "balanitis": None,    "balanoposthitis": None,
    "orchitis": None,     "epididymitis": None,
    "covid 19": None,     "covid 19 infection": None,
    "covid pneumonia": None,
    "scabies": None,      "tinea cruris": None,
    "tinea corporis": None, "tinea versicolor": None,
    "tinea": None,        "tinea vesicolor": None,
    "tinea faciei": None,
    "gonorrhea": None,    "chlamydia": None,
    "trichomoniasis": None,
    "vaginitis": None,    "vulvovaginitis": None,
    "bacterial vaginitis": None,
    "pelvic inflammatory disease": None,  "pid": None,
    "salpingitis": None,  "mastitis": None,
    "molluscum contagiosum": None,
    "gbs": None,          "scarlet fever": None,
    "sti": None,          "std": None,
    "chancroid": None,    "urosepsis": None,
    "dysentery": None,    "enteritis": None,
    "oral thrush": None,  "perianal candidiasis": None,
    "otomycosis": None,   "chalazion": None,
    "abscess": None,      "gangrene": None,
    "anemia in pregnancy": None,
    "acute vulvitis": None,
    "bell's palsy": None,
    "varicella meningitis": None,
    "omphalitis": None,   "ureaplasma infection": None,
    "asymptomatic bacteriuria": None,
    "cap": None,          "community acquired pneumonia": None,
    "renal colic": None,  "jaundice": None,
    "calculous cholecystitis": None,
    "acute gastritis": None,
    "sub mandibular abscess": None,
    "breast abscess": None,

    # ── VACCINATIONS → explicitly drop ────────────────────────────────
    # A vaccination visit ≠ having the disease.
    "vaccine": None,              "vaccination": None,
    "immunisation": None,         "immunization": None,
    "hepatitis b vaccination": None,  "hep b vaccination": None,
    "hepatitis b vaccine": None,      "hep b vaccine": None,
    "hepatitis a vaccination": None,  "hep a vaccination": None,
    "hepatitis a vaccine": None,      "hep a vaccine": None,
    "hepatitis a b vaccine": None,    "twinrix": None,
    "hpv vaccine": None,          "hpv vaccination": None,
    "cervical cancer vaccine": None,  "gardasil": None,
    "influenza vaccine": None,    "flu vaccine": None,
    "covid vaccine": None,        "covid vaccination": None,
    "pneumococcal vaccine": None, "mmr vaccine": None,
    "varicella vaccine": None,    "chicken pox vaccine": None,
    "tdap vaccine": None,         "tetanus vaccine": None,
    "meningococcal vaccine": None,"typhoid vaccine": None,
    "rabies vaccine": None,       "travel vaccine": None,
}


def normalize_disease(x):
    """Map raw disease label to canonical name using NORMALIZE_MAP."""
    if x is None or pd.isna(x):
        return None
    x = str(x).strip().lower()
    x = re.sub(r"\s+", " ", x)
    return NORMALIZE_MAP.get(x, x)   # unknown → pass through (caught by whitelist)

# =========================
# 🧹 CLEAN TEXT
# =========================
def clean_text(x):
    if x is None:
        return None
    x = str(x).lower()
    x = re.sub(r"<.*?>", " ", x)
    x = x.replace("&nbsp;", " ")
    x = re.sub(r"[^a-z0-9\s]", " ", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x if x else None

# =========================
# 🔍 DIAGNOSIS JSON PARSER
# =========================
def parse_diagnosis_list(x):
    if pd.isna(x) or str(x).strip().lower() in ("nan", "none", ""):
        return []
    text = str(x).strip()
    try:
        items = json.loads(text)
        if isinstance(items, list):
            return [str(i).strip() for i in items if str(i).strip()]
        return [str(items).strip()]
    except Exception:
        pass
    try:
        items = ast.literal_eval(text)
        if isinstance(items, list):
            return [str(i).strip() for i in items if str(i).strip()]
    except Exception:
        pass
    return [text]

def parse_and_clean_diagnosis(x):
    """
    Parse the JSON diagnosis array and clean each item.
    Returns a list of cleaned strings ready for cache lookup.
    e.g. '["LEFT EYE STYE", "HYPERTENSION"]' → ['left eye stye', 'hypertension']
    """
    raw_items = parse_diagnosis_list(x)
    return [c for c in (clean_text(i) for i in raw_items) if c]

def lookup_cache_multi(cleaned_diag_list):
    """Look up each cleaned diagnosis item in the cache; return union of all hits."""
    results = set()
    for cleaned in cleaned_diag_list:
        val = cache.get(cleaned)
        if val and str(val).lower() not in ("none", "nan", ""):
            for part in str(val).split(","):
                part = part.strip().lower()
                if part:
                    results.add(part)
    return list(results) if results else None

def extract_from_notes(notes_text):
    """
    Keyword-match known chronic diseases in free-text doctor notes.

    Skips matches where a negation word appears in the 40 characters
    immediately before the keyword — handles patterns like:
      'no uti symptoms', 'rule out hypertension', 'tro diabetes',
      'not diabetic', 'denies chest pain'.
    """
    if not notes_text:
        return []

    text = " " + notes_text.lower() + " "

    NEGATIONS = [
        " no ", " not ", " without ", " denies ",
        " rule out ", " ruled out ", " r/o ", " tro ",
        " exclude ", " excluded ", " unlikely ", " query ",
        # Vaccination context — mentioned for vaccination, not active disease
        " vaccin", " immunis", " immuniz", " jab ", " dose ",
        "1st dose", "2nd dose", "3rd dose", "booster",
    ]

    found = set()
    for disease, keywords in NOTES_KEYWORDS.items():
        for kw in keywords:
            search_from = 0
            while True:
                idx = text.find(kw, search_from)
                if idx == -1:
                    break

                # Find the start of the current clause by looking for the most
                # recent clause boundary (punctuation or connectors like "but")
                # before the keyword. A negation only applies within its clause.
                clause_start = 0
                for boundary in ('.', ';', '\n'):
                    p = text.rfind(boundary, 0, idx)
                    if p > clause_start:
                        clause_start = p + 1
                for connector in (' but ', ' and ', ' however ', ' although ', ' while '):
                    p = text.rfind(connector, 0, idx)
                    if p > clause_start:
                        clause_start = p + len(connector)

                # Check context before keyword (negation words) AND after keyword
                # (vaccination context like "dose", "vaccine" after the keyword).
                clause_context = text[clause_start: idx + len(kw)]
                post_context   = text[idx: idx + len(kw) + 40]   # 40 chars after start of kw

                if (not any(neg in clause_context for neg in NEGATIONS)
                        and not any(neg in post_context for neg in NEGATIONS)):
                    found.add(disease)
                    break          # non-negated match found → next disease
                search_from = idx + 1  # this match was negated → keep searching
    return list(found)

# =========================
# 🤖 OPENAI CANONICALIZATION
# One API call on residual unique labels
# =========================
def canonicalize_with_openai(unique_labels):
    if not unique_labels or client is None:
        return {}

    labels_str = json.dumps(sorted(unique_labels))
    prompt = f"""You are a medical terminology normalizer for a clinical ML pipeline.

Normalize each disease label to a canonical standard form. Rules:
- Use lowercase with underscores for multi-word terms
- Merge obvious duplicates
- Use standard abbreviations: hfmd, uti, ckd, t2dm, gerd, pcos, gdm, copd, mdd, nafld, esrf, hpv, sle
- Fix spelling/typo errors
- Return ONLY a valid JSON object: {{"original_label": "canonical_label", ...}}

Labels:
{labels_str}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Medical terminology normalizer. Return only valid JSON."},
                {"role": "user",   "content": prompt}
            ],
            temperature=0
        )
        content = response.choices[0].message.content.strip()
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                print("⚠️  OpenAI returned invalid JSON")
                return {}
    except Exception as e:
        print(f"⚠️  OpenAI canonicalization skipped: {e}")
        return {}
    return {}

# ============================================================
# 📦 LOAD CACHE + DATA
# ============================================================
print("Loading cache...")
with open(CACHE_FILE, "r") as f:
    cache = json.load(f)

print("Loading input data...")
df = pd.read_excel(INPUT_FILE)
print(f"Input rows: {len(df)}")

# ============================================================
# 🔍 STEP 1 — CLEAN + EXTRACT DISEASES FROM DIAGNOSIS
#
# diagnosis column contains a JSON array, e.g. ["DIABETES", "HYPERTENSION"]
# We parse it, clean each item, then look each up in the cache individually.
# diagnosis_clean = human-readable joined string (for auditing / output CSV)
# ============================================================
df["diag_list_clean"]   = df["diagnosis"].apply(parse_and_clean_diagnosis)
df["diagnosis_clean"]   = df["diag_list_clean"].apply(
    lambda x: " | ".join(x) if x else None
)
df["disease_from_diag"] = df["diag_list_clean"].apply(lookup_cache_multi)

# ============================================================
# 🔍 STEP 2 — CLEAN + EXTRACT DISEASES FROM DOCTOR NOTES
#   doctor_notes_clean: HTML stripped, lowercased, punctuation removed
#   → exact cache lookup (if the full note text is a cache key)
#   → keyword extraction (catches diseases mentioned anywhere in the note)
# ============================================================
df["doctor_notes_clean"]          = df["doctor_notes"].apply(clean_text)
df["disease_from_notes_cache"]    = df["doctor_notes_clean"].map(cache)
df["disease_from_notes_keywords"] = df["doctor_notes_clean"].apply(extract_from_notes)

# ============================================================
# 🔀 STEP 3 — UNION ALL SOURCES PER ROW
# ============================================================
def combine_all_sources(row):
    results = set()
    if row["disease_from_diag"]:
        results.update(row["disease_from_diag"])
    val = row["disease_from_notes_cache"]
    if val and not pd.isna(val) and str(val).lower() not in ("none", "nan", ""):
        for part in str(val).split(","):
            p = part.strip().lower()
            if p:
                results.add(p)
    if row["disease_from_notes_keywords"]:
        results.update(row["disease_from_notes_keywords"])
    return list(results) if results else None

df["final_disease_list"] = df.apply(combine_all_sources, axis=1)
print(f"Rows with at least one disease found: {df['final_disease_list'].notna().sum()}")

# ============================================================
# 🔥 STEP 4 — KEEP ALL ROWS; EXPLODE ONLY DISEASE ROWS
# ============================================================
df_with    = df[df["final_disease_list"].notna()].copy()
df_without = df[df["final_disease_list"].isna()].copy()

df_with = df_with.explode("final_disease_list")
df_with["final_disease"] = df_with["final_disease_list"].str.strip().str.lower()
_drop_cols = ["final_disease_list", "diag_list_clean",
              "disease_from_diag", "disease_from_notes_cache",
              "disease_from_notes_keywords"]

df_with    = df_with.drop(columns=_drop_cols)

df_without["final_disease"] = None
df_without = df_without.drop(columns=_drop_cols)

df_all = pd.concat([df_with, df_without], ignore_index=True)

# ============================================================
# 🧠 STEP 5 — NORMALIZE TO CANONICAL NAMES
# ============================================================
df_all["final_disease"] = df_all["final_disease"].apply(
    lambda x: normalize_disease(x) if pd.notna(x) else None
)

# ============================================================
# ✅ STEP 6 — CHRONIC DISEASE WHITELIST FILTER
#
# Only diseases in CHRONIC_DISEASES are kept.
# Everything else (acute diseases, vague labels, unknowns) → NaN.
# ============================================================
df_all["final_disease"] = df_all["final_disease"].apply(
    lambda x: x if pd.notna(x) and x in CHRONIC_DISEASES else None
)

# ============================================================
# 💉 STEP 6b — VACCINATION SAFETY NET
#
# If the primary diagnosis text is clearly a vaccination visit
# (contains "vaccin", "immunis", "immuniz", "dose", "jab"),
# the patient is getting a jab — not being diagnosed with the
# disease.  Force final_disease = None for those rows so we
# don't record false disease history.
# ============================================================
_VAX_PATTERN = r'vaccin|immunis|immuniz|\bjab\b|1st dose|2nd dose|3rd dose|booster'
_vax_mask = df_all["diagnosis_clean"].str.contains(_VAX_PATTERN, na=False, case=False, regex=True)
n_vax_cleared = (_vax_mask & df_all["final_disease"].notna()).sum()
df_all.loc[_vax_mask, "final_disease"] = None
print(f"Vaccination rows cleared of disease label: {n_vax_cleared}")

# ============================================================
# 🤖 STEP 7 — OPENAI CANONICALIZATION (1 API call)
#   Handles any residual inconsistencies after step 5-6.
# ============================================================
unique_labels = df_all["final_disease"].dropna().unique().tolist()
print(f"\nUnique chronic labels before OpenAI pass: {len(unique_labels)}")

canon_map = canonicalize_with_openai(unique_labels)

if canon_map:
    df_all["final_disease"] = df_all["final_disease"].apply(
        lambda x: canon_map.get(x, x) if pd.notna(x) else None
    )
    # Re-apply whitelist after OpenAI canonicalization
    df_all["final_disease"] = df_all["final_disease"].apply(
        lambda x: x if pd.notna(x) and x in CHRONIC_DISEASES else None
    )
    print(f"Unique chronic labels after OpenAI pass: {df_all['final_disease'].nunique()}")

# ============================================================
# KEEP ALL diseases (including rare ones)
# No frequency filtering
# ============================================================
# ============================================================
# 💾 SAVE
# ============================================================
df_all.to_csv(OUTPUT_FILE, index=False)

# Disease distribution with site split:
# Total cases per disease, and how many are from Cheras vs Gamuda.
df_disease_counts = (
    df_all[df_all["final_disease"].notna()]
    .assign(Source_norm=lambda d: d["Source"].fillna("").astype(str).str.strip().str.lower())
    .groupby("final_disease")
    .agg(
        Total=("final_disease", "size"),
        Cheras=("Source_norm", lambda s: (s == "cheras").sum()),
        Gamuda=("Source_norm", lambda s: (s == "gamuda").sum()),
    )
    .sort_values("Total", ascending=False)
    .reset_index()
)
df_disease_counts.to_csv(OUTPUT_DISEASE_ONLY_FILE, index=False)

print("\n✅ DONE")
print(f"Total rows saved:         {len(df_all)}")
print(f"Rows with disease label:  {df_all['final_disease'].notna().sum()}")
print(f"Rows without (acute etc): {df_all['final_disease'].isna().sum()}")
print(f"Unique chronic diseases:  {df_all['final_disease'].nunique()}")
print(f"Disease-only audit file:  {OUTPUT_DISEASE_ONLY_FILE}")
print("\nDisease distribution (with Cheras/Gamuda split):")
print(df_disease_counts.head(40))
