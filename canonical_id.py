# patient name + dob -> canonical id

import pandas as pd
import hashlib

# =========================
# LOAD FILE
# =========================
df = pd.read_excel("raw/cheras_gamuda.xlsx")

# =========================
# CLEAN NAME (important)
# =========================
def clean_name(x):
    if pd.isna(x):
        return ""
    return str(x).strip().lower()

df["name_clean"] = df["patient_name"].apply(clean_name)

# =========================
# CLEAN DOB
# =========================
df["dob"] = pd.to_datetime(df["dob"], errors="coerce")
df["dob_str"] = df["dob"].astype(str)

# =========================
# CREATE CANONICAL ID
# =========================
def generate_id(row):
    key = row["name_clean"] + "_" + row["dob_str"]
    return hashlib.md5(key.encode()).hexdigest()[:12]  # short ID

df["canonical_patient_id"] = df.apply(generate_id, axis=1)

# =========================
# SAVE
# =========================
df.to_excel("cheras_gamuda/canonical/cheras_gamuda_with_canonical_id.xlsx", index=False)

print("✅ Canonical ID created")
print("Unique original patients:", df["patient_id"].nunique())
print("Unique canonical patients:", df["canonical_patient_id"].nunique())