"""
Suggest services/packages for predicted diseases.

Input files:
  - prediction/patient_risk_predictions_6m_12m.csv
  - raw/disease/disease_service_package.xlsx

Outputs:
  - prediction/analysis/disease_service_package_recommendations.csv
  - prediction/analysis/patient_service_package_suggestions.csv
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


PREDICTION_CANDIDATES = [
    "prediction/patient_risk_predictions_6m_12m.csv",
    "prediction/prediction output/patient_risk_predictions_6m_12m.csv",
    "cheras_gamuda/prediction/patient_risk_predictions_6m_12m.csv",
]
MAPPING_FILE = "raw/disease/disease_service_package.xlsx"
OUTPUT_DIR = "prediction/"


def _pick_existing_path(paths: list[str]) -> str:
    for p in paths:
        if Path(p).exists():
            return p
    raise FileNotFoundError(f"Prediction file not found. Checked: {paths}")


def _clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def _build_disease_recommendations(mapping_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    for disease, grp in mapping_df.groupby("disease_key", sort=True):
        g = grp.copy()
        g["pack_price_num"] = pd.to_numeric(g["pack_price"], errors="coerce")

        status_vals = sorted({s for s in g["status_clean"].tolist() if s})
        status_text = ", ".join(status_vals) if status_vals else "unknown"

        package_rows = g[g["package_clean"] != ""].copy()
        if not package_rows.empty:
            package_rows = package_rows.sort_values(
                ["pack_price_num", "package_clean"],
                na_position="last",
            )
            best_pkg = package_rows.iloc[0]
            alt_pkg = (
                package_rows[["package_clean", "pack_price_num"]]
                .drop_duplicates()
                .head(3)
            )
            alt_pkg_text = " | ".join(
                f"{r['package_clean']} (RM {r['pack_price_num']:.2f})"
                if pd.notna(r["pack_price_num"])
                else r["package_clean"]
                for _, r in alt_pkg.iterrows()
            )
            package_name = best_pkg["package_clean"]
            package_price = (
                round(float(best_pkg["pack_price_num"]), 2)
                if pd.notna(best_pkg["pack_price_num"])
                else None
            )
            package_reason = best_pkg["package_reason_clean"]
        else:
            package_name = ""
            package_price = None
            package_reason = ""
            alt_pkg_text = ""

        service_rows = g[g["service_clean"] != ""].copy()
        if not service_rows.empty:
            svc_counts = (
                service_rows.groupby(["service_clean", "service_reason_clean"])
                .size()
                .reset_index(name="cnt")
                .sort_values(["cnt", "service_clean"], ascending=[False, True])
            )
            best_svc = svc_counts.iloc[0]
            service_name = best_svc["service_clean"]
            service_reason = best_svc["service_reason_clean"]
            alt_svc_text = " | ".join(svc_counts["service_clean"].head(3).tolist())
        else:
            service_name = ""
            service_reason = ""
            alt_svc_text = ""

        rows.append(
            {
                "disease": disease,
                "mapping_status": status_text,
                "recommended_service": service_name,
                "service_reason": service_reason,
                "recommended_package": package_name,
                "recommended_package_price_rm": package_price,
                "package_reason": package_reason,
                "alternative_services": alt_svc_text,
                "alternative_packages": alt_pkg_text,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    prediction_file = _pick_existing_path(PREDICTION_CANDIDATES)
    print(f"[LOAD] prediction file: {prediction_file}")
    pred_df = pd.read_csv(prediction_file, low_memory=False)

    print(f"[LOAD] mapping file: {MAPPING_FILE}")
    map_df = pd.read_excel(MAPPING_FILE, sheet_name="mapping")

    # Normalize mapping columns.
    map_df["disease_key"] = _clean_text(map_df["disease"]).str.lower()
    map_df["status_clean"] = _clean_text(map_df.get("status", pd.Series(dtype=str))).str.lower()
    map_df["service_clean"] = _clean_text(map_df.get("service", pd.Series(dtype=str)))
    map_df["service_reason_clean"] = _clean_text(map_df.get("service_reason", pd.Series(dtype=str)))
    map_df["package_clean"] = _clean_text(map_df.get("package", pd.Series(dtype=str)))
    map_df["package_reason_clean"] = _clean_text(map_df.get("package_reason", pd.Series(dtype=str)))

    reco_df = _build_disease_recommendations(map_df)
    reco_file = f"{OUTPUT_DIR}/disease_service_package_recommendations.csv"
    reco_df.to_csv(reco_file, index=False)

    # Attach recommendations to each prediction row.
    out_df = pred_df.copy()
    out_df["disease_key"] = _clean_text(out_df["disease"]).str.lower()
    out_df = out_df.merge(reco_df, left_on="disease_key", right_on="disease", how="left")
    out_df = out_df.drop(columns=["disease_key", "disease_y"], errors="ignore")
    out_df = out_df.rename(columns={"disease_x": "disease"})

    leading_cols = [
        "patient_id",
        "patient_name",
        "source",
        "disease",
        "prediction_window",
        "risk_percentage",
        "recall_priority",
        "mapping_status",
        "recommended_service",
        "recommended_package",
        "recommended_package_price_rm",
    ]
    ordered = [c for c in leading_cols if c in out_df.columns]
    ordered += [c for c in out_df.columns if c not in ordered]
    out_df = out_df[ordered]

    out_file = f"{OUTPUT_DIR}/patient_service_package_suggestions.csv"
    out_df.to_csv(out_file, index=False)

    print("[DONE]")
    print(f"Predictions: {len(pred_df):,}")
    print(f"Diseases in mapping: {map_df['disease_key'].nunique():,}")
    print(f"Disease recommendations: {len(reco_df):,}")
    print(f"Saved: {reco_file}")
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    main()
