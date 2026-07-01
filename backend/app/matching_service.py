"""
matching_service.py

Thin glue layer between the FastAPI request/response schemas and your
existing pipeline functions (find_ranked_candidates,
rank_shortlist_by_predicted_survival). No matching/scoring logic lives
here -- it all stays in app/pipeline/*.py, exactly as you built it.
"""
import numpy as np
import pandas as pd

from app import pipeline as _pipeline_bootstrap  # noqa: F401  (adds backend/app/pipeline to sys.path)
from matching_pipeline import (  # bare module name -- must match how Colab pickled FittedCoxModel
    find_ranked_candidates,
    rank_shortlist_by_predicted_survival,
    FittedCoxModel,
)
from app.schemas import MatchRequest, CandidateOut, SurvivalCurveOut
from app.state import state


def _recipient_series(req: MatchRequest) -> pd.Series:
    r = req.recipient
    return pd.Series({
        "Patient_BloodType": r.blood_type,
        "Patient_Age": r.age,
        "Patient_BMI": r.bmi,
        "Biological_Markers": r.biological_markers,
        "latitude": r.latitude,
        "longitude": r.longitude,
        "Patient_A1": r.hla.A[0], "Patient_A2": r.hla.A[1],
        "Patient_B1": r.hla.B[0], "Patient_B2": r.hla.B[1],
        "Patient_DR1": r.hla.DR[0], "Patient_DR2": r.hla.DR[1],
    })


def _survival_features(rows: pd.DataFrame, recipient: pd.Series, donor_age_mean: float, cit_mean: float) -> pd.DataFrame:
    """Rebuild the exact feature frame rank_shortlist_by_predicted_survival uses,
    so we can also ask the model for a full curve (not just one horizon)."""
    features = pd.DataFrame({
        "Donor_Age": rows["Donor_Age"].astype(float),
        "Cold_Ischemia_Time_Hours": rows["driving_duration_hours"].astype(float),
        "HLA_Mismatch_Total": rows["hla_mismatch_total"].astype(float),
        "Patient_Age": float(recipient["Patient_Age"]),
        "Patient_BMI": float(recipient["Patient_BMI"]),
        "Biological_Markers": float(recipient["Biological_Markers"]),
        "Organ_HealthScore": rows["organ_health_score"].astype(float),
    })
    features["Donor_Age_x_CIT"] = (
        (features["Donor_Age"] - donor_age_mean) * (features["Cold_Ischemia_Time_Hours"] - cit_mean)
    )
    return features


def run_match(req: MatchRequest):
    recipient = _recipient_series(req)
    w = req.weights

    shortlist = find_ranked_candidates(
        recipient,
        state.donor_pool,
        distance_half_life_hours=req.distance_half_life_hours,
        hla_weight=w.hla,
        distance_weight=w.distance,
        organ_health_weight=w.organ_health,
        age_weight=w.age,
    )
    n_abo_compatible = len(shortlist)

    candidates_df = shortlist
    top_curves = []

    if state.cox_model_loaded and not shortlist.empty:
        ranked = rank_shortlist_by_predicted_survival(
            shortlist,
            recipient,
            state.cox_model,
            horizon_years=req.horizon_years,
            shortlist_size=req.shortlist_size,
        )
        candidates_df = ranked

        # Full survival curves for the top N (for the chart)
        top_n_df = ranked.head(req.top_n)
        means = state.cox_model.feature_means if isinstance(state.cox_model, FittedCoxModel) else {}
        donor_age_mean = means.get("Donor_Age")
        cit_mean = means.get("Cold_Ischemia_Time_Hours")
        features = _survival_features(top_n_df, recipient, donor_age_mean, cit_mean)

        time_grid = np.linspace(0, req.curve_max_years, req.curve_points).tolist()
        model = state.cox_model.model if isinstance(state.cox_model, FittedCoxModel) else state.cox_model
        surv_df = model.predict_survival_function(features, times=time_grid)
        # surv_df: rows = times, columns = one per candidate, in features' row order
        for i, (_, row) in enumerate(top_n_df.iterrows()):
            top_curves.append(SurvivalCurveOut(
                donor_id=str(row["Donor_ID"]),
                time_years=time_grid,
                survival=surv_df.iloc[:, i].values.tolist(),
            ))
    else:
        candidates_df = shortlist.sort_values("combined_score", ascending=False).head(req.shortlist_size)

    candidates = []
    for _, row in candidates_df.iterrows():
        candidates.append(CandidateOut(
            donor_id=str(row["Donor_ID"]),
            blood_type=str(row["Donor_BloodType"]),
            age=float(row["Donor_Age"]),
            city=str(row.get("city", "")),
            distance_km=float(row["distance_km"]),
            driving_duration_hours=float(row["driving_duration_hours"]),
            hla_matched_total=int(row["hla_matched_total"]),
            hla_mismatch_total=int(row["hla_mismatch_total"]),
            organ_health_score=float(row["organ_health_score"]),
            combined_score=float(row["combined_score"]),
            predicted_survival_at_horizon=(
                float(row["predicted_survival_at_horizon"])
                if "predicted_survival_at_horizon" in row and pd.notna(row["predicted_survival_at_horizon"])
                else None
            ),
            predicted_median_survival_years=(
                None if "predicted_median_survival_years" not in row or not np.isfinite(row["predicted_median_survival_years"])
                else float(row["predicted_median_survival_years"])
            ),
        ))

    return {
        "n_abo_compatible": n_abo_compatible,
        "n_total_donor_pool": len(state.donor_pool),
        "candidates": candidates,
        "top_curves": top_curves,
    }
