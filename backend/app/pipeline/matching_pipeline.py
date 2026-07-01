"""
matching_pipeline.py

Chains Stage 1 (ABO filter) -> Stage 2 (geographic ranking) -> Stage 3
(HLA scoring) into a single function that takes one recipient and a donor
pool, and returns a ranked candidate table ready for Stage 4 (the
survival model in Kidney_Survival_Modeling.ipynb).

This module ties together abo_match.py, geo_match.py, and hla_match.py --
all three must be present alongside this file (or on sys.path).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union
import pandas as pd

from abo_match import filter_compatible_donors
from geo_match import rank_donors_by_distance
from hla_match import HLAReport, compute_compatibility


@dataclass
class FittedCoxModel:
    """
    Bundles a fitted CoxPHFitter with the training-set means needed to
    correctly reconstruct the Donor_Age_x_CIT interaction term at prediction
    time.

    Passing the model and means separately creates a silent failure mode:
    if the model is re-fit on different data and the caller forgets to
    recompute the means, predictions are biased with no error raised.
    Bundling them here makes it impossible to use the model without the
    means it was trained with.

    Usage
    -----
    At fit time (in your notebook):

        DONOR_AGE_MEAN = train_df["Donor_Age"].mean()
        CIT_MEAN = train_df["Cold_Ischemia_Time_Hours"].mean()

        cph = CoxPHFitter()
        cph.fit(train_df[feature_cols + ["Time_To_Event_Years", "Event_Observed"]], ...)

        fitted_cox = FittedCoxModel(
            model=cph,
            feature_means={"Donor_Age": DONOR_AGE_MEAN, "Cold_Ischemia_Time_Hours": CIT_MEAN},
        )

    Then pass `fitted_cox` to rank_shortlist_by_predicted_survival instead
    of passing the model and means separately.
    """
    model: object  # lifelines.CoxPHFitter (typed as object to avoid hard import)
    feature_means: Dict[str, float]  # must contain "Donor_Age" and "Cold_Ischemia_Time_Hours"

    def __post_init__(self):
        required = {"Donor_Age", "Cold_Ischemia_Time_Hours"}
        missing = required - set(self.feature_means.keys())
        if missing:
            raise ValueError(
                f"FittedCoxModel.feature_means is missing required keys: {missing}. "
                f"These must be the TRAINING SET means used when fitting the model, "
                f"not recomputed from any other dataset."
            )

    def predict_survival_function(self, features, times):
        return self.model.predict_survival_function(features, times=times)

    def predict_median(self, features):
        return self.model.predict_median(features)


def donor_age_score(age: float, ideal_age: float = 30.0, decay_rate: float = 40.0) -> float:
    """
    Convert donor age into a soft 0-1 ranking score, higher = better.

    Unlike distance (where "closer is always better" with no floor), donor
    age isn't simply "younger is always better down to 0" -- clinically,
    donors below ~18 are not applicable here, and the practical difference
    between a 25- and 35-year-old donor is small. What matters most is
    avoiding the OLD end, where age-related organ decline and the donor
    age x CIT interaction (see generate_synthetic_data.py) become
    significant risk multipliers.

    We use the same family of function as distance_score (exponential
    decay), but anchored on AGE ABOVE an "ideal" reference age rather than
    age above zero -- ages at or below ideal_age all score close to 1.0,
    and the score decays as age increases past that point.

        score = 0.5 ** (max(0, age - ideal_age) / decay_rate)

    ideal_age=30: ages 18-30 all score ~1.0 (negligible penalty in that
    range, consistent with the modest literature effect size for age
    differences among younger donors).
    decay_rate=40: chosen so a 70-year-old donor (40 years above ideal)
    scores 0.5 -- i.e. half-credit at a donor age that's old but still
    within the dataset's range (18-75), giving meaningful separation
    across the realistic donor age range without making very old donors
    score at literally zero (soft penalty, consistent with Stage 2/3's
    design -- nothing should be a hard cutoff here).
    """
    if age < 0:
        raise ValueError(f"age must be non-negative, got {age}")
    excess = max(0.0, age - ideal_age)
    return 0.5 ** (excess / decay_rate)


def _build_hla_report(patient_id: str, row: pd.Series, prefix: str) -> HLAReport:
    """
    Build an HLAReport from a row that has columns like A1, A2, B1, B2,
    DR1, DR2 (optionally prefixed, e.g. Donor_A1 / Patient_A1).
    """
    alleles = {
        "A": (row[f"{prefix}A1"], row[f"{prefix}A2"]),
        "B": (row[f"{prefix}B1"], row[f"{prefix}B2"]),
        "DR": (row[f"{prefix}DR1"], row[f"{prefix}DR2"]),
    }
    return HLAReport(patient_id=patient_id, alleles=alleles)


def find_ranked_candidates(
    recipient: pd.Series,
    donor_pool: pd.DataFrame,
    recipient_blood_type_col: str = "Patient_BloodType",
    donor_blood_type_col: str = "Donor_BloodType",
    recipient_lat_col: str = "latitude",
    recipient_lon_col: str = "longitude",
    donor_lat_col: str = "latitude",
    donor_lon_col: str = "longitude",
    recipient_hla_prefix: str = "Patient_",
    donor_hla_prefix: str = "Donor_",
    donor_organ_health_col: str = "Organ_HealthScore",
    donor_age_col: str = "Donor_Age",
    geo_method: str = "haversine_fallback",
    distance_half_life_hours: float = 6.0,
    age_ideal_age: float = 30.0,
    age_decay_rate: float = 40.0,
    hla_weight: float = 0.35,
    distance_weight: float = 0.25,
    organ_health_weight: float = 0.25,
    age_weight: float = 0.15,
) -> pd.DataFrame:
    """
    Run Stages 1-3 for a single recipient against a donor pool.

    Parameters
    ----------
    recipient : a single row (pd.Series) with blood type, lat/lon, and
        HLA allele columns for one recipient.
    donor_pool : DataFrame with the same kinds of columns for many donors,
        plus a donor organ health score column (0-1, higher = healthier;
        see donor_organ_health_col) and a donor age column (see donor_age_col).
    hla_weight, distance_weight, organ_health_weight, age_weight : how to
        combine HLA match score, distance score, donor organ health, and
        donor age into a single `combined_score` column for final sorting.
        Must be non-negative; do not need to sum to 1 (they're normalized
        internally), but keeping them interpretable (e.g. summing to 1)
        is recommended. Defaults (0.35/0.25/0.25/0.15) weight HLA match
        highest, distance and organ health equally next, and age lowest
        -- age is included to prevent a donor-age blind spot (see note
        below) but deliberately weighted lower since it has a smaller,
        more gradual effect than HLA/organ health in this project's
        survival model (see Cox PH coefficients in
        Kidney_Survival_Modeling.ipynb).

    Why donor age is part of the RANKING:
    Without an explicit age factor, two donors with identical HLA match,
    distance, and organ health score could tie on combined_score despite
    one being decades older -- and the Stage 4 survival model treats
    donor age as a real, statistically significant risk factor (see Cox
    PH summary). This was discovered empirically: a candidate ranked #2
    by combined_score (age 59) had a visibly worse predicted survival
    curve than the #1 candidate (age 18) despite identical HLA/organ
    scores, purely because age wasn't part of the ranking. Adding
    donor_age_score closes that gap so Stage 1-3's ranking better
    anticipates what Stage 4 will actually predict, without replacing
    Stage 4 -- the survival model remains the authoritative outcome
    prediction; this just makes the upstream shortlist less likely to
    disagree with it for reasons the ranking had no way to see.

    Returns
    -------
    DataFrame of candidate donors, ABO-compatible only (Stage 1 is a hard
    filter), with added columns:
        distance_km, driving_duration_hours, distance_score  (Stage 2)
        hla_matched_total, hla_mismatch_total, hla_score      (Stage 3)
        organ_health_score                                    (Stage 3.5)
        age_score                                              (Stage 3.6)
        combined_score                                        (ranking)
    Sorted by combined_score descending (best candidate first). This
    table's columns (HLA mismatch total, donor/recipient age, weight,
    organ health, etc.) are exactly what Stage 4's survival model expects
    as input -- see Kidney_Survival_Modeling.ipynb.
    """
    weights = [hla_weight, distance_weight, organ_health_weight, age_weight]
    if any(w < 0 for w in weights):
        raise ValueError(
            "hla_weight, distance_weight, organ_health_weight, and age_weight must be non-negative."
        )
    if sum(weights) == 0:
        raise ValueError(
            "hla_weight, distance_weight, organ_health_weight, and age_weight cannot all be zero."
        )

    # --- Stage 1: ABO hard filter ---
    stage1 = filter_compatible_donors(
        recipient[recipient_blood_type_col], donor_pool, donor_blood_type_col
    )
    if stage1.empty:
        return stage1.assign(
            distance_km=[], driving_duration_hours=[], distance_score=[],
            hla_matched_total=[], hla_mismatch_total=[], hla_score=[],
            organ_health_score=[], age_score=[], combined_score=[],
        )

    # --- Stage 2: geographic ranking (soft penalty, nothing excluded) ---
    stage2 = rank_donors_by_distance(
        recipient[recipient_lat_col], recipient[recipient_lon_col],
        stage1,
        donor_lat_col=donor_lat_col, donor_lon_col=donor_lon_col,
        method=geo_method, half_life_hours=distance_half_life_hours,
    )

    # --- Stage 3: HLA scoring for every remaining candidate ---
    recipient_report = _build_hla_report("recipient", recipient, recipient_hla_prefix)

    hla_matched = []
    hla_mismatch = []
    hla_score = []
    for _, row in stage2.iterrows():
        donor_report = _build_hla_report(str(row.get("Donor_ID", "donor")), row, donor_hla_prefix)
        result = compute_compatibility(recipient_report, donor_report)
        hla_matched.append(result.matched_total)
        hla_mismatch.append(result.max_total - result.matched_total)
        hla_score.append(result.matched_total / result.max_total)  # 0-1, higher = better match

    stage3 = stage2.copy()
    stage3["hla_matched_total"] = hla_matched
    stage3["hla_mismatch_total"] = hla_mismatch
    stage3["hla_score"] = hla_score

    # --- Stage 3.5: organ health score ---
    if donor_organ_health_col not in stage3.columns:
        raise KeyError(
            f"donor_pool is missing the organ health column '{donor_organ_health_col}'. "
            f"Available columns: {list(stage3.columns)}. Pass donor_organ_health_col= "
            f"if your column is named differently, or set organ_health_weight=0 to "
            f"exclude organ health from ranking entirely."
        )
    organ_health_raw = stage3[donor_organ_health_col].astype(float)
    if organ_health_raw.min() < 0 or organ_health_raw.max() > 1:
        raise ValueError(
            f"'{donor_organ_health_col}' values must be in [0, 1] (0=worst, 1=healthiest); "
            f"got range [{organ_health_raw.min():.3f}, {organ_health_raw.max():.3f}]. "
            f"Rescale your organ health scores to 0-1 before calling find_ranked_candidates."
        )
    stage3["organ_health_score"] = organ_health_raw

    # --- Stage 3.6: donor age score ---
    if donor_age_col not in stage3.columns:
        raise KeyError(
            f"donor_pool is missing the donor age column '{donor_age_col}'. "
            f"Available columns: {list(stage3.columns)}. Pass donor_age_col= "
            f"if your column is named differently, or set age_weight=0 to "
            f"exclude donor age from ranking entirely."
        )
    stage3["age_score"] = stage3[donor_age_col].astype(float).apply(
        lambda a: donor_age_score(a, ideal_age=age_ideal_age, decay_rate=age_decay_rate)
    )

    # --- Combine all four scores into one ranking score (PRE-FILTER ONLY) ---
    # NOTE: as of the model-driven ranking design (see rank_shortlist_by_predicted_survival
    # below), combined_score is intentionally a cheap, transparent, rule-based
    # PRE-FILTER -- it narrows a large donor pool to a manageable shortlist.
    # It is NOT the final ranking criterion. The actual final ranking comes
    # from the trained Cox/RSF survival model in Stage 4, which learned the
    # true relative importance of these factors (and others, like donor age
    # and recipient clinical state) from data, rather than from hand-picked
    # weights. See rank_shortlist_by_predicted_survival's docstring for why
    # this split exists.
    total_weight = sum(weights)
    stage3["combined_score"] = (
        hla_weight * stage3["hla_score"]
        + distance_weight * stage3["distance_score"]
        + organ_health_weight * stage3["organ_health_score"]
        + age_weight * stage3["age_score"]
    ) / total_weight

    return stage3.sort_values("combined_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage 4 integration: model-driven final ranking
# ---------------------------------------------------------------------------

def rank_shortlist_by_predicted_survival(
    shortlist: pd.DataFrame,
    recipient: pd.Series,
    cox_model: Union[FittedCoxModel, object],
    cox_feature_means: Optional[Dict[str, float]] = None,
    horizon_years: float = 5.0,
    shortlist_size: int = 50,
    donor_age_col: str = "Donor_Age",
    donor_organ_health_col: str = "organ_health_score",
    cit_col: str = "driving_duration_hours",
    hla_mismatch_col: str = "hla_mismatch_total",
) -> pd.DataFrame:
    """
    Re-rank a Stage 1-3 shortlist (output of find_ranked_candidates) by
    PREDICTED SURVIVAL PROBABILITY at a fixed time horizon, using the
    trained Cox PH model -- not by combined_score.

    Why this exists (the model-driven ranking design):
    Stage 1-3's combined_score uses hand-picked weights (HLA/distance/organ
    health/age) to rank candidates. This is fast and fully transparent,
    but it does NOT reflect what actually drives survival -- that
    relationship was separately LEARNED by the Cox model from 8,000
    training examples (see Kidney_Survival_Modeling.ipynb). In practice
    these two rankings can disagree: e.g. a donor with one extra matched
    HLA antigen but 14 years older can out-rank a younger, slightly-
    worse-HLA donor on combined_score, while the Cox model's fitted
    hazard ratios (donor age compounds significantly over 14 years;
    one HLA antigen mismatch has a comparatively modest effect) predict
    the OPPOSITE outcome is actually safer.

    Architecture: combined_score remains a cheap, auditable PRE-FILTER --
    use it (via find_ranked_candidates) to narrow a potentially large
    donor pool down to `shortlist_size` candidates worth the cost of
    full survival-model scoring. THIS function then re-ranks that
    shortlist by what the trained model actually predicts, which is the
    final, authoritative ranking.

    Parameters
    ----------
    shortlist : output of find_ranked_candidates (already ABO-filtered,
        already has hla_mismatch_total / organ_health_score / Donor_Age /
        driving_duration_hours columns). Will be truncated to the top
        `shortlist_size` rows by combined_score before scoring, to avoid
        running the survival model against an unbounded candidate pool.
    recipient : the same recipient row passed to find_ranked_candidates --
        needs Patient_Age, Patient_BMI, Biological_Markers.
    cox_model : a FittedCoxModel (preferred) or a raw lifelines.CoxPHFitter.
        Pass a FittedCoxModel to ensure the training-set means are always
        bundled with the model and cannot be accidentally mismatched.
        If a raw CoxPHFitter is passed, cox_feature_means is required.
    cox_feature_means : required only when cox_model is a raw CoxPHFitter.
        Dict with keys 'Donor_Age' and 'Cold_Ischemia_Time_Hours' -- the
        TRAINING SET means used to center the Donor_Age_x_CIT interaction
        term. Must match training exactly or predictions will be biased.
        Ignored (and a deprecation warning raised) when cox_model is a
        FittedCoxModel, since the means are already bundled there.
    horizon_years : the fixed time point at which survival probability is
        evaluated and used for ranking. 5.0 (5-year survival) is a
        standard, clinically common benchmark in transplant literature
        and is well-defined for both strong and weak candidates (unlike
        e.g. median survival time, which can be undefined/NaN for
        candidates whose predicted curve never drops below 50% within
        the model's observed time range).

    Returns
    -------
    Copy of the (possibly truncated) shortlist with two new columns:
        predicted_survival_at_horizon  (0-1, higher = better, THE final
                                         ranking criterion)
        predicted_median_survival_years (informational only; will be
                                          float('inf') for strong candidates
                                          whose curve never crosses 0.5 --
                                          expected, not an error)
    Sorted by predicted_survival_at_horizon descending (best first).
    combined_score is preserved in the output for comparison/transparency
    -- you can directly see where the two rankings agree or disagree.
    """
    if shortlist.empty:
        return shortlist.assign(
            predicted_survival_at_horizon=[], predicted_median_survival_years=[]
        )

    # Resolve model and means -- FittedCoxModel bundles both; raw model requires explicit means.
    import warnings as _warnings
    if isinstance(cox_model, FittedCoxModel):
        if cox_feature_means is not None:
            _warnings.warn(
                "cox_feature_means is ignored when cox_model is a FittedCoxModel -- "
                "the means are already bundled in the model. Remove the separate "
                "cox_feature_means argument to suppress this warning.",
                UserWarning,
                stacklevel=2,
            )
        _means = cox_model.feature_means
        _model = cox_model
    else:
        _warnings.warn(
            "Passing a raw CoxPHFitter to rank_shortlist_by_predicted_survival is "
            "deprecated. Wrap it in a FittedCoxModel so the training-set means are "
            "bundled with the model and cannot be accidentally mismatched. See "
            "FittedCoxModel docstring for usage.",
            DeprecationWarning,
            stacklevel=2,
        )
        if cox_feature_means is None:
            raise ValueError(
                "cox_feature_means is required when cox_model is a raw CoxPHFitter. "
                "Pass a FittedCoxModel instead to avoid this requirement."
            )
        required_means = {"Donor_Age", "Cold_Ischemia_Time_Hours"}
        if not required_means.issubset(cox_feature_means.keys()):
            raise ValueError(
                f"cox_feature_means must contain keys {required_means}, got {set(cox_feature_means.keys())}"
            )
        _means = cox_feature_means
        _model = cox_model

    top = shortlist.sort_values("combined_score", ascending=False).head(shortlist_size).copy()

    donor_age_mean = _means["Donor_Age"]
    cit_mean = _means["Cold_Ischemia_Time_Hours"]

    features = pd.DataFrame({
        "Donor_Age": top[donor_age_col].astype(float),
        "Cold_Ischemia_Time_Hours": top[cit_col].astype(float),
        "HLA_Mismatch_Total": top[hla_mismatch_col].astype(float),
        "Patient_Age": float(recipient["Patient_Age"]),
        "Patient_BMI": float(recipient["Patient_BMI"]),
        "Biological_Markers": float(recipient["Biological_Markers"]),
        "Organ_HealthScore": top[donor_organ_health_col].astype(float),
    })
    features["Donor_Age_x_CIT"] = (
        (features["Donor_Age"] - donor_age_mean) * (features["Cold_Ischemia_Time_Hours"] - cit_mean)
    )

    surv_funcs = _model.predict_survival_function(features, times=[horizon_years])
    # predict_survival_function returns a DataFrame whose COLUMN LABELS are
    # derived from features.index (via lifelines' internal _get_index),
    # in features' own row order -- not necessarily 0..n-1. Using .values
    # (not column-label lookup) extracts them in that same row order,
    # which matches top's row order since features was built directly
    # from top's columns (dict construction preserves row order
    # regardless of index labels). This holds even if `top` has a
    # non-default index (e.g. after .head() on an already-sorted frame).
    survival_at_horizon = surv_funcs.iloc[0].values

    # Median survival time per candidate (informational only -- NOT used
    # for ranking, see horizon_years docstring note on why). lifelines'
    # predict_median returns float('inf') for any candidate whose curve
    # never crosses 0.5 within the model's observed time range -- this is
    # EXPECTED and common for your strongest candidates (e.g. a candidate
    # still above 50% survival at year 12, your data's max follow-up,
    # correctly reports infinite median survival rather than a fabricated
    # extrapolated guess). Do not treat inf as an error.
    median_times = _model.predict_median(features).values

    top["predicted_survival_at_horizon"] = survival_at_horizon
    top["predicted_median_survival_years"] = median_times

    return top.sort_values("predicted_survival_at_horizon", ascending=False).reset_index(drop=True)
