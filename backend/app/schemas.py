from typing import List, Optional, Tuple
from pydantic import BaseModel, Field


class HLATyping(BaseModel):
    A: Tuple[str, str] = Field(..., examples=[("02:01", "03:01")])
    B: Tuple[str, str] = Field(..., examples=[("07:01", "08:01")])
    DR: Tuple[str, str] = Field(..., examples=[("01:01", "04:01")])


class RecipientIn(BaseModel):
    blood_type: str = Field(..., examples=["O"])
    age: float
    bmi: float
    biological_markers: float = Field(..., description="Composite clinical severity score, 0-10")
    latitude: float
    longitude: float
    hla: HLATyping


class MatchWeights(BaseModel):
    hla: float = 0.35
    distance: float = 0.25
    organ_health: float = 0.25
    age: float = 0.15


class MatchRequest(BaseModel):
    recipient: RecipientIn
    weights: MatchWeights = MatchWeights()
    distance_half_life_hours: float = 1.5
    shortlist_size: int = Field(30, ge=1, le=200, description="How many top combined_score candidates get scored by the Cox model")
    top_n: int = Field(5, ge=1, le=20, description="How many top-ranked donors to return full survival curves for")
    horizon_years: float = 5.0
    curve_max_years: float = 12.0
    curve_points: int = 49


class CandidateOut(BaseModel):
    donor_id: str
    blood_type: str
    age: float
    city: str
    distance_km: float
    driving_duration_hours: float
    hla_matched_total: int
    hla_mismatch_total: int
    organ_health_score: float
    combined_score: float
    predicted_survival_at_horizon: Optional[float] = None
    predicted_median_survival_years: Optional[float] = None


class SurvivalCurveOut(BaseModel):
    donor_id: str
    time_years: List[float]
    survival: List[float]


class MatchResponse(BaseModel):
    n_abo_compatible: int
    n_total_donor_pool: int
    candidates: List[CandidateOut]
    top_curves: List[SurvivalCurveOut]
