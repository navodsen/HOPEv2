from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import MatchRequest, MatchResponse
from app.state import state
from app.matching_service import run_match

app = FastAPI(
    title="Renal Match API",
    description="Donor ranking and predicted graft survival for a single recipient.",
    version="1.0.0",
)

# Wide open for local dev. Lock this down to your real frontend origin(s) in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _load_state():
    state.load()


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "donor_pool_size": len(state.donor_pool),
        "cox_model_loaded": state.cox_model_loaded,
    }


@app.get("/api/meta")
def meta():
    """Hub cities + blood types, for populating frontend dropdowns."""
    cities = (
        state.donor_pool[["city", "latitude", "longitude"]]
        .drop_duplicates(subset="city")
        .groupby("city")
        .first()
        .reset_index()
    )
    return {
        "blood_types": ["O", "A", "B", "AB"],
        "cities": [
            {"name": row["city"], "latitude": row["latitude"], "longitude": row["longitude"]}
            for _, row in cities.iterrows()
        ],
    }


@app.post("/api/match", response_model=MatchResponse)
def match(req: MatchRequest):
    if state.donor_pool.empty:
        raise HTTPException(status_code=503, detail="Donor pool is empty.")
    return run_match(req)
