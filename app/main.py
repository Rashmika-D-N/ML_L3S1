"""FastAPI web application for Sri Lanka UGC Z-Score Cutoff Prediction."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.predictor import UGCZScorePredictor
from app.recommendations import RecommendationRequest, recommend_degrees, recommendation_options

STATIC_DIR = Path(__file__).parent / "static"
predictor: Optional[UGCZScorePredictor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = UGCZScorePredictor()
    yield


app = FastAPI(
    title="Sri Lanka UGC University Z-Score Cutoff Predictor",
    description=(
        "Predicts next-year Sri Lankan state university minimum Z-score cutoffs "
        "and evaluates A/L student course eligibility using a Stacking Ensemble "
        "(LightGBM + XGBoost + CatBoost) trained on official UGC multi-year data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class CutoffRequest(BaseModel):
    district: str = Field(..., examples=["COLOMBO"])
    course_name: str = Field(..., examples=["COMPUTER SCIENCE"])
    university: str = Field(..., examples=["University of Colombo School of Computing"])


class EligibilityRequest(BaseModel):
    district: str = Field(..., examples=["COLOMBO"])
    student_zscore: float = Field(..., ge=-3.0, le=4.0, examples=[1.75])
    al_stream: Optional[str] = Field(default="ALL", examples=["Physical Science / Common"])
    university: Optional[str] = Field(default="ALL", examples=["ALL"])
    include_aptitude: bool = Field(default=True)


@app.get("/", include_in_schema=False)
def serve_home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": predictor is not None}


@app.get("/api/metadata")
def get_metadata():
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    metadata = predictor.get_metadata()
    metadata["recommendation_options"] = recommendation_options(metadata)
    return metadata


@app.get("/api/model-stats")
def get_model_stats():
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return predictor.comparison


@app.post("/api/predict")
def predict_cutoff(req: CutoffRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    try:
        return predictor.predict_cutoff(req.district, req.course_name, req.university)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/eligible")
def find_eligible(req: EligibilityRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    try:
        return predictor.find_eligible_courses(
            district=req.district,
            student_zscore=req.student_zscore,
            al_stream=req.al_stream,
            university=req.university,
            include_aptitude=req.include_aptitude,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/recommendations")
def find_degrees(req: RecommendationRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    try:
        return recommend_degrees(predictor, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
