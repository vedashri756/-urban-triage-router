"""FastAPI service + enterprise web command center for Bengaluru road triage & MILP dispatch."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from urban_triage.config import (
    ARTIFACTS_DIR,
    CITY_CENTER,
    CREW_DEPOTS,
    HAZARD_CLASSES,
    HAZARD_LABELS,
    NEIGHBORHOOD_ZONES,
)
from urban_triage.data.generator import base64_to_image, image_to_base64, synthesize_hazard_image
from urban_triage.data.schema import (
    DispatchRequest,
    DispatchResponse,
    TriagePredictionResponse,
    TriageReportRequest,
)
from urban_triage.models.multimodal import MultimodalPredictor, load_multimodal_bundle
from urban_triage.routing.optimizer import optimize_dispatch
from urban_triage.spatial.dedup import deduplicate_reports, haversine_km

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Urban Infrastructure Multimodal Triage & Dispatch API",
    version="0.1.0",
    description=(
        "Multimodal PyTorch (CNN + NLP) citizen 311 triage, spatio-temporal DBSCAN "
        "deduplication, and HiGHS MILP multi-crew dispatch optimization for Bengaluru roadways."
    ),
)


class SynthesizeImageRequest(BaseModel):
    hazard: str = "water_main_leak"
    severity: int = Field(default=3, ge=1, le=3)
    rain_index: float = Field(default=0.75, ge=0.0, le=1.0)
    seed: int = 42


@lru_cache(maxsize=1)
def get_predictor() -> MultimodalPredictor:
    bundle = load_multimodal_bundle(ARTIFACTS_DIR)
    return MultimodalPredictor(bundle)


@lru_cache(maxsize=1)
def get_ops_snapshot() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "ops_snapshot.joblib"
    if not path.exists():
        raise FileNotFoundError("Ops snapshot not found. Run scripts/run_benchmark.py first.")
    return joblib.load(path)


@app.get("/", response_class=HTMLResponse)
def serve_web_app() -> HTMLResponse:
    """Serve the enterprise web console."""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        get_predictor()
        loaded = True
    except FileNotFoundError:
        loaded = False
    return {
        "status": "ok" if loaded else "missing_artifacts",
        "model_loaded": loaded,
        "snapshot_ready": (ARTIFACTS_DIR / "ops_snapshot.joblib").exists(),
    }


@app.get("/benchmarks")
def benchmarks() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "benchmarks.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="Benchmarks not found. Run scripts/run_benchmark.py.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    """Return Bengaluru corridor metadata, depots, hazard classes, and benchmarks."""
    bundle = get_predictor().bundle
    snap = get_ops_snapshot()
    return {
        "city_center": CITY_CENTER,
        "corridors": NEIGHBORHOOD_ZONES,
        "depots": CREW_DEPOTS,
        "hazard_classes": HAZARD_CLASSES,
        "hazard_labels": HAZARD_LABELS,
        "ablation_metrics": bundle.ablation_metrics,
        "raw_reports": snap["reports_df"][["lat", "lon", "predicted_hazard", "neighborhood", "severity_level"]].to_dict(orient="records"),
    }


@app.post("/api/synthesize")
def synthesize_sample_image(req: SynthesizeImageRequest) -> dict[str, str]:
    """Generate a synthetic field inspection frame as base64 PNG."""
    if req.hazard not in HAZARD_CLASSES:
        raise HTTPException(status_code=422, detail=f"Invalid hazard: {req.hazard}")
    hour = 21 if req.hazard == "streetlight_outage" else 13
    img = synthesize_hazard_image(
        hazard=req.hazard,
        severity=req.severity,
        rain_index=req.rain_index,
        hour_of_day=hour,
        seed=req.seed + req.severity,
    )
    return {"image_b64": image_to_base64(img)}


@app.post("/triage", response_model=TriagePredictionResponse)
def triage_report(req: TriageReportRequest) -> TriagePredictionResponse:
    """Classify hazard & severity via multimodal fusion + Grad-CAM + spatial duplicate check."""
    try:
        predictor = get_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if req.image_b64:
        img = base64_to_image(req.image_b64)
    else:
        img = synthesize_hazard_image(
            "pothole_roadway", severity=2, rain_index=req.rain_index, hour_of_day=req.hour_of_day, seed=7
        )

    info, heatmap_b64 = predictor.compute_gradcam_overlay_b64(
        img=img,
        description=req.description,
        rain_index=req.rain_index,
        hour_of_day=req.hour_of_day,
        arterial_weight=req.arterial_weight,
    )

    matched_id: str | None = None
    is_dup = False
    try:
        snap = get_ops_snapshot()
        inc_df = snap["incidents_df"]
        same_haz = inc_df[inc_df["hazard_type"] == info["predicted_hazard"]]
        for row in same_haz.itertuples(index=False):
            if haversine_km(req.lat, req.lon, float(row.lat), float(row.lon)) <= 0.18:
                matched_id = str(row.incident_id)
                is_dup = True
                break
    except FileNotFoundError:
        pass

    sev_score = info["severity_score"]
    priority = (sev_score ** 1.4) * req.arterial_weight * (1.0 + 0.30 * req.rain_index)

    return TriagePredictionResponse(
        report_id=req.report_id,
        predicted_hazard=info["predicted_hazard"],
        predicted_hazard_label=HAZARD_LABELS.get(info["predicted_hazard"], info["predicted_hazard"]),
        hazard_probabilities=info["hazard_probabilities"],
        text_only_hazard=info["text_only_hazard"],
        vision_only_hazard=info["vision_only_hazard"],
        severity_score=sev_score,
        severity_level=info["severity_level"],
        uncertainty_entropy=info["uncertainty_entropy"],
        escalation_priority_score=round(float(priority), 3),
        matched_cluster_id=matched_id,
        is_duplicate_report=is_dup,
        heatmap_b64=heatmap_b64,
    )


@app.post("/dispatch", response_model=DispatchResponse)
def run_dispatch(req: DispatchRequest) -> DispatchResponse:
    """Re-run spatio-temporal deduplication and MILP multi-crew routing."""
    try:
        snap = get_ops_snapshot()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    reports_df = snap["reports_df"]
    _, incidents_df, dedup_metrics = deduplicate_reports(
        reports_df,
        max_radius_meters=req.max_radius_meters,
        max_hours_apart=req.max_hours_apart,
    )
    routes, comp = optimize_dispatch(incidents_df, shift_minutes=req.shift_minutes)

    return DispatchResponse(
        raw_report_count=dedup_metrics["raw_reports"],
        deduplicated_incident_count=dedup_metrics["deduplicated_incidents"],
        duplicate_reduction_pct=dedup_metrics["duplicate_reduction_pct"],
        routes=routes,
        strategy_comparison=comp,
        incidents=incidents_df.to_dict(orient="records"),
    )
