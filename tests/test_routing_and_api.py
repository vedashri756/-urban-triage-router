"""Tests for MILP + 2-opt dispatch optimization and FastAPI service contracts."""

from __future__ import annotations

from fastapi.testclient import TestClient

from urban_triage.api.main import app
from urban_triage.data.generator import generate_311_dataset
from urban_triage.models.multimodal import MultimodalPredictor, load_multimodal_bundle
from urban_triage.routing.optimizer import optimize_dispatch
from urban_triage.spatial.dedup import deduplicate_reports


def test_milp_outperforms_fifo_and_respects_shift_capacity() -> None:
    bundle = load_multimodal_bundle()
    predictor = MultimodalPredictor(bundle)
    ds = generate_311_dataset(n_incidents=120, seed=55)
    annotated = predictor.predict_batch(ds.reports_df, ds.images)
    _, inc_df, _ = deduplicate_reports(annotated)

    shift_mins = 360
    routes, comp = optimize_dispatch(inc_df, shift_minutes=shift_mins)

    for r in routes:
        assert r.total_minutes_used <= shift_mins

    by_strat = {c["strategy"]: c for c in comp}
    fifo = by_strat["FIFO (Arrival Order)"]
    milp = by_strat["MILP Optimal + 2-Opt Routing"]
    assert milp["total_priority_resolved"] > fifo["total_priority_resolved"]
    assert milp["priority_per_km"] > fifo["priority_per_km"]


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "Bengaluru Road Intelligence" in r_ui.text

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    assert "silk_board_junction" in r_meta.json()["corridors"]

    r_syn = client.post("/api/synthesize", json={"hazard": "pothole_roadway", "severity": 3})
    assert r_syn.status_code == 200
    assert len(r_syn.json()["image_b64"]) > 100

    r_h = client.get("/health")
    assert r_h.status_code == 200
    assert r_h.json()["model_loaded"] is True

    r_t = client.post(
        "/triage",
        json={
            "report_id": "test_01",
            "description": "major stormwater break flooding outer ring road junction urgent",
            "lat": 12.9279,
            "lon": 77.6762,
            "rain_index": 0.8,
            "hour_of_day": 15,
            "arterial_weight": 1.45,
        },
    )
    assert r_t.status_code == 200
    body = r_t.json()
    assert 1 <= body["severity_level"] <= 3
    assert body["heatmap_b64"] is not None

    r_d = client.post(
        "/dispatch",
        json={"shift_minutes": 420, "max_radius_meters": 180.0, "max_hours_apart": 48.0},
    )
    assert r_d.status_code == 200
    d_body = r_d.json()
    assert len(d_body["routes"]) == 3
    assert len(d_body["strategy_comparison"]) == 3
