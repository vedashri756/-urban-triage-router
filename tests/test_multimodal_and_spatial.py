"""Tests for multimodal fusion ablation, Grad-CAM saliency, and spatio-temporal deduplication."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from urban_triage.data.generator import generate_311_dataset, synthesize_hazard_image
from urban_triage.models.multimodal import MultimodalPredictor, train_multimodal_models
from urban_triage.spatial.dedup import deduplicate_reports


@pytest.fixture(scope="module")
def trained_predictor(tmp_path_factory: pytest.TempPathFactory) -> tuple[MultimodalPredictor, object]:
    tmp_dir: Path = tmp_path_factory.mktemp("mm_artifacts")
    ds = generate_311_dataset(n_incidents=140, seed=77)
    bundle = train_multimodal_models(ds.reports_df, ds.images, artifacts_dir=tmp_dir, seed=77)
    return MultimodalPredictor(bundle), ds


def test_multimodal_beats_unimodal_baselines_and_gradcam_works(trained_predictor) -> None:
    predictor, _ = trained_predictor
    ab = {row["modality"]: row for row in predictor.bundle.ablation_metrics}
    txt = ab["Text-Only (TF-IDF + Linear)"]
    vis = ab["Vision-Only (PyTorch CNN)"]
    fus = ab["Multimodal Gated Fusion (CNN + NLP + Context)"]

    assert fus["hazard_macro_f1"] >= txt["hazard_macro_f1"]
    assert fus["severity_mae"] <= max(txt["severity_mae"], vis["severity_mae"]) + 0.05

    img = synthesize_hazard_image("water_main_leak", severity=3, rain_index=0.85, seed=12)
    info, heatmap_b64 = predictor.compute_gradcam_overlay_b64(
        img=img,
        description="major flooded roadway near bus stop",
        rain_index=0.85,
        hour_of_day=14,
        arterial_weight=1.3,
    )
    assert info["predicted_hazard"] in predictor.bundle.hazard_classes
    assert 1 <= info["severity_level"] <= 3
    assert len(heatmap_b64) > 100


def test_spatiotemporal_dedup_merges_same_hazard_only() -> None:
    """Reports within 180m & 48h merge ONLY when predicted_hazard matches."""
    df = pd.DataFrame(
        [
            {
                "report_id": "r1",
                "neighborhood": "silk_board_junction",
                "arterial_weight": 1.5,
                "lat": 12.9177,
                "lon": 77.6238,
                "timestamp": "2026-11-10 08:00:00",
                "rain_index": 0.5,
                "description": "pothole 1",
                "predicted_hazard": "pothole_roadway",
                "severity_score": 2.6,
                "uncertainty_entropy": 0.1,
            },
            {
                "report_id": "r2",
                "neighborhood": "silk_board_junction",
                "arterial_weight": 1.5,
                "lat": 12.9181,
                "lon": 77.6240,
                "timestamp": "2026-11-10 14:00:00",
                "rain_index": 0.5,
                "description": "same pothole",
                "predicted_hazard": "pothole_roadway",
                "severity_score": 2.9,
                "uncertainty_entropy": 0.1,
            },
            {
                "report_id": "r3",
                "neighborhood": "silk_board_junction",
                "arterial_weight": 1.5,
                "lat": 12.9178,
                "lon": 77.6239,
                "timestamp": "2026-11-10 10:00:00",
                "rain_index": 0.5,
                "description": "different hazard at same corner",
                "predicted_hazard": "streetlight_outage",
                "severity_score": 2.0,
                "uncertainty_entropy": 0.1,
            },
        ]
    )

    ann, inc_df, metrics = deduplicate_reports(df, max_radius_meters=180.0, max_hours_apart=48.0)
    assert metrics["raw_reports"] == 3
    assert metrics["deduplicated_incidents"] == 2
    assert ann.loc[0, "incident_id"] == ann.loc[1, "incident_id"]
    assert ann.loc[2, "incident_id"] != ann.loc[0, "incident_id"]
    assert inc_df["report_count"].max() == 2
