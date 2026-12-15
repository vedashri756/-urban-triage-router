"""End-to-end training, multimodal ablation, spatial dedup, and MILP routing benchmark."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import joblib

from urban_triage.config import ARTIFACTS_DIR, RANDOM_SEED
from urban_triage.data.generator import generate_311_dataset
from urban_triage.models.multimodal import MultimodalPredictor, train_multimodal_models
from urban_triage.routing.optimizer import optimize_dispatch
from urban_triage.spatial.dedup import deduplicate_reports


def main() -> None:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Generating multimodal 311 citizen reports & street-hazard images...")
    dataset = generate_311_dataset(n_incidents=380, seed=RANDOM_SEED)
    print(f"      Generated {len(dataset.reports_df)} citizen reports across 380 canonical events.")

    print("[2/4] Training Text-Only, Vision-Only CNN, & Multimodal Gated Fusion (PyTorch)...")
    bundle = train_multimodal_models(
        reports_df=dataset.reports_df,
        images=dataset.images,
        artifacts_dir=ARTIFACTS_DIR,
        seed=RANDOM_SEED,
    )

    print("\nMultimodal Ablation Results (Cluster-Grouped Unseen Test Incidents):")
    print("-" * 86)
    print(f"{'Modality':<44} | {'Acc':>6} | {'Macro-F1':>8} | {'Sev MAE':>7} | {'Sev Acc':>7}")
    print("-" * 86)
    for row in bundle.ablation_metrics:
        print(
            f"{row['modality']:<44} | {row['hazard_accuracy']:>6.4f} | {row['hazard_macro_f1']:>8.4f} | "
            f"{row['severity_mae']:>7.4f} | {row['severity_exact_acc']:>7.4f}"
        )
    print("-" * 86)

    print("\n[3/4] Running Spatio-Temporal DBSCAN Deduplication & Escalation Scoring...")
    predictor = MultimodalPredictor(bundle)
    annotated = predictor.predict_batch(dataset.reports_df, dataset.images)
    annotated_reports, incidents_df, dedup_metrics = deduplicate_reports(annotated)
    print(f"      Dedup summary: {dedup_metrics}")

    print("[4/4] Solving Multi-Crew Capacitated Dispatch (FIFO vs Greedy vs MILP + 2-Opt)...")
    milp_routes, dispatch_comp = optimize_dispatch(incidents_df, shift_minutes=420)
    print("-" * 86)
    print(f"{'Strategy':<30} | {'Resolved':>8} | {'Crit SLA%':>9} | {'Prio Sum':>9} | {'Dist km':>8} | {'Prio/km':>7}")
    print("-" * 86)
    for row in dispatch_comp:
        print(
            f"{row['strategy']:<30} | {row['incidents_resolved']:>8} | {row['critical_sla_pct']:>8.1f}% | "
            f"{row['total_priority_resolved']:>9.2f} | {row['total_distance_km']:>8.2f} | {row['priority_per_km']:>7.2f}"
        )
    print("-" * 86)

    # Save ready-to-serve city operations snapshot (keeping lightweight columns without repeating raw base64 bloat)
    ops_snapshot = {
        "reports_df": annotated_reports,
        "incidents_df": incidents_df,
        "dedup_metrics": dedup_metrics,
        "milp_routes": milp_routes,
        "dispatch_comparison": dispatch_comp,
    }
    joblib.dump(ops_snapshot, ARTIFACTS_DIR / "ops_snapshot.joblib")

    summary = {
        "ablation_metrics": bundle.ablation_metrics,
        "dedup_metrics": dedup_metrics,
        "dispatch_comparison": dispatch_comp,
    }
    (ARTIFACTS_DIR / "benchmarks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> artifacts saved to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
