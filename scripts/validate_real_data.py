"""Real-world validation for Project #4 on NYC 311 Citizen Logs & Real Pothole Photos.

1. Fetches 800 real citizen 311 logs from the NYC Open Data Socrata API across 4 hazard
   categories, runs Spatio-Temporal DBSCAN deduplication, and benchmarks FIFO vs. Greedy
   vs. HiGHS MILP + 2-Opt crew dispatch on real city coordinates.
2. Downloads 437 real road photographs (`taroii/pothole-detection`: pothole vs. intact road),
   trains our PyTorch `VisionOnlyNet` CNN on the train split (200 photos), and evaluates
   held-out Accuracy, Macro-F1, and ROC-AUC on unseen valid+test photos (237 photos).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import httpx
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from urban_triage.config import ARTIFACTS_DIR, RANDOM_SEED
from urban_triage.models.multimodal import VisionOnlyNet, pil_to_tensor_array
from urban_triage.routing.optimizer import optimize_dispatch
from urban_triage.spatial.dedup import deduplicate_reports

NYC_311_MAP = {
    "Street Condition": "pothole_roadway",
    "Water System": "water_main_leak",
    "Street Light Condition": "streetlight_outage",
    "Damaged Tree": "fallen_tree_obstruction",
}

NYC_DEPOTS = [
    {"crew_id": "NYC_MANHATTAN", "name": "Manhattan Midtown Depot", "lat": 40.7549, "lon": -73.9840, "color": [56, 189, 248]},
    {"crew_id": "NYC_BROOKLYN", "name": "Brooklyn Downtown Depot", "lat": 40.6928, "lon": -73.9903, "color": [245, 158, 11]},
    {"crew_id": "NYC_QUEENS", "name": "Queens Arterial Depot", "lat": 40.7282, "lon": -73.7949, "color": [52, 211, 153]},
]
NYC_CENTER = (40.7128, -74.0060)


def fetch_real_nyc_311(per_class_limit: int = 200) -> pd.DataFrame:
    """Fetch real citizen 311 logs across 4 hazard categories."""
    rows: list[dict] = []
    for raw_type, mapped in NYC_311_MAP.items():
        r = httpx.get(
            "https://data.cityofnewyork.us/resource/erm2-nwe9.json",
            params={
                "$limit": per_class_limit,
                "$where": f"complaint_type='{raw_type}' AND latitude IS NOT NULL AND descriptor IS NOT NULL",
                "$select": "unique_key,created_date,complaint_type,descriptor,location_type,borough,incident_address,latitude,longitude",
            },
            timeout=30,
        )
        r.raise_for_status()
        for item in r.json():
            # Use location_type + street address + descriptor to test noisy real civic phrasing
            desc = " ".join(
                str(item.get(k, "") or "")
                for k in ["descriptor", "location_type", "incident_address"]
            ).strip()
            rows.append(
                {
                    "report_id": str(item["unique_key"]),
                    "timestamp": pd.to_datetime(item["created_date"]),
                    "lat": float(item["latitude"]),
                    "lon": float(item["longitude"]),
                    "neighborhood": str(item.get("borough") or "NYC").lower().replace(" ", "_"),
                    "description": desc,
                    "true_hazard": mapped,
                }
            )
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


def load_real_road_photos() -> tuple[list[Image.Image], np.ndarray, list[Image.Image], np.ndarray]:
    """Download taroii/pothole-detection and load train vs. unseen valid+test real road photos."""
    root = Path(snapshot_download("taroii/pothole-detection", repo_type="dataset"))

    def _load_split(splits: list[str]) -> tuple[list[Image.Image], np.ndarray]:
        imgs: list[Image.Image] = []
        labels: list[int] = []
        for sp in splits:
            for cls_name, lbl in [("no pothole", 0), ("pothole", 1)]:
                folder = root / sp / cls_name
                if not folder.exists():
                    continue
                for img_path in sorted(folder.glob("*.jpg")):
                    with Image.open(img_path) as im:
                        imgs.append(im.convert("RGB"))
                        labels.append(lbl)
        return imgs, np.array(labels, dtype=np.int64)

    tr_imgs, tr_y = _load_split(["train"])
    ev_imgs, ev_y = _load_split(["valid", "test"])
    return tr_imgs, tr_y, ev_imgs, ev_y


def main() -> None:
    print("[1/4] Fetching real NYC 311 citizen logs across 4 hazard categories...")
    nyc_df = fetch_real_nyc_311(per_class_limit=200)
    print(f"      Fetched {len(nyc_df)} real NYC 311 reports: {nyc_df['true_hazard'].value_counts().to_dict()}")

    print("[2/4] Evaluating NLP triage, Spatio-Temporal DBSCAN & MILP Dispatch on real NYC 311...")
    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
        nyc_df["description"],
        nyc_df["true_hazard"],
        test_size=0.25,
        stratify=nyc_df["true_hazard"],
        random_state=RANDOM_SEED,
    )
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=600)
    clf = LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_SEED).fit(
        vec.fit_transform(X_tr_txt), y_tr
    )
    y_pred_te = clf.predict(vec.transform(X_te_txt))
    nyc_text_acc = round(float(accuracy_score(y_te, y_pred_te)), 4)
    nyc_text_f1 = round(float(f1_score(y_te, y_pred_te, average="macro")), 4)

    nyc_df["predicted_hazard"] = clf.predict(vec.transform(nyc_df["description"]))
    urg = nyc_df["description"].str.lower().str.contains("severe|crash|cave|flood|main|fallen|down|dead")
    nyc_df["severity_score"] = np.where(urg, 2.7, 1.8)
    nyc_df["uncertainty_entropy"] = 0.25
    nyc_df["rain_index"] = 0.4
    nyc_df["arterial_weight"] = 1.2

    _, nyc_inc, dedup_metrics = deduplicate_reports(
        nyc_df, max_radius_meters=250.0, max_hours_apart=72.0, center=NYC_CENTER
    )
    _, nyc_dispatch = optimize_dispatch(nyc_inc, shift_minutes=420, depots=NYC_DEPOTS)
    print(f"      Real NYC 311 NLP Acc={nyc_text_acc:.4f} | Dedup={dedup_metrics}")
    for row in nyc_dispatch:
        print(
            f"        - {row['strategy']:<30} | resolved={row['incidents_resolved']:>2} | "
            f"prio={row['total_priority_resolved']:>6.2f} | km={row['total_distance_km']:>6.2f}"
        )

    print("[3/4] Training PyTorch VisionOnlyNet CNN on 200 real road photos (taroii/pothole-detection)...")
    tr_imgs, tr_y, ev_imgs, ev_y = load_real_road_photos()
    torch.manual_seed(RANDOM_SEED)
    X_img_tr = torch.from_numpy(pil_to_tensor_array(tr_imgs))
    y_tr_t = torch.from_numpy(tr_y)

    loader = DataLoader(TensorDataset(X_img_tr, y_tr_t), batch_size=24, shuffle=True)
    cnn = VisionOnlyNet(n_classes=2)
    opt = torch.optim.AdamW(cnn.parameters(), lr=1.5e-3, weight_decay=5e-4)
    ce = torch.nn.CrossEntropyLoss()

    cnn.train()
    for _ in range(22):
        for bx, by in loader:
            # Random horizontal flip augmentation for real road imagery
            if torch.rand(1).item() < 0.5:
                bx = torch.flip(bx, dims=[3])
            opt.zero_grad()
            logits, _ = cnn(bx)
            loss = ce(logits, by)
            loss.backward()
            opt.step()

    print(f"[4/4] Evaluating PyTorch CNN on {len(ev_imgs)} unseen real road photos (valid+test)...")
    cnn.eval()
    X_img_ev = torch.from_numpy(pil_to_tensor_array(ev_imgs))
    with torch.no_grad():
        ev_logits, _ = cnn(X_img_ev)
        ev_probs = torch.softmax(ev_logits, dim=-1)[:, 1].numpy()
        ev_pred = (ev_probs >= 0.5).astype(int)

    vis_acc = round(float(accuracy_score(ev_y, ev_pred)), 4)
    vis_f1 = round(float(f1_score(ev_y, ev_pred, average="macro")), 4)
    vis_auc = round(float(roc_auc_score(ev_y, ev_probs)), 4)
    print(f"      Real Road Photo Pothole Detection: Acc={vis_acc:.4f} | Macro-F1={vis_f1:.4f} | ROC-AUC={vis_auc:.4f}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "real_validation_metrics.json").write_text(
        json.dumps(
            {
                "nyc_311": {
                    "reports_fetched": int(len(nyc_df)),
                    "text_accuracy": nyc_text_acc,
                    "text_macro_f1": nyc_text_f1,
                    "dedup_metrics": dedup_metrics,
                    "dispatch_comparison": nyc_dispatch,
                },
                "real_pothole_vision": {
                    "dataset": "taroii/pothole-detection",
                    "train_images": int(len(tr_imgs)),
                    "eval_images": int(len(ev_imgs)),
                    "accuracy": vis_acc,
                    "macro_f1": vis_f1,
                    "roc_auc": vis_auc,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
