"""Spatio-temporal DBSCAN clustering to deduplicate citizen 311 reports into canonical incidents."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score

from urban_triage.config import CITY_CENTER, HAZARD_COLORS_RGB, HAZARD_LABELS, REPAIR_DURATION_MINS


def latlon_to_xy_km(
    lat: np.ndarray,
    lon: np.ndarray,
    center: tuple[float, float] = CITY_CENTER,
) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 lat/lon to local planar kilometers centered on `center`."""
    lat0, lon0 = center
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * np.cos(np.radians(lat0))
    y_km = (lat - lat0) * km_per_deg_lat
    x_km = (lon - lon0) * km_per_deg_lon
    return x_km, y_km


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two coordinates."""
    r = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    )
    return float(2.0 * r * np.arcsin(np.sqrt(min(1.0, a))))


def deduplicate_reports(
    reports_df: pd.DataFrame,
    max_radius_meters: float = 180.0,
    max_hours_apart: float = 48.0,
    center: tuple[float, float] = CITY_CENTER,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Cluster nearby same-hazard reports in space+time into canonical field incidents.

    Returns:
        annotated_reports: input reports with assigned `incident_id`
        incidents_df: deduplicated canonical incidents with escalation priority scores
        dedup_metrics: compression ratio & ground-truth clustering quality (if available)
    """
    df = reports_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    t0 = df["timestamp"].min()
    hours = (df["timestamp"] - t0).dt.total_seconds().to_numpy() / 3600.0

    eps_km = max_radius_meters / 1000.0
    x_km, y_km = latlon_to_xy_km(
        df["lat"].to_numpy(dtype=float), df["lon"].to_numpy(dtype=float), center=center
    )
    # Scale time so `max_hours_apart` corresponds to `eps_km`
    t_scaled = (hours / max(max_hours_apart, 1e-3)) * eps_km

    cluster_ids: list[str] = [""] * len(df)
    cluster_counter = 0

    for hazard, grp in df.groupby("predicted_hazard", sort=False):
        idx = grp.index.to_numpy()
        coords = np.column_stack([x_km[idx], y_km[idx], t_scaled[idx]])
        labels = DBSCAN(eps=eps_km, min_samples=1).fit_predict(coords)
        for local_lbl in np.unique(labels):
            cid = f"INC_{cluster_counter:04d}"
            cluster_counter += 1
            for row_i in idx[labels == local_lbl]:
                cluster_ids[int(row_i)] = cid

    df["incident_id"] = cluster_ids

    # Aggregate clusters into canonical field incidents
    latest_ts = df["timestamp"].max()
    incident_rows: list[dict] = []
    for inc_id, grp in df.groupby("incident_id", sort=False):
        hazard = str(grp["predicted_hazard"].mode().iloc[0])
        sev_score = float(grp["severity_score"].max() * 0.65 + grp["severity_score"].mean() * 0.35)
        sev_level = int(np.clip(round(sev_score), 1, 3))
        report_count = int(len(grp))
        rain = float(grp["rain_index"].max())
        arterial = float(grp["arterial_weight"].max())
        age_hours = float((latest_ts - grp["timestamp"].min()).total_seconds() / 3600.0)

        # Escalation risk formula combining severity, storm intensity, arterial traffic, & citizen consensus
        priority_score = (
            (sev_score ** 1.4)
            * arterial
            * (1.0 + 0.30 * rain)
            * (1.0 + 0.20 * np.log1p(report_count))
            * (1.0 + 0.004 * min(age_hours, 72.0))
        )

        incident_rows.append(
            {
                "incident_id": inc_id,
                "hazard_type": hazard,
                "hazard_label": HAZARD_LABELS.get(hazard, hazard),
                "color": HAZARD_COLORS_RGB.get(hazard, [200, 200, 200]),
                "lat": round(float(grp["lat"].mean()), 6),
                "lon": round(float(grp["lon"].mean()), 6),
                "neighborhood": str(grp["neighborhood"].mode().iloc[0]),
                "report_count": report_count,
                "severity_score": round(sev_score, 3),
                "severity_level": sev_level,
                "uncertainty_entropy": round(float(grp["uncertainty_entropy"].mean()), 4),
                "rain_index": round(rain, 3),
                "arterial_weight": round(arterial, 2),
                "age_hours": round(age_hours, 1),
                "repair_minutes": REPAIR_DURATION_MINS.get(hazard, 60),
                "priority_score": round(float(priority_score), 3),
                "sample_description": str(grp["description"].iloc[0]),
            }
        )

    incidents_df = (
        pd.DataFrame(incident_rows)
        .sort_values("priority_score", ascending=False)
        .reset_index(drop=True)
    )

    n_raw = len(df)
    n_inc = len(incidents_df)
    metrics = {
        "raw_reports": n_raw,
        "deduplicated_incidents": n_inc,
        "duplicate_reduction_pct": round((1.0 - n_inc / max(n_raw, 1)) * 100.0, 2),
    }
    if "true_cluster_id" in df.columns:
        ari = adjusted_rand_score(df["true_cluster_id"], df["incident_id"])
        metrics["cluster_ari"] = round(float(ari), 4)

    return df, incidents_df, metrics
