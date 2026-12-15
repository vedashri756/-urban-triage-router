"""Dark Operations Command Center for Multimodal Urban 311 Triage & MILP Dispatch."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from PIL import Image

from urban_triage.config import (
    ARTIFACTS_DIR,
    CITY_CENTER,
    CREW_DEPOTS,
    HAZARD_CLASSES,
    HAZARD_COLORS_RGB,
    HAZARD_LABELS,
    NEIGHBORHOOD_ZONES,
)
from urban_triage.data.generator import base64_to_image, synthesize_hazard_image
from urban_triage.models.multimodal import MultimodalPredictor, load_multimodal_bundle
from urban_triage.routing.optimizer import optimize_dispatch
from urban_triage.spatial.dedup import deduplicate_reports, haversine_km

st.set_page_config(
    page_title="CivicOps Dispatch — Urban Multimodal Triage & Routing",
    page_icon="🛰️",
    layout="wide",
)

# Custom dark command-center styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #070b14;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0d1424;
        border-right: 1px solid #1e293b;
    }
    .ops-banner {
        background: linear-gradient(90deg, #0f172a 0%, #111c33 50%, #0f172a 100%);
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 14px 20px;
        margin-bottom: 14px;
    }
    .ops-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .ops-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .kpi-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-left: 3px solid #38bdf8;
        border-radius: 8px;
        padding: 10px 14px;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
    }
    .kpi-val {
        font-size: 1.35rem;
        font-weight: 700;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        color: #f8fafc;
    }
    .kpi-delta {
        font-size: 0.78rem;
        color: #38bdf8;
    }
    .crew-card {
        background: #0d1526;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 10px 12px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_ops_resources():
    bundle = load_multimodal_bundle(ARTIFACTS_DIR)
    predictor = MultimodalPredictor(bundle)
    snap = joblib.load(ARTIFACTS_DIR / "ops_snapshot.joblib")
    return bundle, predictor, snap


@st.cache_data(show_spinner=False)
def run_dynamic_dispatch(radius_m: float, hours_gap: float, shift_mins: int, selected_hazards: tuple[str, ...]):
    _, _, snap = load_ops_resources()
    reports_df = snap["reports_df"]
    filtered = reports_df[reports_df["predicted_hazard"].isin(selected_hazards)].copy()
    if filtered.empty:
        filtered = reports_df.copy()
    ann, inc_df, dedup_metrics = deduplicate_reports(
        filtered, max_radius_meters=radius_m, max_hours_apart=hours_gap
    )
    routes, comp = optimize_dispatch(inc_df, shift_minutes=shift_mins)
    return ann, inc_df, dedup_metrics, routes, comp


def _build_pydeck_map(
    reports_df: pd.DataFrame,
    incidents_df: pd.DataFrame,
    routes: list,
    show_raw: bool,
    show_columns: bool,
    show_routes: bool,
    show_hex: bool,
) -> pdk.Deck:
    layers = []

    if show_hex and not reports_df.empty:
        layers.append(
            pdk.Layer(
                "HexagonLayer",
                data=reports_df[["lon", "lat"]],
                get_position="[lon, lat]",
                radius=220,
                elevation_scale=8,
                elevation_range=[0, 280],
                extruded=True,
                pickable=False,
                opacity=0.32,
            )
        )

    if show_raw and not reports_df.empty:
        raw_vis = reports_df[["lon", "lat", "predicted_hazard", "description"]].copy()
        raw_vis["color"] = raw_vis["predicted_hazard"].map(lambda h: HAZARD_COLORS_RGB.get(h, [200, 200, 200]))
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=raw_vis,
                get_position="[lon, lat]",
                get_fill_color="color",
                get_radius=45,
                opacity=0.45,
                pickable=True,
            )
        )

    if show_columns and not incidents_df.empty:
        col_df = incidents_df[
            ["lon", "lat", "incident_id", "hazard_label", "severity_level", "priority_score", "report_count", "color"]
        ].copy()
        col_df["elev"] = col_df["priority_score"] * 55.0
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                data=col_df,
                get_position="[lon, lat]",
                get_elevation="elev",
                elevation_scale=1,
                radius=75,
                get_fill_color="color",
                pickable=True,
                auto_highlight=True,
            )
        )

    if show_routes:
        path_rows = []
        depot_rows = []
        for r in routes:
            depot = next(d for d in CREW_DEPOTS if d["crew_id"] == r.crew_id)
            depot_rows.append({"lon": depot["lon"], "lat": depot["lat"], "name": depot["name"], "color": r.color})
            if r.stops:
                coords = [[depot["lon"], depot["lat"]]] + [[s.lon, s.lat] for s in r.stops]
                path_rows.append(
                    {
                        "crew_name": r.crew_name,
                        "path": coords,
                        "color": r.color,
                        "stops": len(r.stops),
                        "km": r.total_distance_km,
                    }
                )
        if path_rows:
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    data=path_rows,
                    get_path="path",
                    get_color="color",
                    width_scale=12,
                    width_min_pixels=3,
                    pickable=True,
                )
            )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=depot_rows,
                get_position="[lon, lat]",
                get_fill_color=[255, 255, 255],
                get_line_color="color",
                line_width_min_pixels=3,
                stroked=True,
                get_radius=170,
                pickable=True,
            )
        )

    view = pdk.ViewState(
        latitude=CITY_CENTER[0] + 0.01,
        longitude=CITY_CENTER[1] - 0.01,
        zoom=11.6,
        pitch=45,
        bearing=-12,
    )
    return pdk.Deck(
        layers=layers,
        initial_view_state=view,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={"text": "{incident_id} {crew_name}\n{hazard_label}\nSev: {severity_level} | Reports: {report_count}\n{description}"},
    )


def main() -> None:
    try:
        bundle, predictor, snap = load_ops_resources()
    except FileNotFoundError as exc:
        st.error(f"{exc}\nRun `python scripts/run_benchmark.py` first.")
        return

    st.markdown(
        """
        <div class="ops-banner">
            <div class="ops-title">🛰️ CivicOps Dispatch — Multimodal 311 Triage & MILP Routing Console</div>
            <div class="ops-sub">
                LIVE TELEMETRY · PyTorch CNN+NLP Gated Fusion · Spatio-Temporal DBSCAN Deduplication · HiGHS MILP + 2-Opt Multi-Crew Routing
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Dispatch Controls")
        selected_hazards = st.multiselect(
            "Active Hazard Classes",
            options=HAZARD_CLASSES,
            default=HAZARD_CLASSES,
            format_func=lambda h: HAZARD_LABELS[h],
        )
        shift_mins = st.slider("Crew Shift Capacity (mins)", 180, 600, 420, step=30)
        radius_m = st.slider("Spatial Dedup Radius (meters)", 60, 400, 180, step=20)
        hours_gap = st.slider("Temporal Dedup Window (hours)", 6, 96, 48, step=6)

        st.divider()
        st.subheader("3D Map Layers")
        show_columns = st.checkbox("Deduplicated Incident Columns (3D)", value=True)
        show_routes = st.checkbox("MILP Crew Dispatch Routes", value=True)
        show_raw = st.checkbox("Raw 311 Citizen Reports", value=True)
        show_hex = st.checkbox("Spatial Density Hexagons", value=False)

    ann_reports, inc_df, dedup_metrics, routes, dispatch_comp = run_dynamic_dispatch(
        float(radius_m), float(hours_gap), int(shift_mins), tuple(selected_hazards)
    )

    milp_row = next(r for r in dispatch_comp if "MILP" in r["strategy"])
    fifo_row = next(r for r in dispatch_comp if "FIFO" in r["strategy"])
    sla_gain = milp_row["critical_sla_pct"] - fifo_row["critical_sla_pct"]

    # Top Telemetry Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Raw 311 Intake</div>"
        f"<div class='kpi-val'>{dedup_metrics['raw_reports']}</div>"
        f"<div class='kpi-delta'>Multimodal scored</div></div>",
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Canonical Incidents</div>"
        f"<div class='kpi-val'>{dedup_metrics['deduplicated_incidents']}</div>"
        f"<div class='kpi-delta'>-{dedup_metrics['duplicate_reduction_pct']:.1f}% duplicate rolls</div></div>",
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Critical SLA Met</div>"
        f"<div class='kpi-val'>{milp_row['critical_sla_pct']:.1f}%</div>"
        f"<div class='kpi-delta'>{sla_gain:+.1f}% vs FIFO baseline</div></div>",
        unsafe_allow_html=True,
    )
    k4.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>MILP Dispatched</div>"
        f"<div class='kpi-val'>{milp_row['incidents_resolved']}</div>"
        f"<div class='kpi-delta'>{milp_row['total_distance_km']:.1f} km total tour</div></div>",
        unsafe_allow_html=True,
    )
    k5.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Fusion Macro-F1</div>"
        f"<div class='kpi-val'>{bundle.ablation_metrics[-1]['hazard_macro_f1']:.3f}</div>"
        f"<div class='kpi-delta'>vs {bundle.ablation_metrics[0]['hazard_macro_f1']:.3f} text-only</div></div>",
        unsafe_allow_html=True,
    )

    st.write("")

    # Asymmetric Command Center Split: Left = 3D Geospatial Map + Crew Manifests | Right = Live Multimodal Lab
    col_map, col_lab = st.columns([1.45, 1.0])

    with col_map:
        st.subheader("3D Geospatial Incident & Dispatch Map")
        deck = _build_pydeck_map(
            ann_reports, inc_df, routes, show_raw, show_columns, show_routes, show_hex
        )
        st.pydeck_chart(deck)

        st.subheader("Field Crew Dispatch Manifests (MILP + 2-Opt)")
        c_cols = st.columns(len(routes))
        for idx, r in enumerate(routes):
            stop_lines = "".join(
                f"<div style='font-size:0.78rem; color:#cbd5e1;'>• <b>{s.incident_id}</b> ({s.hazard_type.split('_')[0]}) · Sev {s.severity_level} · ETA {s.eta_minutes:.0f}m</div>"
                for s in r.stops[:5]
            )
            more_txt = f"<div style='font-size:0.75rem; color:#64748b;'>+{len(r.stops) - 5} more stops</div>" if len(r.stops) > 5 else ""
            c_cols[idx].markdown(
                f"""
                <div class='crew-card'>
                    <div style='font-weight:700; color:#f8fafc;'>{r.crew_name}</div>
                    <div style='font-size:0.78rem; color:#38bdf8; margin-bottom:6px;'>
                        {len(r.stops)} stops · {r.total_distance_km:.1f} km · {r.total_minutes_used}/{shift_mins} min
                    </div>
                    {stop_lines}{more_txt}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_lab:
        st.subheader("Live Multimodal Intake & Grad-CAM Inspector")
        zone_choice = st.selectbox(
            "Incident Neighborhood",
            options=list(NEIGHBORHOOD_ZONES.keys()),
            format_func=lambda z: z.replace("_", " ").title(),
        )
        photo_mode = st.radio("Street Inspection Photo", ["Synthesize Field Photo", "Upload Street Image"], horizontal=True)
        if photo_mode == "Upload Street Image":
            up_img = st.file_uploader("Upload PNG/JPG street hazard photo", type=["png", "jpg", "jpeg"])
            if up_img is not None:
                live_img = Image.open(up_img).convert("RGB")
            else:
                live_img = synthesize_hazard_image("water_main_leak", severity=3, rain_index=0.8, seed=99)
        else:
            p_haz = st.selectbox("Synthetic Photo Type", HAZARD_CLASSES, format_func=lambda h: HAZARD_LABELS[h])
            p_sev = st.select_slider("True Photo Severity", options=[1, 2, 3], value=3)
            live_img = synthesize_hazard_image(p_haz, severity=p_sev, rain_index=0.75, hour_of_day=21 if p_haz == "streetlight_outage" else 13, seed=42 + p_sev)

        complaint_txt = st.text_area(
            "Citizen 311 Description (try vague text to test multimodal fusion!)",
            value=f"bad street hazard near {zone_choice.replace('_', ' ')} crossing after heavy rain",
            height=70,
        )
        rain_val = st.slider("Storm / Rain Intensity", 0.0, 1.0, 0.70, step=0.05)

        zone_spec = NEIGHBORHOOD_ZONES[zone_choice]
        info, heatmap_b64 = predictor.compute_gradcam_overlay_b64(
            img=live_img,
            description=complaint_txt,
            rain_index=float(rain_val),
            hour_of_day=14,
            arterial_weight=float(zone_spec["arterial_weight"]),
        )
        heatmap_img = base64_to_image(heatmap_b64)

        img_c1, img_c2 = st.columns(2)
        img_c1.image(live_img.resize((192, 192), Image.NEAREST), caption="Input Inspection Photo")
        img_c2.image(heatmap_img, caption="CNN Grad-CAM Saliency")

        st.markdown(
            f"**Fused Prediction:** `{HAZARD_LABELS[info['predicted_hazard']]}` · "
            f"**Severity:** `{info['severity_level']}/3` (`{info['severity_score']:.2f}`) · "
            f"**Entropy:** `{info['uncertainty_entropy']:.3f}`"
        )
        st.caption(
            f"Text-Only guessed: `{info['text_only_hazard']}` | Vision-Only CNN guessed: `{info['vision_only_hazard']}`"
        )

        # Check spatial duplicate merge against current incidents
        nearest = None
        min_d = 999.0
        for row in inc_df[inc_df["hazard_type"] == info["predicted_hazard"]].itertuples(index=False):
            d_km = haversine_km(zone_spec["lat"], zone_spec["lon"], float(row.lat), float(row.lon))
            if d_km < min_d:
                min_d = d_km
                nearest = row
        if nearest is not None and min_d <= (radius_m / 1000.0):
            st.warning(f"Spatial Match: Merged into existing cluster **{nearest.incident_id}** ({min_d*1000:.0f}m away).")
        else:
            st.info(f"New Canonical Incident (nearest same-hazard cluster is {min_d*1000:.0f}m away).")

    st.divider()
    b_left, b_right = st.columns(2)
    with b_left:
        st.subheader("Modality Ablation (Cluster-Grouped Unseen Incidents)")
        ab_df = pd.DataFrame(bundle.ablation_metrics)
        fig_ab = go.Figure()
        fig_ab.add_trace(go.Bar(name="Hazard Macro-F1", x=ab_df["modality"], y=ab_df["hazard_macro_f1"], marker_color="#38bdf8"))
        fig_ab.add_trace(go.Bar(name="Severity Exact Acc", x=ab_df["modality"], y=ab_df["severity_exact_acc"], marker_color="#f59e0b"))
        fig_ab.update_layout(
            barmode="group",
            height=300,
            paper_bgcolor="#070b14",
            plot_bgcolor="#0f172a",
            font=dict(color="#e2e8f0"),
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_ab)
        st.dataframe(ab_df, width="stretch", hide_index=True)

    with b_right:
        st.subheader("Dispatch Strategy Comparison (FIFO vs. Greedy vs. MILP)")
        dc_df = pd.DataFrame(dispatch_comp)
        fig_dc = go.Figure()
        fig_dc.add_trace(go.Bar(name="Critical SLA %", x=dc_df["strategy"], y=dc_df["critical_sla_pct"], marker_color="#22c55e"))
        fig_dc.add_trace(go.Bar(name="Total Priority Resolved", x=dc_df["strategy"], y=dc_df["total_priority_resolved"], marker_color="#a855f7"))
        fig_dc.update_layout(
            barmode="group",
            height=300,
            paper_bgcolor="#070b14",
            plot_bgcolor="#0f172a",
            font=dict(color="#e2e8f0"),
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_dc)
        st.dataframe(dc_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
