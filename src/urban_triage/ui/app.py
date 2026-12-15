"""Sophisticated dark-slate civic command center for Bengaluru road triage & MILP dispatch."""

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
    page_title="Bengaluru Road Triage & Dispatch Console",
    layout="wide",
)

# Architectural dark-slate styling with true CSS Grid alignment (zero emojis)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #090d16;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0d1320;
        border-right: 1px solid #1e293b;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .ops-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
        background: linear-gradient(135deg, #0e1525 0%, #111b2e 100%);
        border: 1px solid #1e293b;
        border-top: 2px solid #38bdf8;
        border-radius: 6px;
        padding: 16px 22px;
        margin-bottom: 14px;
    }
    .ops-eyebrow {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.70rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #38bdf8;
        margin-bottom: 4px;
    }
    .ops-title {
        font-size: 1.45rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .ops-sub {
        font-size: 0.84rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.10);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 999px;
        padding: 6px 14px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        color: #34d399;
        white-space: nowrap;
    }
    .pulse-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #34d399;
        box-shadow: 0 0 8px #34d399;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 12px;
        align-items: stretch;
        margin-bottom: 18px;
    }
    .kpi-tile {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        background: #0e1525;
        border: 1px solid #1e293b;
        border-top: 2px solid #334155;
        border-radius: 6px;
        padding: 13px 16px;
        min-height: 98px;
    }
    .kpi-tile.accent {
        border-top-color: #38bdf8;
    }
    .kpi-label {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.69rem;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #94a3b8;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kpi-value {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 1.55rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: #f8fafc;
        margin: 6px 0 4px 0;
        line-height: 1.1;
    }
    .kpi-foot {
        font-size: 0.76rem;
        color: #38bdf8;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .section-tag {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #64748b;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 6px;
        margin-bottom: 10px;
    }
    .crew-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
        align-items: stretch;
        margin-top: 10px;
    }
    .crew-tile {
        background: #0d1422;
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 11px 13px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .crew-name {
        font-size: 0.84rem;
        font-weight: 600;
        color: #f8fafc;
    }
    .crew-meta {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.72rem;
        color: #38bdf8;
        margin: 4px 0 8px 0;
    }
    .crew-bar-bg {
        width: 100%;
        height: 4px;
        background: #1e293b;
        border-radius: 2px;
        overflow: hidden;
        margin-bottom: 8px;
    }
    .crew-stop {
        font-size: 0.74rem;
        color: #cbd5e1;
        line-height: 1.45;
    }
    .triage-card {
        background: #0e1525;
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 12px 14px;
        margin-top: 8px;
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
def run_dynamic_dispatch(
    radius_m: float, hours_gap: float, shift_mins: int, selected_hazards: tuple[str, ...]
):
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
                radius=280,
                elevation_scale=10,
                elevation_range=[0, 320],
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
                get_radius=55,
                opacity=0.45,
                pickable=True,
            )
        )

    if show_columns and not incidents_df.empty:
        col_df = incidents_df[
            ["lon", "lat", "incident_id", "hazard_label", "severity_level", "priority_score", "report_count", "color"]
        ].copy()
        col_df["elev"] = col_df["priority_score"] * 65.0
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                data=col_df,
                get_position="[lon, lat]",
                get_elevation="elev",
                elevation_scale=1,
                radius=85,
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
                    width_scale=14,
                    width_min_pixels=3,
                    pickable=True,
                )
            )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=depot_rows,
                get_position="[lon, lat]",
                get_fill_color=[248, 250, 252],
                get_line_color="color",
                line_width_min_pixels=3,
                stroked=True,
                get_radius=200,
                pickable=True,
            )
        )

    view = pdk.ViewState(
        latitude=CITY_CENTER[0] - 0.015,
        longitude=CITY_CENTER[1] + 0.045,
        zoom=11.3,
        pitch=44,
        bearing=10,
    )
    return pdk.Deck(
        layers=layers,
        initial_view_state=view,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={
            "text": "{incident_id} {crew_name}\n{hazard_label}\nSeverity: {severity_level} | Reports: {report_count}\n{description}"
        },
    )


def _build_dispatch_gantt(routes: list, shift_mins: int) -> go.Figure:
    """Horizontal shift schedule timeline separating travel legs vs. field repair intervals."""
    fig = go.Figure()
    travel_x, travel_base, travel_y, travel_text = [], [], [], []
    repair_x, repair_base, repair_y, repair_text = [], [], [], []

    for r in reversed(routes):
        crew_short = r.crew_id
        cursor = 0.0
        for s in r.stops:
            transit = max(0.0, s.eta_minutes - cursor)
            if transit > 0.2:
                travel_base.append(cursor)
                travel_x.append(transit)
                travel_y.append(crew_short)
                travel_text.append(f"Transit to {s.incident_id}: {transit:.1f}m")
            repair_base.append(s.eta_minutes)
            repair_x.append(s.repair_minutes)
            repair_y.append(crew_short)
            repair_text.append(f"{s.incident_id} ({HAZARD_LABELS[s.hazard_type]}) · Sev {s.severity_level} · {s.repair_minutes}m")
            cursor = s.eta_minutes + s.repair_minutes

    fig.add_trace(
        go.Bar(
            name="Transit",
            x=travel_x,
            y=travel_y,
            base=travel_base,
            orientation="h",
            marker_color="#334155",
            hovertext=travel_text,
            hoverinfo="text",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Field Repair",
            x=repair_x,
            y=repair_y,
            base=repair_base,
            orientation="h",
            marker_color="#38bdf8",
            hovertext=repair_text,
            hoverinfo="text",
        )
    )
    fig.add_vline(
        x=240,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Critical SLA (240m)",
        annotation_position="top right",
        annotation_font_color="#f59e0b",
    )
    fig.add_vline(x=shift_mins, line_dash="dot", line_color="#64748b")
    fig.update_layout(
        barmode="overlay",
        height=230,
        paper_bgcolor="#0e1525",
        plot_bgcolor="#0e1525",
        font=dict(color="#cbd5e1", size=11),
        xaxis=dict(title="Shift Minutes Elapsed", range=[0, max(shift_mins + 20, 440)], gridcolor="#1e293b"),
        yaxis=dict(gridcolor="#1e293b"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=14, t=28, b=10),
    )
    return fig


def main() -> None:
    try:
        bundle, predictor, _ = load_ops_resources()
    except FileNotFoundError as exc:
        st.error(f"{exc}\nRun `python scripts/run_benchmark.py` first.")
        return

    with st.sidebar:
        st.markdown("<div class='section-tag'>OPERATIONS PARAMETERS</div>", unsafe_allow_html=True)
        selected_hazards = st.multiselect(
            "Hazard Categories",
            options=HAZARD_CLASSES,
            default=HAZARD_CLASSES,
            format_func=lambda h: HAZARD_LABELS[h],
        )
        shift_mins = st.slider("Shift Capacity (minutes)", 180, 600, 420, step=30)
        radius_m = st.slider("Spatial Dedup Radius (meters)", 60, 400, 180, step=20)
        hours_gap = st.slider("Temporal Dedup Window (hours)", 6, 96, 48, step=6)

        st.markdown("<div class='section-tag' style='margin-top:14px;'>GEOSPATIAL LAYERS</div>", unsafe_allow_html=True)
        show_columns = st.checkbox("Canonical Incidents (3D Columns)", value=True)
        show_routes = st.checkbox("MILP Ward Dispatch Routes", value=True)
        show_raw = st.checkbox("Raw Civic Reports", value=True)
        show_hex = st.checkbox("Corridor Density Hexagons", value=False)

    ann_reports, inc_df, dedup_metrics, routes, dispatch_comp = run_dynamic_dispatch(
        float(radius_m), float(hours_gap), int(shift_mins), tuple(selected_hazards)
    )

    milp_row = next(r for r in dispatch_comp if "MILP" in r["strategy"])
    fifo_row = next(r for r in dispatch_comp if "FIFO" in r["strategy"])
    sla_gain = milp_row["critical_sla_pct"] - fifo_row["critical_sla_pct"]

    # Header Bar (zero emojis)
    st.markdown(
        f"""
        <div class="ops-header">
            <div>
                <div class="ops-eyebrow">BENGALURU ROADWAYS &middot; CORRIDOR DISPATCH COMMAND</div>
                <div class="ops-title">Urban Infrastructure Multimodal Triage &amp; Routing</div>
                <div class="ops-sub">PyTorch CNN+NLP Gated Fusion &middot; Spatio-Temporal DBSCAN &middot; HiGHS MILP + 2-Opt Ward Dispatch</div>
            </div>
            <div class="status-pill">
                <span class="pulse-dot"></span>
                <span>{len(routes)} ZONAL CREWS ACTIVE</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Single CSS Grid KPI Strip -> guaranteed identical height and baseline alignment
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-tile accent">
                <div class="kpi-label">RAW CIVIC INTAKE</div>
                <div class="kpi-value">{dedup_metrics['raw_reports']}</div>
                <div class="kpi-foot">Multimodal scored</div>
            </div>
            <div class="kpi-tile accent">
                <div class="kpi-label">CANONICAL INCIDENTS</div>
                <div class="kpi-value">{dedup_metrics['deduplicated_incidents']}</div>
                <div class="kpi-foot">-{dedup_metrics['duplicate_reduction_pct']:.1f}% duplicate rolls</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-label">CRITICAL SLA MET</div>
                <div class="kpi-value">{milp_row['critical_sla_pct']:.1f}%</div>
                <div class="kpi-foot">{sla_gain:+.1f}% vs FIFO baseline</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-label">MILP DISPATCHED</div>
                <div class="kpi-value">{milp_row['incidents_resolved']}</div>
                <div class="kpi-foot">{milp_row['total_distance_km']:.1f} km total tour</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-label">FUSION MACRO-F1</div>
                <div class="kpi-value">{bundle.ablation_metrics[-1]['hazard_macro_f1']:.3f}</div>
                <div class="kpi-foot">vs {bundle.ablation_metrics[0]['hazard_macro_f1']:.3f} text-only</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Band 1: 3D Bengaluru Map (Left 60%) + Shift Gantt Schedule & Crew Grid (Right 40%)
    col_map, col_ops = st.columns([1.45, 1.0])

    with col_map:
        st.markdown("<div class='section-tag'>BENGALURU CORRIDOR TOPOLOGY &amp; 3D SEVERITY</div>", unsafe_allow_html=True)
        deck = _build_pydeck_map(
            ann_reports, inc_df, routes, show_raw, show_columns, show_routes, show_hex
        )
        st.pydeck_chart(deck)

    with col_ops:
        st.markdown("<div class='section-tag'>CREW SHIFT GANTT TIMELINE (TRANSIT VS REPAIR)</div>", unsafe_allow_html=True)
        st.plotly_chart(_build_dispatch_gantt(routes, int(shift_mins)))

        st.markdown("<div class='section-tag' style='margin-top:6px;'>ZONAL DISPATCH MANIFEST</div>", unsafe_allow_html=True)
        crew_cards_html = []
        for r in routes:
            pct_used = min(100, int(round((r.total_minutes_used / max(shift_mins, 1)) * 100)))
            stops_html = "".join(
                f"<div class='crew-stop'>{s.incident_id} &middot; {HAZARD_LABELS[s.hazard_type].split('/')[0].strip()} &middot; S{s.severity_level} &middot; {s.eta_minutes:.0f}m</div>"
                for s in r.stops[:4]
            )
            extra = f"<div class='crew-stop' style='color:#64748b;'>+{len(r.stops) - 4} queued</div>" if len(r.stops) > 4 else ""
            crew_cards_html.append(
                f"""
                <div class='crew-tile'>
                    <div>
                        <div class='crew-name'>{r.crew_id}</div>
                        <div class='crew-meta'>{len(r.stops)} stops &middot; {r.total_distance_km:.1f} km &middot; {pct_used}% shift</div>
                        <div class='crew-bar-bg'><div style='width:{pct_used}%; height:100%; background:#38bdf8;'></div></div>
                    </div>
                    <div>{stops_html}{extra}</div>
                </div>
                """
            )
        st.markdown(f"<div class='crew-grid'>{''.join(crew_cards_html)}</div>", unsafe_allow_html=True)

    st.write("")

    # Band 2: Multimodal Grad-CAM Workbench (Left) + Corridor Hazard Matrix & Ablations (Right)
    col_triage, col_matrix = st.columns([1.0, 1.15])

    with col_triage:
        st.markdown("<div class='section-tag'>MULTIMODAL INTAKE &amp; GRAD-CAM INSPECTOR</div>", unsafe_allow_html=True)
        c_z, c_r = st.columns([1.3, 1.0])
        zone_choice = c_z.selectbox(
            "Bengaluru Corridor",
            options=list(NEIGHBORHOOD_ZONES.keys()),
            format_func=lambda z: z.replace("_", " ").title(),
        )
        rain_val = c_r.slider("Monsoon Intensity", 0.0, 1.0, 0.75, step=0.05)

        photo_mode = st.radio(
            "Inspection Imagery", ["Synthesize Field Frame", "Upload Road Photo"], horizontal=True
        )
        if photo_mode == "Upload Road Photo":
            up_img = st.file_uploader("Upload PNG/JPG frame", type=["png", "jpg", "jpeg"])
            if up_img is not None:
                live_img = Image.open(up_img).convert("RGB")
            else:
                live_img = synthesize_hazard_image("water_main_leak", severity=3, rain_index=0.8, seed=99)
        else:
            p1, p2 = st.columns(2)
            p_haz = p1.selectbox("Simulated Hazard", HAZARD_CLASSES, format_func=lambda h: HAZARD_LABELS[h])
            p_sev = p2.select_slider("Severity Tier", options=[1, 2, 3], value=3)
            live_img = synthesize_hazard_image(
                p_haz,
                severity=p_sev,
                rain_index=float(rain_val),
                hour_of_day=21 if p_haz == "streetlight_outage" else 13,
                seed=42 + p_sev,
            )

        complaint_txt = st.text_area(
            "Citizen Complaint Text",
            value=f"serious civic hazard near {zone_choice.replace('_', ' ')} junction after heavy rain",
            height=64,
        )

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
        img_c1.image(live_img.resize((192, 192), Image.NEAREST), caption="Field Frame")
        img_c2.image(heatmap_img, caption="CNN Grad-CAM Activation")

        # Spatial match check
        nearest = None
        min_d = 999.0
        for row in inc_df[inc_df["hazard_type"] == info["predicted_hazard"]].itertuples(index=False):
            d_km = haversine_km(zone_spec["lat"], zone_spec["lon"], float(row.lat), float(row.lon))
            if d_km < min_d:
                min_d = d_km
                nearest = row
        dedup_note = (
            f"Merged into existing cluster {nearest.incident_id} ({min_d*1000:.0f}m)"
            if (nearest is not None and min_d <= (radius_m / 1000.0))
            else f"New canonical cluster (nearest same-hazard {min_d*1000:.0f}m away)"
        )

        st.markdown(
            f"""
            <div class='triage-card'>
                <div class='kpi-label'>FUSION OUTPUT &middot; {dedup_note}</div>
                <div style='font-size:1.02rem; font-weight:600; color:#f8fafc; margin:4px 0;'>
                    {HAZARD_LABELS[info['predicted_hazard']]} &middot; Severity {info['severity_level']}/3 ({info['severity_score']:.2f})
                </div>
                <div style='font-family:ui-monospace,monospace; font-size:0.76rem; color:#94a3b8;'>
                    Entropy: {info['uncertainty_entropy']:.3f} | Text-Only: {info['text_only_hazard']} | Vision-Only: {info['vision_only_hazard']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_matrix:
        st.markdown("<div class='section-tag'>CORRIDOR SEVERITY MATRIX &amp; ENGINEERING BENCHMARKS</div>", unsafe_allow_html=True)
        # Corridor x Hazard Risk Heatmap
        piv = (
            inc_df.pivot_table(
                index="neighborhood",
                columns="hazard_label",
                values="priority_score",
                aggfunc="sum",
                fill_value=0.0,
            )
            .round(1)
        )
        piv.index = [idx.replace("_", " ").title() for idx in piv.index]
        fig_hm = go.Figure(
            go.Heatmap(
                z=piv.values,
                x=piv.columns.tolist(),
                y=piv.index.tolist(),
                text=[[f"{v:.1f}" for v in row] for row in piv.values],
                texttemplate="%{text}",
                colorscale=[[0, "#0e1525"], [0.5, "#0284c7"], [1.0, "#f59e0b"]],
                showscale=False,
            )
        )
        fig_hm.update_layout(
            height=255,
            paper_bgcolor="#0e1525",
            plot_bgcolor="#0e1525",
            font=dict(color="#cbd5e1", size=11),
            margin=dict(l=10, r=10, t=12, b=10),
        )
        st.plotly_chart(fig_hm)

        t_ab, t_disp = st.tabs(["Modality Ablation", "MILP vs. Baseline Routing"])
        with t_ab:
            st.dataframe(pd.DataFrame(bundle.ablation_metrics), width="stretch", hide_index=True)
        with t_disp:
            st.dataframe(pd.DataFrame(dispatch_comp), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
