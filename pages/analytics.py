"""AI Predictive Analytics & Explainability page."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import SENSOR_KEYS, SENSOR_META, THEME_COLORS
from core.database import (
    get_asset_baselines,
    get_equipment,
    get_latest_reading,
    get_recent_predictions,
    get_recent_readings,
    list_equipment,
)
from core.ml_models import evaluate_reading
from core.ui import (
    advance_simulator_if_due,
    get_cached_model_metrics,
    get_cached_models,
    render_sensor_cards_grid,
    render_shell_header,
    risk_badge_html,
)

render_shell_header("Predictive Analytics & Model Explainability", "BharatShild / ANALYTICS")

all_eq = list_equipment()
eq_name_map = {a["id"]: a["name"] for a in all_eq}
asset_ids = list(eq_name_map.keys())
default_idx = (
    asset_ids.index(st.session_state["selected_asset_id"])
    if st.session_state.get("selected_asset_id") in asset_ids
    else 0
)

chosen_asset = st.selectbox(
    "Analyze Equipment Asset",
    options=asset_ids,
    index=default_idx,
    format_func=lambda aid: f"{aid} — {eq_name_map.get(aid, aid)}",
    key="analytics_asset_select",
)
st.session_state["selected_asset_id"] = chosen_asset

model_meta = get_cached_model_metrics()


@st.fragment(run_every=3.0)
def render_live_analytics() -> None:
    advance_simulator_if_due()
    asset_id = st.session_state.get("selected_asset_id", "GEN-001")
    asset = get_equipment(asset_id)
    latest_reading = get_latest_reading(asset_id)
    readings_hist = get_recent_readings(asset_id=asset_id, limit=40)
    predictions = get_recent_predictions(asset_id=asset_id, limit=40)
    anomaly_bundle, failure_bundle = get_cached_models()

    if asset is None or latest_reading is None:
        st.info("Waiting for initial simulated telemetry...")
        return

    recent_risks = [float(p["failure_probability"]) for p in reversed(predictions)]
    eval_res = evaluate_reading(
        asset_id=asset_id,
        reading=latest_reading,
        anomaly_bundle=anomaly_bundle,
        failure_bundle=failure_bundle,
        recent_risks=recent_risks,
    )

    # Top row: Risk Gauge | Anomaly & RUL Summary | Top Contributing Sensors
    g_col, s_col, c_col = st.columns([1.15, 1.25, 1.35])

    with g_col:
        risk_pct = eval_res["failure_probability"] * 100.0
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=risk_pct,
                number={"suffix": "%", "font": {"size": 30, "color": "#F1F5F9"}},
                title={"text": f"Failure Risk ({eval_res['risk_level']}) — Sim", "font": {"size": 13, "color": "#94A3B8"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                    "bar": {"color": THEME_COLORS["red"] if risk_pct >= 55 else THEME_COLORS["amber"] if risk_pct >= 25 else THEME_COLORS["green"]},
                    "bgcolor": THEME_COLORS["bg_secondary"],
                    "bordercolor": THEME_COLORS["border"],
                    "steps": [
                        {"range": [0, 25], "color": "rgba(34, 197, 94, 0.14)"},
                        {"range": [25, 55], "color": "rgba(245, 166, 35, 0.14)"},
                        {"range": [55, 80], "color": "rgba(239, 68, 68, 0.16)"},
                        {"range": [80, 100], "color": "rgba(239, 68, 68, 0.28)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(
            height=250,
            margin=dict(l=28, r=28, t=44, b=10),
            paper_bgcolor=THEME_COLORS["bg_card"],
        )
        st.plotly_chart(
            fig_gauge,
            width="stretch",
            config={"displayModeBar": False},
            key=f"an_gauge_{asset_id}",
        )

    with s_col:
        anom_flag = "ANOMALY DETECTED" if eval_res["is_anomalous"] else "NOMINAL"
        anom_color = THEME_COLORS["red"] if eval_res["is_anomalous"] else THEME_COLORS["green"]
        st.markdown(
            f"""
            <div class="fm-card" style="min-height:250px; display:flex; flex-direction:column; justify-content:space-between;">
                <div>
                    <div class="fm-kpi-label">Isolation Forest & Experimental RUL</div>
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-top:6px;">
                        <span style="font-size:0.85rem; color:#94A3B8;">Anomaly Score</span>
                        <span style="font-size:1.2rem; font-weight:700; color:{anom_color};">{eval_res['anomaly_score']:.3f} ({anom_flag})</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-top:6px;">
                        <span style="font-size:0.85rem; color:#94A3B8;">Risk Tier</span>
                        <span>{risk_badge_html(eval_res['risk_level'])}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-top:8px;">
                        <span style="font-size:0.85rem; color:#94A3B8;">Experimental RUL</span>
                        <span style="font-size:1.15rem; font-weight:700; color:#27D8F2;">{eval_res['rul_hours']} h ± {eval_res['rul_uncertainty_hours']} h</span>
                    </div>
                </div>
                <div style="font-size:0.74rem; color:#94A3B8; border-top:1px solid #25354A; padding-top:8px;">
                    <b>Limitations:</b> {eval_res['rul_disclaimer']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_col:
        contribs = eval_res["top_contributors"]
        fig_contrib = go.Figure(
            go.Bar(
                y=[c["label"] for c in reversed(contribs)],
                x=[c["contribution"] for c in reversed(contribs)],
                orientation="h",
                marker_color=THEME_COLORS["cyan"],
                text=[f"{c['z_score']:+.1f}σ" for c in reversed(contribs)],
                textposition="auto",
            )
        )
        fig_contrib.update_layout(
            title="Top Contributing Sensors",
            height=250,
            margin=dict(l=10, r=14, t=42, b=12),
            paper_bgcolor=THEME_COLORS["bg_card"],
            plot_bgcolor=THEME_COLORS["bg_secondary"],
            font=dict(color=THEME_COLORS["text_primary"], size=11),
            xaxis=dict(gridcolor="#1E2D40", title="Contribution Index"),
            yaxis=dict(gridcolor="#1E2D40"),
        )
        st.plotly_chart(
            fig_contrib,
            width="stretch",
            config={"displayModeBar": False},
            key=f"an_contrib_{asset_id}",
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # "Why did AI flag this as anomalous?" Explainability Section
    st.markdown("##### Why did AI flag this as anomalous?")
    banner_border = THEME_COLORS["red"] if eval_res["is_anomalous"] else THEME_COLORS["green"]
    st.markdown(
        f"""
        <div class="fm-card" style="border-left:4px solid {banner_border}; margin-bottom:10px;">
            <div style="font-size:0.94rem; font-weight:700; color:#F1F5F9; margin-bottom:4px;">
                {eval_res['explanation']}
            </div>
            <div style="font-size:0.82rem; color:#94A3B8;">
                <b>Suggested Inspection:</b> {eval_res['suggested_inspection']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    baselines = get_asset_baselines(asset_id)
    dev_rows = []
    for sk in SENSOR_KEYS:
        meta = SENSOR_META[sk]
        base = baselines[sk]
        val = float(latest_reading[sk])
        z = eval_res["deviations"][sk]
        dev_rows.append(
            {
                "Sensor": meta["label"],
                "Current (Simulated)": f"{val:.{meta['decimals']}f} {meta['unit']}",
                "Baseline Mean": f"{base['mean']:.{meta['decimals']}f} {meta['unit']}",
                "Normal Range": f"{base['min']:.0f} – {base['max']:.0f} {meta['unit']}",
                "Deviation (σ)": f"{z:+.2f}σ",
                "Flagged": "YES" if sk in eval_res["affected_sensors"] or abs(z) >= 2.5 else "No",
            }
        )
    st.dataframe(pd.DataFrame(dev_rows), width="stretch", hide_index=True)

    # Risk Trend Over Time + Sensor Sparkline Grid
    r_col1, r_col2 = st.columns([1.2, 1.3])
    with r_col1:
        st.markdown("##### Failure Risk & Health Trend (SQLite Predictions)")
        if predictions:
            pdf = pd.DataFrame(list(reversed(predictions)))
            pdf["ts_dt"] = pd.to_datetime(pdf["timestamp"], utc=True)
            fig_rt = go.Figure()
            fig_rt.add_trace(
                go.Scatter(
                    x=pdf["ts_dt"],
                    y=pdf["failure_probability"] * 100.0,
                    name="Failure Risk (%)",
                    line=dict(color=THEME_COLORS["red"], width=2.2),
                )
            )
            fig_rt.add_trace(
                go.Scatter(
                    x=pdf["ts_dt"],
                    y=pdf["health_score"],
                    name="Health Score (%)",
                    line=dict(color=THEME_COLORS["green"], width=2.0),
                )
            )
            fig_rt.update_layout(
                height=280,
                margin=dict(l=12, r=12, t=20, b=12),
                paper_bgcolor=THEME_COLORS["bg_card"],
                plot_bgcolor=THEME_COLORS["bg_secondary"],
                font=dict(color=THEME_COLORS["text_primary"], size=11),
                yaxis=dict(range=[0, 105], gridcolor="#1E2D40", title="%"),
                xaxis=dict(gridcolor="#1E2D40"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            )
            st.plotly_chart(fig_rt, width="stretch", key=f"an_risk_trend_{asset_id}")
        else:
            st.info("No historical predictions yet.")

    with r_col2:
        st.markdown("##### Live Sensor Sparklines (Simulated)")
        render_sensor_cards_grid(asset_id, readings_hist, latest_reading, columns_per_row=3)


render_live_analytics()

# Static Model Evaluation Section (Train/Test Held-Out Synthetic Metrics + Confusion Matrix)
st.markdown("---")
st.markdown("##### Model Evaluation Metrics (Held-Out Synthetic Test Split)")
st.markdown(
    f'<div class="fm-disclaimer-box"><b>Synthetic-Data Disclaimer:</b> {model_meta["disclaimer"]}</div>',
    unsafe_allow_html=True,
)

rf_m = model_meta["random_forest_metrics"]
if_m = model_meta["isolation_forest_metrics"]

m1, m2, m3 = st.columns([1.1, 1.1, 1.2])
with m1:
    st.markdown(
        f"""
        <div class="fm-card">
            <div class="fm-kpi-label">Random Forest Failure Risk ({model_meta['model_version']})</div>
            <div style="font-size:0.86rem; line-height:1.7; margin-top:6px;">
                <b>Precision (Synthetic):</b> {rf_m['precision']:.4f}<br>
                <b>Recall (Synthetic):</b> {rf_m['recall']:.4f}<br>
                <b>F1 Score (Synthetic):</b> {rf_m['f1']:.4f}<br>
                <b>Accuracy (Synthetic):</b> {rf_m['accuracy']:.4f}<br>
                <b>Split:</b> {rf_m['train_samples']} train / {rf_m['test_samples']} test (no leakage)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m2:
    st.markdown(
        f"""
        <div class="fm-card">
            <div class="fm-kpi-label">Isolation Forest Anomaly Detector (Normal-Only Fit)</div>
            <div style="font-size:0.86rem; line-height:1.7; margin-top:6px;">
                <b>Precision (Synthetic):</b> {if_m['precision']:.4f}<br>
                <b>Recall (Synthetic):</b> {if_m['recall']:.4f}<br>
                <b>F1 Score (Synthetic):</b> {if_m['f1']:.4f}<br>
                <b>Accuracy (Synthetic):</b> {if_m['accuracy']:.4f}<br>
                <b>Training:</b> Fitted strictly on normal train split
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m3:
    cm = rf_m["confusion_matrix"]
    fig_cm = go.Figure(
        go.Heatmap(
            z=cm,
            x=["Pred Normal", "Pred Fault"],
            y=["True Normal", "True Fault"],
            colorscale=[[0, "#111B2A"], [1, "#27D8F2"]],
            text=cm,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig_cm.update_layout(
        title="RF Confusion Matrix (Synthetic)",
        height=240,
        margin=dict(l=18, r=18, t=42, b=18),
        paper_bgcolor=THEME_COLORS["bg_card"],
        font=dict(color=THEME_COLORS["text_primary"], size=11),
    )
    st.plotly_chart(fig_cm, width="stretch", config={"displayModeBar": False}, key="an_rf_cm")
