"""Fleet Overview Dashboard page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.auth import has_permission
from core.config import SENSOR_KEYS, SENSOR_META, THEME_COLORS
from core.database import (
    get_alerts,
    get_fleet_kpis,
    get_maintenance_history,
    get_recent_predictions,
    list_equipment,
)
from core.ui import (
    advance_simulator_if_due,
    open_add_machine_dialog,
    render_shell_header,
    render_timeseries_chart,
    risk_badge_html,
    status_badge_html,
)

render_shell_header("Fleet Operations Dashboard", "BharatShild / DASHBOARD")

user = st.session_state.get("user")
all_equipment_init = list_equipment()
eq_name_map = {a["id"]: a["name"] for a in all_equipment_init}

# Trend filter controls outside fragment so user selection never resets on tick
ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([1.4, 1.3, 1.8, 0.9])
with ctrl_c1:
    trend_asset = st.selectbox(
        "Trend Asset",
        options=list(eq_name_map.keys()),
        format_func=lambda aid: f"{aid} — {eq_name_map.get(aid, aid)}",
        key="dash_trend_asset",
    )
with ctrl_c2:
    trend_sensor = st.selectbox(
        "Trend Sensor",
        options=SENSOR_KEYS,
        format_func=lambda k: f"{SENSOR_META[k]['label']} ({SENSOR_META[k]['unit']})",
        key="dash_trend_sensor",
    )
with ctrl_c3:
    trend_minutes = st.radio(
        "Time Window (Simulated Data)",
        options=[1, 5, 15, 60],
        index=2,
        format_func=lambda m: f"{m} min",
        horizontal=True,
        key="dash_trend_minutes",
    )
with ctrl_c4:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button(
        "+ Add Machine",
        width="stretch",
        disabled=not has_permission(user, "manage_equipment"),
        key="dash_add_machine_btn",
    ):
        open_add_machine_dialog(user)


@st.fragment(run_every=3.0)
def render_live_dashboard_body() -> None:
    advance_simulator_if_due()
    kpis = get_fleet_kpis()
    equipment = list_equipment()
    alerts = get_alerts(limit=8)
    history = get_maintenance_history(limit=6)
    predictions = get_recent_predictions(limit=10)

    # 1. KPI Row (6 KPI cards)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    kpi_items = [
        (k1, "Total Assets", f"{kpis['total_assets']}", "Registered fleet units"),
        (k2, "Online Assets", f"{kpis['online_assets']}/{kpis['total_assets']}", "Active telemetry streams"),
        (k3, "Active Alerts", f"{kpis['active_alerts']}", f"{kpis['critical_alerts']} critical"),
        (k4, "Avg Fleet Health (Sim)", f"{kpis['avg_fleet_health']:.1f}%", "Composite AI score"),
        (k5, "Fleet Readiness (Sim)", f"{kpis['readiness_pct']:.1f}%", "Operational availability"),
        (k6, "Open Tasks", f"{kpis['open_tasks']}", f"{kpis['completed_tasks']} completed"),
    ]
    for col, label, val, sub in kpi_items:
        with col:
            st.markdown(
                f"""
                <div class="fm-card">
                    <div class="fm-kpi-label">{label}</div>
                    <div class="fm-kpi-value">{val}</div>
                    <div class="fm-kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # 2. Asset Cards Grid (wraps cleanly in rows of 5)
    st.markdown(f"##### Fleet Asset Cards ({len(equipment)} Registered · Simulated Telemetry)")
    for row_start in range(0, len(equipment), 5):
        row_items = equipment[row_start : row_start + 5]
        asset_cols = st.columns(len(row_items))
        for idx, eq in enumerate(row_items):
            with asset_cols[idx]:
                last_ts = (eq.get("last_reading_at") or "N/A").replace("T", " ").replace("Z", " UTC")
                fault_note = eq["active_fault"] if eq["active_fault"] != "none" else "nominal"
                st.markdown(
                    f"""
                    <div class="fm-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                            <span style="font-weight:700; color:#27D8F2; font-size:0.9rem;">{eq['id']}</span>
                            {status_badge_html(eq['status'])}
                        </div>
                        <div style="font-weight:600; font-size:0.95rem; color:#F1F5F9;">{eq['name']}</div>
                        <div style="font-size:0.75rem; color:#94A3B8; margin-bottom:8px;">Type: {eq['asset_type']}</div>
                        <div style="display:flex; justify-content:space-between; font-size:0.82rem; margin-bottom:4px;">
                            <span style="color:#94A3B8;">Health</span>
                            <span style="font-weight:700;">{float(eq['health_score']):.1f}%</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size:0.82rem; margin-bottom:6px;">
                            <span style="color:#94A3B8;">Risk</span>
                            <span>{float(eq['failure_risk'])*100:.1f}% {risk_badge_html(eq['risk_level'])}</span>
                        </div>
                        <div style="font-size:0.72rem; color:#94A3B8;">Fault: <b>{fault_note}</b></div>
                        <div style="font-size:0.70rem; color:#64748B; margin-top:4px;">Last: {last_ts}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Open Twin ({eq['id']})", key=f"dash_open_twin_{eq['id']}", width="stretch"):
                    st.session_state["selected_asset_id"] = eq["id"]
                    st.switch_page("pages/digital_twin.py")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # 3. Charts Row: Health Distribution + Availability + Live Trend
    ch1, ch2, ch3 = st.columns([1.2, 1.0, 2.0])
    with ch1:
        eq_df = pd.DataFrame(equipment)
        bar_colors = [
            THEME_COLORS["red"] if h < 55 else THEME_COLORS["amber"] if h < 80 else THEME_COLORS["green"]
            for h in eq_df["health_score"]
        ]
        fig_health = go.Figure(
            go.Bar(
                x=eq_df["id"],
                y=eq_df["health_score"],
                marker_color=bar_colors,
                text=[f"{v:.0f}%" for v in eq_df["health_score"]],
                textposition="outside",
            )
        )
        fig_health.update_layout(
            title="Asset Health (Sim)",
            height=290,
            margin=dict(l=14, r=14, t=42, b=12),
            paper_bgcolor=THEME_COLORS["bg_card"],
            plot_bgcolor=THEME_COLORS["bg_secondary"],
            font=dict(color=THEME_COLORS["text_primary"], size=11),
            yaxis=dict(range=[0, 112], gridcolor="#1E2D40", title="Health (%)"),
            xaxis=dict(gridcolor="#1E2D40"),
        )
        st.plotly_chart(fig_health, width="stretch", config={"displayModeBar": False}, key="dash_health_dist")

    with ch2:
        status_counts = (
            pd.Series([eq["status"].upper() for eq in equipment])
            .value_counts()
            .reset_index()
        )
        status_counts.columns = ["status", "count"]
        color_map = {"ONLINE": THEME_COLORS["green"], "MAINTENANCE": THEME_COLORS["amber"], "OFFLINE": THEME_COLORS["grey"]}
        fig_avail = px.pie(
            status_counts,
            names="status",
            values="count",
            hole=0.58,
            color="status",
            color_discrete_map=color_map,
            title="Fleet Availability",
        )
        fig_avail.update_layout(
            height=290,
            margin=dict(l=14, r=14, t=42, b=12),
            paper_bgcolor=THEME_COLORS["bg_card"],
            font=dict(color=THEME_COLORS["text_primary"], size=11),
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_avail, width="stretch", config={"displayModeBar": False}, key="dash_avail_pie")

    with ch3:
        render_timeseries_chart(
            asset_id=trend_asset,
            minutes=trend_minutes,
            sensor_key=trend_sensor,
            key_suffix="dash",
        )

    # 4. Critical Alert Feed + Recent Maintenance
    f1, f2 = st.columns([1.3, 1.0])
    with f1:
        st.markdown("##### Active & Critical Alert Feed")
        if alerts:
            for al in alerts[:5]:
                st.markdown(
                    f"""
                    <div class="fm-card" style="padding:10px 12px; margin-bottom:6px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span><b>#{al['id']} · {al['asset_id']}</b> — {al['fault_type']}</span>
                            <span>{risk_badge_html(al['severity'])} {status_badge_html(al['status'])}</span>
                        </div>
                        <div style="font-size:0.80rem; color:#94A3B8; margin-top:4px;">{al['explanation']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No anomaly alerts recorded.")

    with f2:
        st.markdown("##### Recent Maintenance History")
        if history:
            hist_df = pd.DataFrame(history)[["asset_id", "action_type", "performed_by", "performed_at"]]
            hist_df.columns = ["Asset", "Action", "By", "Timestamp (UTC)"]
            st.dataframe(hist_df, width="stretch", hide_index=True, height=230)
        else:
            st.info("No maintenance logs recorded.")

    # 5. Asset Status Table & Recent AI Predictions
    t1, t2 = st.columns([1.05, 1.15])
    with t1:
        st.markdown("##### Asset Status Table")
        status_df = pd.DataFrame(equipment)[
            ["id", "name", "status", "operating_hours", "health_score", "risk_level", "active_fault"]
        ].copy()
        status_df.columns = ["ID", "Asset", "Status", "Op Hours", "Health (%)", "Risk", "Active Fault"]
        status_df["Op Hours"] = status_df["Op Hours"].round(1)
        st.dataframe(status_df, width="stretch", hide_index=True, height=230)

    with t2:
        st.markdown("##### Recent AI Predictions (Synthetic Models)")
        if predictions:
            pred_df = pd.DataFrame(predictions)[
                ["asset_id", "timestamp", "failure_probability", "risk_level", "rul_hours", "model_version"]
            ].copy()
            pred_df["failure_probability"] = (pred_df["failure_probability"] * 100).round(1)
            pred_df.columns = ["Asset", "Timestamp (UTC)", "Risk (%)", "Level", "Exp. RUL (h)", "Model"]
            st.dataframe(pred_df, width="stretch", hide_index=True, height=230)
        else:
            st.info("No predictions generated yet.")


render_live_dashboard_body()
