"""Interactive 3D Digital Twin inspection page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.auth import has_permission
from core.config import FAULT_PROFILES, SENSOR_KEYS, SENSOR_META
from core.database import (
    get_alerts,
    get_asset_baselines,
    get_equipment,
    get_latest_reading,
    get_maintenance_history,
    list_equipment,
)
from core.simulator import inject_fault
from core.twin import (
    ASSET_COMPONENTS,
    EFFECT_MODES,
    _sensor_severity,
    build_digital_twin_figure,
    get_component_health_breakdown,
)
from core.ui import (
    advance_simulator_if_due,
    open_add_machine_dialog,
    render_shell_header,
    render_timeseries_chart,
    risk_badge_html,
    status_badge_html,
)
from core.workflows import clear_fault_explicitly

render_shell_header("3D Digital Twin Command View", "BharatShild / DIGITAL TWIN")

user = st.session_state.get("user")
can_control = has_permission(user, "control_simulator")

all_eq = list_equipment()
eq_map = {a["id"]: a for a in all_eq}
asset_ids = list(eq_map.keys())
current_idx = (
    asset_ids.index(st.session_state["selected_asset_id"])
    if st.session_state.get("selected_asset_id") in asset_ids
    else 0
)

# Clean top control bar (outside any fragment so controls never fade or reset)
ctrl1, ctrl2, ctrl3, ctrl4, ctrl5, ctrl6 = st.columns([1.5, 1.1, 1.1, 0.9, 1.0, 0.9])
with ctrl1:
    chosen_asset = st.selectbox(
        "Equipment Asset",
        options=asset_ids,
        index=current_idx,
        format_func=lambda aid: f"{aid} — {eq_map[aid]['name']}",
        key="twin_asset_select",
    )
    st.session_state["selected_asset_id"] = chosen_asset

raw_type = eq_map[chosen_asset]["asset_type"]
asset_type = raw_type if raw_type in ASSET_COMPONENTS else "generator"
comp_options = ["All Components"] + [c["label"] for c in ASSET_COMPONENTS[asset_type]]

with ctrl2:
    effect_mode = st.selectbox(
        "3D Visual Effect",
        options=EFFECT_MODES,
        index=EFFECT_MODES.index(st.session_state.get("twin_effect", "CAD Metallic"))
        if st.session_state.get("twin_effect") in EFFECT_MODES
        else 0,
        key="twin_effect_select",
    )
    st.session_state["twin_effect"] = effect_mode

with ctrl3:
    focus_comp = st.selectbox(
        "Focus Component",
        options=comp_options,
        key="twin_focus_comp",
    )

with ctrl4:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button("Reset Camera", width="stretch", key="twin_reset_cam_btn"):
        st.session_state["camera_reset_token"] = int(st.session_state.get("camera_reset_token", 0)) + 1
        st.toast("3D camera reset to default isometric view.")

with ctrl5:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button("Step & Sync Now", width="stretch", key="twin_sync_now_btn"):
        advance_simulator_if_due(force=True)
        st.toast("Telemetry stepped & 3D Twin synchronized.")
        st.rerun()

with ctrl6:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if st.button(
        "+ Add Machine",
        width="stretch",
        disabled=not has_permission(user, "manage_equipment"),
        key="twin_add_machine_btn",
    ):
        open_add_machine_dialog(user)

# Keep the 3D Twin stable on hover/rotate (no forced 1.5s WebGL tear-down)
asset = get_equipment(chosen_asset)
if asset is None:
    st.error(f"Asset {chosen_asset} not found.")
    st.stop()

latest_reading = get_latest_reading(chosen_asset)

left_col, center_col, right_col = st.columns([1.05, 2.45, 1.35], gap="medium")

with left_col:
    st.markdown(
        f"""
        <div class="fm-card" style="margin-bottom:10px;">
            <div class="fm-kpi-label">Asset Identification</div>
            <div style="font-size:1.15rem; font-weight:700; color:#27D8F2;">{asset['id']}</div>
            <div style="font-size:1.0rem; font-weight:600; color:#F1F5F9; margin-bottom:8px;">{asset['name']}</div>
            <div style="margin-bottom:8px;">{status_badge_html(asset['status'])}</div>
            <div style="font-size:0.80rem; color:#94A3B8; line-height:1.55;">
                <b>Category:</b> {asset['category']}<br>
                <b>Type:</b> {asset['asset_type']}<br>
                <b>Location:</b> {asset['location']}<br>
                <b>Operating Hours:</b> {float(asset['operating_hours']):.1f} h<br>
                <b>Last Maintenance:</b> {asset['last_maintenance']}<br>
                <b>Active Fault:</b> <span style="color:{'#EF4444' if asset['active_fault'] != 'none' else '#22C55E'}; font-weight:700;">{asset['active_fault']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Quick Fault Test / Clear", expanded=False):
        q_fault = st.selectbox(
            "Fault",
            options=[k for k in FAULT_PROFILES if k != "none"],
            format_func=lambda f: FAULT_PROFILES[f]["label"],
            key=f"twin_q_fault_{chosen_asset}",
            disabled=not can_control,
        )
        q_sev = st.slider(
            "Severity",
            min_value=0.1,
            max_value=1.0,
            value=0.80,
            step=0.05,
            key=f"twin_q_sev_{chosen_asset}",
            disabled=not can_control,
        )
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Inject", width="stretch", disabled=not can_control, key=f"twin_inj_{chosen_asset}"):
                inject_fault(user, chosen_asset, q_fault, q_sev)
                advance_simulator_if_due(force=True)
                st.toast(f"Injected {q_fault} (severity {q_sev:.2f}) on {chosen_asset}.")
                st.rerun()
        with b2:
            if st.button("Clear Fault", width="stretch", disabled=not can_control, key=f"twin_clr_{chosen_asset}"):
                clear_fault_explicitly(user, chosen_asset, notes="Cleared from Digital Twin view.")
                advance_simulator_if_due(force=True)
                st.toast(f"Fault cleared on {chosen_asset}.")
                st.rerun()

    st.markdown(
        """
        <div class="fm-disclaimer-box" style="margin-top:8px;">
            <b>3D Interaction:</b> Drag to rotate, scroll to zoom, hover any component for live
            telemetry. Use <b>Step & Sync Now</b> or fault controls for instant 3D state updates.
        </div>
        """,
        unsafe_allow_html=True,
    )

with center_col:
    fig_3d, breakdown = build_digital_twin_figure(
        asset=asset,
        latest_reading=latest_reading,
        camera_reset_token=int(st.session_state.get("camera_reset_token", 0)),
        height=520,
        effect_mode=effect_mode,
        focus_component=focus_comp,
    )
    st.plotly_chart(
        fig_3d,
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True, "displayModeBar": "hover"},
        key=f"twin_3d_chart_{chosen_asset}_{effect_mode}",
    )
    st.markdown(
        """
        <div class="fm-card" style="padding:8px 14px; display:flex; flex-wrap:wrap; gap:16px; align-items:center; justify-content:center; font-size:0.80rem;">
            <span><span style="color:#22C55E;">●</span> Healthy</span>
            <span><span style="color:#F5A623;">●</span> Warning</span>
            <span><span style="color:#EF4444;">●</span> Critical / Fault Target</span>
            <span><span style="color:#64748B;">●</span> Offline</span>
            <span style="color:#94A3B8;">◆ Alert Marker = Active Breach</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right_col:
    @st.fragment(run_every=3.5)
    def render_live_right_panel() -> None:
        advance_simulator_if_due()
        live_asset = get_equipment(chosen_asset) or asset
        live_reading = get_latest_reading(chosen_asset)

        risk_pct = float(live_asset["failure_risk"]) * 100.0
        anom_pct = float(live_asset["anomaly_score"]) * 100.0
        st.markdown(
            f"""
            <div class="fm-card" style="margin-bottom:10px;">
                <div class="fm-kpi-label">Live AI Health & Risk (Simulated)</div>
                <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; margin-top:6px;">
                    <div>
                        <div style="font-size:0.72rem; color:#94A3B8;">Health</div>
                        <div style="font-size:1.2rem; font-weight:700; color:#F1F5F9;">{float(live_asset['health_score']):.1f}%</div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem; color:#94A3B8;">Risk</div>
                        <div style="font-size:1.2rem; font-weight:700; color:#F1F5F9;">{risk_pct:.1f}%</div>
                    </div>
                    <div>
                        <div style="font-size:0.72rem; color:#94A3B8;">Anomaly</div>
                        <div style="font-size:1.2rem; font-weight:700; color:#F1F5F9;">{anom_pct:.0f}%</div>
                    </div>
                </div>
                <div style="margin-top:8px;">Risk Tier: {risk_badge_html(live_asset['risk_level'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("###### All 6 Live Sensors (Simulated)")
        if live_reading is not None:
            baselines = get_asset_baselines(chosen_asset)
            for s_idx in range(0, len(SENSOR_KEYS), 2):
                sc1, sc2 = st.columns(2)
                for c_idx, sk in enumerate(SENSOR_KEYS[s_idx : s_idx + 2]):
                    meta = SENSOR_META[sk]
                    base = baselines[sk]
                    val = float(live_reading[sk])
                    sev = _sensor_severity(chosen_asset, sk, val)
                    with (sc1 if c_idx == 0 else sc2):
                        st.markdown(
                            f"""
                            <div class="fm-sensor-card {sev}">
                                <div class="fm-sensor-head">
                                    <span class="fm-sensor-title">{meta['label']}</span>
                                    {status_badge_html(sev)}
                                </div>
                                <div class="fm-sensor-val">{val:.{meta['decimals']}f} {meta['unit']}</div>
                                <div class="fm-sensor-range">Norm: {base['min']:.0f}–{base['max']:.0f}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
        else:
            st.info("No sensor telemetry yet.")

    render_live_right_panel()

st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

# Trend Controls (outside fragment so selections never reset)
tc1, tc2 = st.columns([1.4, 2.0])
with tc1:
    trend_sensor = st.selectbox(
        "Trend Sensor",
        options=SENSOR_KEYS,
        format_func=lambda k: f"{SENSOR_META[k]['label']} ({SENSOR_META[k]['unit']})",
        key="twin_trend_sensor",
    )
with tc2:
    trend_minutes = st.radio(
        "Trend Window (Simulated Data)",
        options=[1, 5, 15, 60],
        index=2,
        format_func=lambda m: f"{m}m",
        horizontal=True,
        key="twin_trend_minutes",
    )


@st.fragment(run_every=4.0)
def render_live_bottom_details() -> None:
    live_asset = get_equipment(chosen_asset) or asset
    live_reading = get_latest_reading(chosen_asset)
    live_breakdown = get_component_health_breakdown(live_asset, live_reading)

    b_top1, b_top2 = st.columns([1.45, 1.0])
    with b_top1:
        st.markdown(f"##### Live {SENSOR_META[trend_sensor]['label']} Trend ({trend_minutes} min · Simulated)")
        render_timeseries_chart(
            asset_id=chosen_asset,
            minutes=trend_minutes,
            sensor_key=trend_sensor,
            key_suffix="twin_bottom",
        )
    with b_top2:
        st.markdown("##### 3D Component Health Breakdown")
        comp_df = pd.DataFrame(
            [
                {
                    "Component": c["label"],
                    "Status": c["status"].upper(),
                    "Telemetry (Simulated)": c["sensor_summary"],
                    "Fault Target": "YES" if c["is_fault_target"] else "NO",
                }
                for c in live_breakdown
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True, height=290)

    b_bot1, b_bot2 = st.columns(2)
    with b_bot1:
        st.markdown("##### Asset Maintenance History")
        hist = get_maintenance_history(asset_id=chosen_asset, limit=10)
        if hist:
            hdf = pd.DataFrame(hist)[["action_type", "performed_by", "performed_at", "notes"]]
            hdf.columns = ["Action", "By", "Performed (UTC)", "Notes"]
            st.dataframe(hdf, width="stretch", hide_index=True, height=210)
        else:
            st.info("No maintenance history recorded for this asset.")

    with b_bot2:
        st.markdown("##### Recent Anomalies for Asset")
        al_rows = get_alerts(asset_id=chosen_asset, limit=10)
        if al_rows:
            adf = pd.DataFrame(al_rows)[["id", "severity", "fault_type", "status", "timestamp", "explanation"]]
            adf.columns = ["ID", "Severity", "Fault", "Status", "Time (UTC)", "AI Explanation"]
            st.dataframe(adf, width="stretch", hide_index=True, height=210)
        else:
            st.info("No anomaly events recorded for this asset.")


render_live_bottom_details()
