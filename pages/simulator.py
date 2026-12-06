"""IoT Telemetry Simulator Control Room & Guided Demo Mode page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.auth import has_permission
from core.config import FAULT_PROFILES, SENSOR_KEYS, SENSOR_META
from core.database import (
    get_alerts,
    get_equipment,
    get_latest_reading,
    list_equipment,
)
from core.simulator import inject_fault, set_asset_operational_status
from core.twin import build_digital_twin_figure
from core.ui import (
    advance_simulator_if_due,
    open_add_machine_dialog,
    render_shell_header,
    risk_badge_html,
    start_demo_mode,
    status_badge_html,
    stop_demo_mode,
)
from core.workflows import clear_fault_explicitly

render_shell_header("IoT Telemetry Simulator & Demo Control Room", "BharatShild / SIMULATOR")

user = st.session_state["user"]
can_control = has_permission(user, "control_simulator")
can_clear = has_permission(user, "clear_fault")

# Top Control Bar: Start/Stop Simulator, Step Now, Normal All, Demo Mode, Add Machine
bar1, bar2, bar3, bar4, bar5 = st.columns([1.1, 1.0, 1.2, 1.4, 1.0])
with bar1:
    sim_running = st.session_state.get("sim_running", True)
    btn_label = "Pause Simulator" if sim_running else "Start Simulator"
    if st.button(btn_label, width="stretch", disabled=not can_control, key="sim_toggle_run_btn"):
        st.session_state["sim_running"] = not sim_running
        st.rerun()
with bar2:
    if st.button("Step All Once", width="stretch", disabled=not can_control, key="sim_step_once_btn"):
        advance_simulator_if_due(force=True)
        st.rerun()
with bar3:
    if st.button("Normal Mode All", width="stretch", disabled=not can_clear, key="sim_normal_all_btn"):
        for eq in list_equipment():
            clear_fault_explicitly(user, eq["id"], notes="Fleet-wide Normal Mode restored from Simulator.")
        stop_demo_mode()
        advance_simulator_if_due(force=True)
        st.rerun()
with bar4:
    demo_active = st.session_state.get("demo_active", False)
    if not demo_active:
        if st.button("▶ Run Guided Demo Mode", type="primary", width="stretch", disabled=not can_control, key="sim_demo_start_btn"):
            try:
                start_demo_mode(user)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    else:
        if st.button("Stop Demo Mode", width="stretch", key="sim_demo_stop_btn"):
            stop_demo_mode()
            st.rerun()
with bar5:
    if st.button(
        "+ Add Machine",
        width="stretch",
        disabled=not has_permission(user, "manage_equipment"),
        key="sim_add_machine_btn",
    ):
        open_add_machine_dialog(user)

if not can_control:
    st.info("Viewer role is read-only. Fault injection and simulator controls are disabled.")

# Per-asset fault injection controls (outside live fragment, wrapped in rows of 5)
equipment_init = list_equipment()
st.markdown(f"##### Asset Fault Injection & Operational Controls ({len(equipment_init)} Assets)")
fault_keys = [k for k in FAULT_PROFILES if k != "none"]

for row_start in range(0, len(equipment_init), 5):
    row_items = equipment_init[row_start : row_start + 5]
    ctrl_cols = st.columns(len(row_items), gap="small")
    for idx, eq in enumerate(row_items):
        aid = eq["id"]
        with ctrl_cols[idx]:
            st.markdown(
                f"""
                <div class="fm-card" style="padding:10px 12px; margin-bottom:6px; min-height:92px;">
                    <div style="font-weight:700; color:#27D8F2;">{aid}</div>
                    <div style="font-size:0.86rem; font-weight:600; color:#F1F5F9;">{eq['name']}</div>
                    <div style="font-size:0.75rem; color:#94A3B8; margin-top:2px;">
                        Fault: <b>{eq['active_fault']}</b> ({float(eq['fault_severity']):.2f})
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            op_opts = ["online", "maintenance", "offline"]
            sel_op = st.selectbox(
                "Status",
                options=op_opts,
                index=op_opts.index(eq["status"]) if eq["status"] in op_opts else 0,
                key=f"sim_op_{aid}",
                disabled=not can_control,
            )
            if sel_op != eq["status"] and can_control:
                set_asset_operational_status(user, aid, sel_op)
                st.rerun()

            cur_fault = eq["active_fault"] if eq["active_fault"] in fault_keys else "overheating"
            sel_fault = st.selectbox(
                "Fault Type",
                options=fault_keys,
                index=fault_keys.index(cur_fault),
                format_func=lambda f: FAULT_PROFILES[f]["label"],
                key=f"sim_flt_{aid}",
                disabled=not can_control,
            )
            sel_sev = st.slider(
                "Severity",
                min_value=0.10,
                max_value=1.00,
                value=max(0.10, float(eq["fault_severity"])) if eq["active_fault"] != "none" else 0.75,
                step=0.05,
                key=f"sim_sev_{aid}",
                disabled=not can_control,
            )
            b_inj, b_norm = st.columns(2)
            with b_inj:
                if st.button("Inject", key=f"sim_inj_btn_{aid}", disabled=not can_control, width="stretch"):
                    inject_fault(user, aid, sel_fault, sel_sev)
                    advance_simulator_if_due(force=True)
                    st.rerun()
            with b_norm:
                if st.button("Reset", key=f"sim_norm_btn_{aid}", disabled=not can_clear, width="stretch"):
                    clear_fault_explicitly(user, aid, notes="Restored Normal Mode from Simulator Control Room.")
                    advance_simulator_if_due(force=True)
                    st.rerun()


@st.fragment(run_every=2.5)
def render_live_simulator_telemetry() -> None:
    advance_simulator_if_due()

    # Demo Mode Progress & Live Twin Showcase (shown whenever demo is running or has logs)
    demo_logs = st.session_state.get("demo_status_log", [])
    if st.session_state.get("demo_active") or demo_logs:
        st.markdown("##### Live Demo Mode Execution (Real Simulator + SQLite + ML + 3D Twin + Task)")
        d_left, d_right = st.columns([1.15, 1.35])
        with d_left:
            st.markdown(
                f"""
                <div class="fm-card">
                    <div class="fm-kpi-label">Demo Pipeline Progress (Step {st.session_state.get('demo_step', 0)}/7)</div>
                    <div style="font-size:0.82rem; color:#F1F5F9; line-height:1.65; margin-top:6px;">
                        {'<br>'.join(demo_logs)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            gen = get_equipment("GEN-001")
            gen_alerts = get_alerts(asset_id="GEN-001", limit=1)
            if gen_alerts:
                al = gen_alerts[0]
                st.markdown(
                    f"""
                    <div class="fm-card" style="margin-top:8px; border-left:3px solid #EF4444;">
                        <div class="fm-kpi-label">Latest AI Explanation (Alert #{al['id']})</div>
                        <div style="font-size:0.84rem; color:#F1F5F9;">{al['explanation']}</div>
                        <div style="font-size:0.78rem; color:#27D8F2; margin-top:4px;">
                            Inspection Task Created: #{st.session_state.get('demo_created_task_id') or 'Pending'}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        with d_right:
            gen = get_equipment("GEN-001")
            gen_reading = get_latest_reading("GEN-001")
            if gen is not None:
                fig_demo, _ = build_digital_twin_figure(gen, gen_reading, height=340)
                st.plotly_chart(fig_demo, width="stretch", key="sim_demo_3d_gen001")

    st.markdown(f"##### Live Simulated Telemetry Stream ({len(list_equipment())} Assets)")
    live_rows = []
    for eq in list_equipment():
        latest = get_latest_reading(eq["id"])
        row: dict[str, object] = {
            "Asset": eq["id"],
            "Status": eq["status"].upper(),
            "Fault": eq["active_fault"],
            "Health %": round(float(eq["health_score"]), 1),
            "Risk": f"{float(eq['failure_risk'])*100:.1f}% ({eq['risk_level']})",
            "Anomaly": round(float(eq["anomaly_score"]), 3),
        }
        for sk in SENSOR_KEYS:
            meta = SENSOR_META[sk]
            val = float(latest[sk]) if latest else 0.0
            row[f"{meta['label']} ({meta['unit']}) [Sim]"] = round(val, meta["decimals"])
        live_rows.append(row)

    st.dataframe(pd.DataFrame(live_rows), width="stretch", hide_index=True)

    # Compact live status cards (wrapped in rows of 5)
    live_eq_list = list_equipment()
    for row_start in range(0, len(live_eq_list), 5):
        row_items = live_eq_list[row_start : row_start + 5]
        s_cols = st.columns(len(row_items))
        for idx, eq in enumerate(row_items):
            with s_cols[idx]:
                st.markdown(
                    f"""
                    <div class="fm-card" style="padding:10px;">
                        <div style="display:flex; justify-content:space-between;">
                            <b>{eq['id']}</b>
                            {status_badge_html(eq['status'])}
                        </div>
                        <div style="margin-top:4px; font-size:0.80rem;">
                            Health: <b>{float(eq['health_score']):.1f}%</b> · {risk_badge_html(eq['risk_level'])}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


render_live_simulator_telemetry()
