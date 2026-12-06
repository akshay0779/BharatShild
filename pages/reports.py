"""Fleet Reports (CSV & PDF Export) page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.auth import has_permission
from core.database import (
    get_alerts,
    get_fleet_kpis,
    get_maintenance_history,
    get_maintenance_tasks,
    get_recent_predictions,
    list_equipment,
)
from core.reports import (
    compute_illustrative_downtime_avoided,
    generate_fleet_csv,
    generate_fleet_pdf,
)
from core.ui import render_shell_header

render_shell_header("Operational Reports & Exports", "BharatShild / REPORTS")

user = st.session_state["user"]
can_export = has_permission(user, "export_reports")

kpis = get_fleet_kpis()
equipment = list_equipment()
alerts = get_alerts(limit=100)
predictions = get_recent_predictions(limit=100)
tasks = get_maintenance_tasks()
history = get_maintenance_history(limit=100)
downtime = compute_illustrative_downtime_avoided(alerts, tasks, history)

st.markdown(
    """
    <div class="fm-disclaimer-box">
        <b>Simulated Data & Research Prototype Disclaimer:</b> All telemetry, failure probabilities,
        and downtime-avoided metrics in generated CSV and PDF reports are derived from synthetic simulation
        data for research demonstration only. Downtime avoided is an illustrative estimate.
    </div>
    """,
    unsafe_allow_html=True,
)

# Summary KPIs + Illustrative Downtime Avoided
r1, r2, r3, r4, r5 = st.columns(5)
cards = [
    (r1, "Avg Fleet Health (Sim)", f"{kpis['avg_fleet_health']:.1f}%", f"{kpis['online_assets']}/{kpis['total_assets']} online"),
    (r2, "Active Alerts", f"{kpis['active_alerts']}", f"{downtime['resolved_alerts']} resolved"),
    (r3, "Task Statistics", f"{kpis['open_tasks']} Open", f"{kpis['completed_tasks']} completed"),
    (r4, "Service Records", f"{len(history)}", "Logged interventions"),
    (r5, "Downtime Avoided*", f"{downtime['estimated_hours_avoided']} h", downtime["label"]),
]
for col, lbl, val, sub in cards:
    with col:
        st.markdown(
            f"""
            <div class="fm-card">
                <div class="fm-kpi-label">{lbl}</div>
                <div class="fm-kpi-value" style="font-size:1.38rem;">{val}</div>
                <div class="fm-kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.caption(f"*{downtime['note']}")
st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

# Export Buttons Section
st.markdown("##### Generate & Download Reports")
ex1, ex2, ex3 = st.columns([1.2, 1.2, 1.2])

with ex1:
    if can_export:
        pdf_bytes = generate_fleet_pdf(user)
        st.download_button(
            label="⬇ Download Full Fleet PDF Report",
            data=pdf_bytes,
            file_name="bharatshild_fleet_report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    else:
        st.warning("Export permission required.")

with ex2:
    csv_section = st.selectbox(
        "CSV Export Scope",
        options=["all", "summary", "anomalies", "predictions", "maintenance"],
        format_func=lambda s: {
            "all": "Complete Fleet Bundle (All Sections)",
            "summary": "Fleet & Asset Health Summary",
            "anomalies": "Anomaly & Alert History",
            "predictions": "AI Predictions & RUL History",
            "maintenance": "Maintenance Tasks & History",
        }[s],
        key="rep_csv_scope",
    )

with ex3:
    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
    if can_export:
        csv_bytes = generate_fleet_csv(user, section=csv_section)
        st.download_button(
            label="⬇ Download CSV Report",
            data=csv_bytes,
            file_name=f"bharatshild_{csv_section}.csv",
            mime="text/csv",
            width="stretch",
        )

st.markdown("---")
tab1, tab2, tab3, tab4 = st.tabs([
    "Asset Health",
    "Anomaly History",
    "Prediction History",
    "Maintenance & Task Stats",
])

with tab1:
    eq_df = pd.DataFrame(equipment)[
        ["id", "name", "asset_type", "status", "operating_hours", "health_score", "failure_risk", "risk_level", "active_fault"]
    ]
    eq_df.columns = ["ID", "Name", "Type", "Status", "Op Hours", "Health (%)", "Failure Prob", "Risk Level", "Active Fault"]
    st.dataframe(eq_df, width="stretch", hide_index=True)

with tab2:
    if alerts:
        al_df = pd.DataFrame(alerts)[["id", "timestamp", "asset_id", "severity", "fault_type", "anomaly_score", "status", "explanation"]]
        al_df.columns = ["ID", "Time (UTC)", "Asset", "Severity", "Fault", "Anomaly Score", "Status", "AI Explanation"]
        st.dataframe(al_df, width="stretch", hide_index=True)
    else:
        st.info("No anomaly alerts recorded.")

with tab3:
    if predictions:
        pr_df = pd.DataFrame(predictions)[
            ["id", "timestamp", "asset_id", "failure_probability", "risk_level", "health_score", "rul_hours", "rul_uncertainty_hours", "model_version"]
        ]
        pr_df.columns = ["ID", "Time (UTC)", "Asset", "Risk Prob", "Level", "Health (%)", "Exp. RUL (h)", "Uncertainty (+/- h)", "Model"]
        st.dataframe(pr_df, width="stretch", hide_index=True)
    else:
        st.info("No predictions recorded.")

with tab4:
    if tasks:
        tk_df = pd.DataFrame(tasks)[["id", "title", "asset_id", "priority", "assignee", "status", "due_date", "completed_at"]]
        tk_df.columns = ["ID", "Title", "Asset", "Priority", "Assignee", "Status", "Due Date", "Completed At"]
        st.dataframe(tk_df, width="stretch", hide_index=True)
    else:
        st.info("No maintenance tasks recorded yet.")
    if history:
        st.markdown("###### Logged Maintenance History")
        hs_df = pd.DataFrame(history)[["asset_id", "action_type", "performed_by", "performed_at", "notes"]]
        hs_df.columns = ["Asset", "Action", "Performed By", "Time (UTC)", "Notes"]
        st.dataframe(hs_df, width="stretch", hide_index=True)
