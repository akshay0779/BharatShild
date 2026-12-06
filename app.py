"""BharatShild — Main multipage entry point and command-centre shell."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="BharatShild | Predictive Maintenance & 3D Digital Twin",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core.auth import has_permission
from core.config import APP_NAME, APP_SUBTITLE, APP_VERSION
from core.ui import (
    badge_html,
    ensure_runtime_initialized,
    inject_custom_css,
    mount_fullscreen_constellation,
    render_login_screen,
)

ensure_runtime_initialized()
inject_custom_css()

if st.session_state.get("user") is None:
    render_login_screen()
    st.stop()

mount_fullscreen_constellation()
user = st.session_state["user"]

pages = [
    st.Page("pages/dashboard.py", title="Dashboard", icon="📊", default=True),
    st.Page("pages/digital_twin.py", title="Digital Twin", icon="🧊"),
    st.Page("pages/analytics.py", title="Analytics", icon="🧠"),
    st.Page("pages/alerts.py", title="Alerts", icon="🚨"),
    st.Page("pages/maintenance.py", title="Maintenance", icon="🛠️"),
    st.Page("pages/simulator.py", title="Simulator", icon="🎛️"),
    st.Page("pages/reports.py", title="Reports", icon="📄"),
    st.Page("pages/settings.py", title="Settings", icon="⚙️"),
]

current_page = st.navigation(pages, position="hidden")

with st.sidebar:
    st.markdown(
        f"""
        <div class="fm-sidebar-brand">
            <div class="fm-sidebar-logo">⚡ {APP_NAME}</div>
            <div class="fm-sidebar-desc">{APP_SUBTITLE}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sim_running = st.session_state.get("sim_running", True)
    sim_badge = badge_html("SIM LIVE", "green") if sim_running else badge_html("SIM PAUSED", "amber")
    st.markdown(
        f"""
        <div class="fm-card" style="padding:10px 12px; margin-bottom:12px;">
            <div class="fm-kpi-label" style="margin-bottom:4px;">System Connection</div>
            <div style="font-size:0.78rem; color:#F1F5F9; display:flex; justify-content:space-between; margin-bottom:4px;">
                <span>SQLite + ML Engine</span>
                {badge_html("ONLINE", "cyan")}
            </div>
            <div style="font-size:0.78rem; color:#F1F5F9; display:flex; justify-content:space-between;">
                <span>IoT Telemetry</span>
                {sim_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if has_permission(user, "control_simulator"):
        toggle_lbl = "⏸ Pause Telemetry" if sim_running else "▶ Resume Telemetry"
        if st.button(toggle_lbl, width="stretch", key="sidebar_sim_toggle_btn"):
            st.session_state["sim_running"] = not sim_running
            st.rerun()

    st.markdown('<div class="fm-kpi-label" style="margin-left:2px;">Navigation</div>', unsafe_allow_html=True)
    for p in pages:
        st.page_link(p, label=p.title, icon=p.icon, width="stretch")

    st.divider()

    role_tone = {
        "admin": "cyan",
        "manager": "green",
        "technician": "amber",
        "viewer": "grey",
    }.get(user["role"], "grey")

    st.markdown(
        f"""
        <div class="fm-card" style="padding:10px 12px; margin-bottom:8px;">
            <div class="fm-kpi-label" style="margin-bottom:4px;">Active Operator</div>
            <div style="font-size:0.86rem; font-weight:700; color:#F1F5F9;">{user['full_name']}</div>
            <div style="margin-top:4px; display:flex; align-items:center; justify-content:space-between;">
                <span style="font-size:0.75rem; color:#94A3B8;">@{user['username']}</span>
                {badge_html(user['role'].upper(), role_tone)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Sign Out", width="stretch", key="sidebar_logout_btn"):
        st.session_state["user"] = None
        st.session_state["demo_active"] = False
        st.rerun()

    st.markdown(
        f"""
        <div style="font-size:0.72rem; color:#64748B; text-align:center; margin-top:8px;">
            BharatShild v{APP_VERSION} · Research Prototype (Simulated Data)
        </div>
        """,
        unsafe_allow_html=True,
    )

current_page.run()
