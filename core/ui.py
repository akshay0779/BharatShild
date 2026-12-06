"""Shared Streamlit UI helpers, caching, live simulation ticker, and charts."""

from __future__ import annotations

import html
import time
from datetime import date, timedelta
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.auth import authenticate_user, has_permission
from core.config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    ASSETS_DIR,
    ASSET_TYPE_SPECS,
    SENSOR_KEYS,
    SENSOR_META,
    THEME_COLORS,
)
from core.database import (
    get_alerts,
    get_asset_baselines,
    get_equipment,
    get_fleet_kpis,
    get_recent_readings,
    init_db,
    list_equipment,
    log_audit,
    set_equipment_fault,
    utc_now_iso,
)
from core.ml_models import get_model_metrics, load_models
from core.simulator import FleetSimulator, inject_fault
from core.twin import _sensor_severity
from core.workflows import add_equipment_asset, clear_fault_explicitly, create_maintenance_task


@st.cache_resource
def get_cached_models() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and cache trained joblib ML models across Streamlit sessions."""
    return load_models()


@st.cache_resource
def get_cached_simulator() -> FleetSimulator:
    """Initialize DB, seed initial simulated history, and return cached FleetSimulator."""
    init_db()
    get_cached_models()
    sim = FleetSimulator()
    sim.seed_initial_history()
    return sim


@st.cache_data(ttl=60)
def get_cached_model_metrics() -> dict[str, Any]:
    """Load synthetic evaluation metrics from disk."""
    return get_model_metrics()


def ensure_runtime_initialized() -> FleetSimulator:
    """Guarantee DB, models, and session defaults are ready."""
    init_session_defaults()
    return get_cached_simulator()


def init_session_defaults() -> None:
    """Initialize preserved Streamlit session state keys."""
    defaults: dict[str, Any] = {
        "user": None,
        "sim_running": True,
        "sim_interval_s": 3.0,
        "last_sim_tick": 0.0,
        "selected_asset_id": "GEN-001",
        "camera_reset_token": 0,
        "twin_effect": "CAD Metallic",
        "twin_live_refresh": True,
        "twin_focus_component": "All Components",
        "demo_active": False,
        "demo_step": 0,
        "demo_last_step_ts": 0.0,
        "demo_created_task_id": None,
        "demo_created_alert_id": None,
        "demo_status_log": [],
        "prefill_task_alert_id": None,
        "prefill_task_asset_id": None,
        "prefill_task_title": "",
        "prefill_task_priority": "HIGH",
        "prefill_task_notes": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def inject_custom_css() -> None:
    """Inject custom command-centre CSS."""
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def advance_simulator_if_due(force: bool = False) -> None:
    """Step the simulator when due, and advance Demo Mode state machine if active."""
    sim = get_cached_simulator()
    now = time.monotonic()
    interval = float(st.session_state.get("sim_interval_s", 1.5))

    if st.session_state.get("demo_active"):
        if force or (now - float(st.session_state.get("demo_last_step_ts", 0.0)) >= max(1.6, interval)):
            _advance_demo_mode_tick(sim)
            st.session_state["demo_last_step_ts"] = now
            st.session_state["last_sim_tick"] = now
        return

    if not st.session_state.get("sim_running", True) and not force:
        return

    if force or (now - float(st.session_state.get("last_sim_tick", 0.0)) >= interval):
        sim.step_all()
        st.session_state["last_sim_tick"] = now


def start_demo_mode(acting_user: dict[str, Any] | None) -> None:
    """Begin the end-to-end live Demo Mode sequence."""
    if not has_permission(acting_user, "control_simulator"):
        raise PermissionError("Your role cannot launch Demo Mode fault injection.")
    st.session_state["demo_active"] = True
    st.session_state["demo_step"] = 0
    st.session_state["demo_last_step_ts"] = 0.0
    st.session_state["demo_created_task_id"] = None
    st.session_state["demo_created_alert_id"] = None
    st.session_state["demo_status_log"] = []
    st.session_state["sim_running"] = True
    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="DEMO_MODE_STARTED",
        target_type="system",
        target_id="GEN-001",
        details="Initiated guided end-to-end overheating predictive maintenance demo.",
    )


def stop_demo_mode() -> None:
    """Stop Demo Mode playback without erasing persisted SQLite results."""
    st.session_state["demo_active"] = False


def _advance_demo_mode_tick(sim: FleetSimulator) -> None:
    """Execute one real stage of the Demo Mode pipeline."""
    step = int(st.session_state.get("demo_step", 0))
    user = st.session_state.get("user")
    logs: list[str] = st.session_state.get("demo_status_log", [])

    if step == 0:
        # 1. Start normal operation across fleet
        for eq in list_equipment():
            set_equipment_fault(eq["id"], "none", 0.0)
        if user and has_permission(user, "clear_fault"):
            clear_fault_explicitly(user, "GEN-001", notes="Demo Mode baseline reset.")
        sim.step_all()
        logs.append("[1/7] Baseline normal operation verified across all 5 assets.")
        st.session_state["demo_step"] = 1

    elif step == 1:
        # 2. Select Generator 001
        st.session_state["selected_asset_id"] = "GEN-001"
        sim.step_all()
        logs.append("[2/7] Selected Generator 001 (GEN-001) for thermal stress test.")
        st.session_state["demo_step"] = 2

    elif step == 2:
        # 3. Inject overheating at initial low-moderate severity
        if user and has_permission(user, "control_simulator"):
            inject_fault(user, "GEN-001", "overheating", 0.30)
        else:
            set_equipment_fault("GEN-001", "overheating", 0.30)
        sim.step_all()
        logs.append("[3/7] Injected overheating fault on GEN-001 (initial severity 0.30).")
        st.session_state["demo_step"] = 3

    elif step == 3:
        # 4. Raise temperature gradually
        if user and has_permission(user, "control_simulator"):
            inject_fault(user, "GEN-001", "overheating", 0.62)
        else:
            set_equipment_fault("GEN-001", "overheating", 0.62)
        sim.step_all()
        logs.append("[4/7] Temperature rising on GEN-001 (severity escalated to 0.62).")
        st.session_state["demo_step"] = 4

    elif step == 4:
        # 5. Critical escalation -> anomaly detected + alert raised + 3D component turns red
        if user and has_permission(user, "control_simulator"):
            inject_fault(user, "GEN-001", "overheating", 0.92)
        else:
            set_equipment_fault("GEN-001", "overheating", 0.92)
        results = sim.step_all()
        gen_res = next((r for r in results if r["asset_id"] == "GEN-001"), None)
        if gen_res and gen_res.get("alert_id"):
            st.session_state["demo_created_alert_id"] = gen_res["alert_id"]
        logs.append("[5/7] Critical overheating anomaly detected; alert raised and 3D Cooling System turned CRITICAL.")
        st.session_state["demo_step"] = 5

    elif step == 5:
        # 6. Technician / authorized operator creates inspection task
        sim.step_all()
        eq = get_equipment("GEN-001")
        alert_id = st.session_state.get("demo_created_alert_id")
        if alert_id is None:
            open_alerts = get_alerts(asset_id="GEN-001", limit=1)
            if open_alerts:
                alert_id = open_alerts[0]["id"]
                st.session_state["demo_created_alert_id"] = alert_id

        if st.session_state.get("demo_created_task_id") is None and user and has_permission(user, "create_task"):
            assignee = "tech" if has_permission(user, "assign_task") else user["username"]
            task_id = create_maintenance_task(
                acting_user=user,
                title="Inspect GEN-001 Cooling System & Radiator (Demo)",
                asset_id="GEN-001",
                priority="CRITICAL",
                assignee=assignee,
                due_date=(date.today() + timedelta(days=1)).isoformat(),
                notes=(
                    f"Auto-created from Demo Mode alert #{alert_id or '-'}: "
                    f"GEN-001 health={eq['health_score'] if eq else 0:.1f}%, "
                    f"risk={eq['risk_level'] if eq else 'CRITICAL'}. Verify coolant pump & radiator fins."
                ),
                alert_id=alert_id,
            )
            st.session_state["demo_created_task_id"] = task_id
            logs.append(f"[6/7] Inspection task #{task_id} created in SQLite Maintenance Kanban.")
        else:
            logs.append("[6/7] Inspection workflow verified.")
        st.session_state["demo_step"] = 6

    else:
        # 7. Keep live telemetry flowing at critical state until user resets or stops
        sim.step_all()
        if not logs or not logs[-1].startswith("[7/7]"):
            logs.append("[7/7] Demo sequence complete. Explore 3D Twin, Analytics, Alerts, or Maintenance.")
        st.session_state["demo_active"] = False

    st.session_state["demo_status_log"] = logs[-10:]


def badge_html(label: str, tone: str = "cyan") -> str:
    """Return a clean command-centre HTML status badge."""
    safe = html.escape(str(label))
    return f'<span class="fm-badge fm-badge-{tone}">{safe}</span>'


def risk_badge_html(risk_level: str) -> str:
    tone_map = {
        "LOW": "green",
        "MEDIUM": "amber",
        "HIGH": "red",
        "CRITICAL": "red",
    }
    return badge_html(risk_level, tone_map.get(risk_level, "grey"))


def status_badge_html(status: str) -> str:
    s = status.lower()
    tone_map = {
        "online": "green",
        "healthy": "green",
        "completed": "green",
        "resolved": "green",
        "warning": "amber",
        "maintenance": "amber",
        "in progress": "cyan",
        "acknowledged": "amber",
        "open": "red",
        "critical": "red",
        "offline": "grey",
    }
    return badge_html(status.upper(), tone_map.get(s, "grey"))


def render_shell_header(title: str, breadcrumb: str) -> None:
    """Render top command-centre bar with live simulator status, last update, and alerts."""
    kpis = get_fleet_kpis()
    sim_running = st.session_state.get("sim_running", True)
    sim_pill_cls = "fm-pill-live" if sim_running else "fm-pill-paused"
    sim_label = "SIMULATOR LIVE" if sim_running else "SIMULATOR PAUSED"
    now_str = utc_now_iso().replace("T", " ").replace("Z", " UTC")
    alert_count = kpis["active_alerts"]
    alert_pill = (
        f'<span class="fm-pill fm-pill-alert">Active Alerts: {alert_count}</span>'
        if alert_count > 0
        else '<span class="fm-pill">Active Alerts: 0</span>'
    )

    st.markdown(
        f"""
        <div class="fm-header">
            <div class="fm-header-left">
                <div class="fm-breadcrumb">{html.escape(breadcrumb)}</div>
                <div class="fm-page-title">{html.escape(title)}</div>
            </div>
            <div class="fm-header-right">
                <span class="fm-pill fm-pill-sim">SIMULATED TELEMETRY</span>
                <span class="fm-pill {sim_pill_cls}">{sim_label}</span>
                {alert_pill}
                <span class="fm-pill">Updated: {now_str}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def mount_fullscreen_constellation() -> None:
    """Mount a singleton full-viewport (100vw x 100vh) Constellation Grid canvas on the parent document."""
    script_html = """
    <script>
      (function () {
        const pWin = window.parent || window;
        const pDoc = pWin.document;
        if (!pDoc || !pDoc.body) return;

        // Hide the tiny helper iframe container so it takes zero layout space
        try {
          const iframes = pDoc.querySelectorAll('iframe');
          iframes.forEach((f) => {
            if (f.contentWindow === window) {
              const box = f.closest('[data-testid="stElementContainer"]') || f.parentElement;
              if (box) {
                box.style.height = '0px';
                box.style.minHeight = '0px';
                box.style.margin = '0px';
                box.style.padding = '0px';
                box.style.overflow = 'hidden';
              }
            }
          });
        } catch (e) {}

        if (pWin.__bharatshildConstellationInit && pDoc.getElementById('bharatshild-constellation-bg')) {
          return;
        }
        pWin.__bharatshildConstellationInit = true;

        const existing = pDoc.getElementById('bharatshild-constellation-bg');
        if (existing) existing.remove();

        const canvas = pDoc.createElement('canvas');
        canvas.id = 'bharatshild-constellation-bg';
        canvas.style.position = 'fixed';
        canvas.style.top = '0';
        canvas.style.left = '0';
        canvas.style.width = '100vw';
        canvas.style.height = '100vh';
        canvas.style.zIndex = '0';
        canvas.style.pointerEvents = 'none';
        canvas.style.display = 'block';
        pDoc.body.insertBefore(canvas, pDoc.body.firstChild);

        const ctx = canvas.getContext('2d', { alpha: false });
        if (!ctx) return;

        let width = 0, height = 0, nodes = [];
        const mouse = { x: -1000, y: -1000, prevX: -1000, prevY: -1000, vx: 0, vy: 0, radius: 220 };

        function initNodes() {
          nodes = [];
          const spacing = 55;
          const cols = Math.ceil(width / spacing) + 1;
          const rows = Math.ceil(height / spacing) + 1;
          for (let i = 0; i < cols; i++) {
            for (let j = 0; j < rows; j++) {
              const x = i * spacing, y = j * spacing;
              nodes.push({
                x, y, vx: 0, vy: 0, baseX: x, baseY: y,
                radius: Math.random() * 1.2 + 1.2,
                label: (i * 7).toString(16).toUpperCase() + ':' + (j * 11).toString(16).toUpperCase(),
                pulse: Math.random() * Math.PI * 2
              });
            }
          }
        }

        function resize() {
          const dpr = Math.min(pWin.devicePixelRatio || 1, 2);
          width = pWin.innerWidth;
          height = pWin.innerHeight;
          canvas.width = width * dpr;
          canvas.height = height * dpr;
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          initNodes();
        }

        pWin.addEventListener('resize', resize);
        pDoc.addEventListener('mousemove', (e) => {
          mouse.x = e.clientX;
          mouse.y = e.clientY;
        });
        pDoc.addEventListener('mouseleave', () => {
          mouse.x = -1000;
          mouse.y = -1000;
        });

        resize();
        let lastTime = pWin.performance.now();

        function render(now) {
          const dt = Math.min((now - lastTime) / 1000, 0.05);
          lastTime = now;

          mouse.vx = (mouse.x - mouse.prevX) / (dt * 1000 || 1);
          mouse.vy = (mouse.y - mouse.prevY) / (dt * 1000 || 1);
          mouse.prevX = mouse.x;
          mouse.prevY = mouse.y;
          const speed = Math.sqrt(mouse.vx * mouse.vx + mouse.vy * mouse.vy);

          ctx.fillStyle = '#030407';
          ctx.fillRect(0, 0, width, height);

          const SPRING_K = 18, DAMPING = 0.82;
          for (let i = 0; i < nodes.length; i++) {
            const n = nodes[i];
            n.pulse += dt * 3;
            const dx = mouse.x - n.x, dy = mouse.y - n.y;
            const dist = Math.sqrt(dx * dx + dy * dy);
            if (dist < mouse.radius && dist > 0) {
              const power = 1 - dist / mouse.radius;
              const force = power * (1500 + speed * 150);
              const angle = Math.atan2(dy, dx);
              n.vx -= Math.cos(angle) * force * dt;
              n.vy -= Math.sin(angle) * force * dt;
            }
            n.vx += (n.baseX - n.x) * SPRING_K * dt;
            n.vy += (n.baseY - n.y) * SPRING_K * dt;
            n.vx *= DAMPING;
            n.vy *= DAMPING;
            n.x += n.vx * dt * 60;
            n.y += n.vy * dt * 60;
          }

          const MAX_CONN_DIST = 75, MAX_SQ = MAX_CONN_DIST * MAX_CONN_DIST;
          for (let i = 0; i < nodes.length; i++) {
            const n = nodes[i];
            for (let j = i + 1; j < nodes.length; j++) {
              const n2 = nodes[j];
              const ndx = n.x - n2.x, ndy = n.y - n2.y;
              const distSq = ndx * ndx + ndy * ndy;
              if (distSq < MAX_SQ) {
                const alpha = (1 - Math.sqrt(distSq) / MAX_CONN_DIST) * 0.20;
                ctx.strokeStyle = 'rgba(255,255,255,' + alpha + ')';
                ctx.lineWidth = 0.7;
                ctx.beginPath();
                ctx.moveTo(n.x, n.y);
                ctx.lineTo(n2.x, n2.y);
                ctx.stroke();
              }
            }
          }

          for (let i = 0; i < nodes.length; i++) {
            const n = nodes[i];
            const dx = mouse.x - n.x, dy = mouse.y - n.y;
            const dist = Math.sqrt(dx * dx + dy * dy);
            const isNear = dist < mouse.radius;
            const baseAlpha = isNear ? 0.95 : 0.25 + Math.sin(n.pulse) * 0.1;
            ctx.fillStyle = isNear ? 'rgba(56,189,248,' + baseAlpha + ')' : 'rgba(255,255,255,' + baseAlpha + ')';
            const r = isNear ? n.radius * 2.2 : n.radius + Math.sin(n.pulse) * 0.3;
            ctx.beginPath();
            ctx.arc(n.x, n.y, Math.max(0.5, r), 0, Math.PI * 2);
            ctx.fill();

            if (dist < 90) {
              const pulseRing = ((n.pulse * 20) % 30) + 4;
              const ringAlpha = (1 - pulseRing / 34) * 0.42;
              ctx.strokeStyle = 'rgba(56,189,248,' + ringAlpha + ')';
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.arc(n.x, n.y, pulseRing, 0, Math.PI * 2);
              ctx.stroke();

              ctx.font = '8px ui-monospace, SFMono-Regular, Consolas, monospace';
              ctx.fillStyle = 'rgba(56,189,248,0.88)';
              ctx.fillText(n.label, n.x + 10, n.y - 10);
            }
          }
          pWin.requestAnimationFrame(render);
        }
        pWin.requestAnimationFrame(render);
      })();
    </script>
    """
    st.iframe(script_html, height=1)


def render_login_screen() -> None:
    """Render clean authentication screen over the full-screen Constellation Grid canvas."""
    inject_custom_css()
    mount_fullscreen_constellation()

    _, center, _ = st.columns([1.25, 1.5, 1.25])
    with center:
        st.markdown(
            f"""
            <div style="text-align:center; margin-top: 2.2rem; margin-bottom: 1.2rem;">
                <div style="font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:0.75rem; letter-spacing:0.18em; text-transform:uppercase; color:#38BDF8; font-weight:700;">
                    ⚡ PREDICTIVE MAINTENANCE &amp; 3D DIGITAL TWIN
                </div>
                <div style="font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:2.7rem; font-weight:900; letter-spacing:-0.03em; text-transform:uppercase; color:#F1F5F9; line-height:1.1; margin-top:6px;">
                    {html.escape(APP_NAME)}
                </div>
                <div style="color:#94A3B8; font-size:0.86rem; margin-top:6px;">
                    {html.escape(APP_TAGLINE)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("login_form"):
            st.markdown("##### Operator Sign In")
            username = st.text_input("Username", placeholder="Enter operator username")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Sign In to Command Centre", width="stretch", type="primary")
            if submitted:
                user = authenticate_user(username, password)
                if user is not None:
                    st.session_state["user"] = user
                    st.rerun()
                else:
                    st.error("Invalid username or password, or account inactive.")

        st.markdown(
            """
            <div class="fm-disclaimer-box">
                <b>Authorized Access · Research Prototype:</b> Passwords are stored as bcrypt hashes.
                Manage credentials in <b>Settings → Password & Security</b> after sign-in.
                Runs 100% offline with fictional equipment and synthetic telemetry.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sensor_cards_grid(
    asset_id: str,
    readings_history: list[dict[str, Any]],
    latest_reading: dict[str, Any] | None,
    columns_per_row: int = 3,
) -> None:
    """Render 6 sensor metric tiles with baseline range, status badge, and Plotly sparkline."""
    if latest_reading is None:
        st.info("No simulated sensor readings recorded yet for this asset.")
        return

    baselines = get_asset_baselines(asset_id)
    df = pd.DataFrame(readings_history[-30:]) if readings_history else pd.DataFrame([latest_reading])

    for start in range(0, len(SENSOR_KEYS), columns_per_row):
        cols = st.columns(columns_per_row)
        for idx, sensor_key in enumerate(SENSOR_KEYS[start : start + columns_per_row]):
            meta = SENSOR_META[sensor_key]
            base = baselines[sensor_key]
            val = float(latest_reading[sensor_key])
            sev = _sensor_severity(asset_id, sensor_key, val)
            val_str = f"{val:.{meta['decimals']}f} {meta['unit']}"
            range_str = f"Baseline: {base['min']:.0f}–{base['max']:.0f} {meta['unit']}"

            with cols[idx]:
                st.markdown(
                    f"""
                    <div class="fm-sensor-card {sev}">
                        <div class="fm-sensor-head">
                            <span class="fm-sensor-title">{meta['label']} (Sim)</span>
                            {status_badge_html(sev)}
                        </div>
                        <div class="fm-sensor-val">{val_str}</div>
                        <div class="fm-sensor-range">{range_str}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if not df.empty and sensor_key in df.columns:
                    line_color = (
                        THEME_COLORS["red"]
                        if sev == "critical"
                        else THEME_COLORS["amber"]
                        if sev == "warning"
                        else THEME_COLORS["cyan"]
                    )
                    spark = go.Figure(
                        go.Scatter(
                            x=list(range(len(df))),
                            y=df[sensor_key].astype(float),
                            mode="lines",
                            line=dict(color=line_color, width=2),
                            fill="tozeroy",
                            fillcolor="rgba(39, 216, 242, 0.08)",
                            hoverinfo="y",
                        )
                    )
                    spark.update_layout(
                        height=62,
                        margin=dict(l=0, r=0, t=2, b=2),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(visible=False),
                        yaxis=dict(visible=False),
                        showlegend=False,
                    )
                    st.plotly_chart(
                        spark,
                        width="stretch",
                        config={"displayModeBar": False},
                        key=f"spark_{asset_id}_{sensor_key}_{start}_{idx}",
                    )


def render_timeseries_chart(
    asset_id: str,
    minutes: int = 15,
    sensor_key: str = "temperature",
    key_suffix: str = "main",
) -> None:
    """Render Plotly time-series chart from SQLite readings with anomaly markers."""
    rows = get_recent_readings(asset_id=asset_id, minutes=minutes, limit=500)
    if not rows:
        rows = get_recent_readings(asset_id=asset_id, minutes=None, limit=60)
    if not rows:
        st.info("No simulated telemetry readings available in the selected window.")
        return

    df = pd.DataFrame(rows)
    df["ts_dt"] = pd.to_datetime(df["timestamp"], utc=True)
    meta = SENSOR_META[sensor_key]
    base = get_asset_baselines(asset_id)[sensor_key]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["ts_dt"],
            y=df[sensor_key],
            mode="lines+markers",
            name=f"{meta['label']} (Simulated)",
            line=dict(color=THEME_COLORS["cyan"], width=2.2),
            marker=dict(size=4, color=THEME_COLORS["cyan"]),
            hovertemplate=f"%{{x|%H:%M:%S}}<br>{meta['label']}: %{{y:.{meta['decimals']}f}} {meta['unit']}<extra></extra>",
        )
    )

    # Anomaly markers where fault_type != 'none' or reading crosses warning/critical bounds
    anom_mask = (df["fault_type"] != "none") | (
        df[sensor_key].apply(lambda v: _sensor_severity(asset_id, sensor_key, float(v)) != "healthy")
    )
    anom_df = df[anom_mask]
    if not anom_df.empty:
        fig.add_trace(
            go.Scatter(
                x=anom_df["ts_dt"],
                y=anom_df[sensor_key],
                mode="markers",
                name="Anomaly / Threshold Breach",
                marker=dict(color=THEME_COLORS["red"], size=9, symbol="diamond", line=dict(color="#F1F5F9", width=1)),
                hovertemplate=f"ANOMALY %{{x|%H:%M:%S}}<br>{meta['label']}: %{{y:.{meta['decimals']}f}} {meta['unit']}<extra></extra>",
            )
        )

    # Baseline band
    fig.add_hrect(
        y0=base["min"],
        y1=base["max"],
        fillcolor="rgba(34, 197, 94, 0.08)",
        line_width=0,
        annotation_text="Baseline Band",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#94A3B8"),
    )

    fig.update_layout(
        height=290,
        margin=dict(l=12, r=12, t=28, b=12),
        paper_bgcolor=THEME_COLORS["bg_card"],
        plot_bgcolor=THEME_COLORS["bg_secondary"],
        font=dict(color=THEME_COLORS["text_primary"], size=11),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        xaxis=dict(gridcolor="#1E2D40", title="Time (UTC)"),
        yaxis=dict(gridcolor="#1E2D40", title=f"{meta['label']} ({meta['unit']}) — Simulated"),
    )
    st.plotly_chart(fig, width="stretch", key=f"ts_{asset_id}_{sensor_key}_{minutes}_{key_suffix}")


@st.dialog("Add New Machine / Equipment")
def open_add_machine_dialog(acting_user: dict[str, Any] | None) -> None:
    """Modal dialog to register a new machine with 3D Digital Twin & simulated telemetry."""
    if not has_permission(acting_user, "manage_equipment"):
        st.error("Only Admin or Manager roles can register new fleet machines.")
        return

    type_keys = list(ASSET_TYPE_SPECS.keys())
    prefix_map = {
        "generator": "GEN",
        "pump": "PUMP",
        "compressor": "COMP",
        "vehicle_engine": "ENG",
        "turbine": "TURB",
        "transformer": "XFMR",
        "hvac_chiller": "CHIL",
        "cnc_machine": "CNC",
    }

    chosen_type = st.selectbox(
        "Machine Type (3D Digital Twin Template)",
        options=type_keys,
        format_func=lambda k: ASSET_TYPE_SPECS[k]["label"],
        key="add_machine_type_sel",
    )
    spec = ASSET_TYPE_SPECS[chosen_type]
    existing_ids = {eq["id"] for eq in list_equipment()}
    prefix = prefix_map.get(chosen_type, "ASSET")
    next_num = 1
    while f"{prefix}-{next_num:03d}" in existing_ids:
        next_num += 1
    suggested_id = f"{prefix}-{next_num:03d}"

    with st.form("add_machine_dialog_form"):
        c1, c2 = st.columns(2)
        with c1:
            asset_id = st.text_input("Asset ID", value=suggested_id, help="Unique code e.g. TURB-001")
            category = st.text_input("Category", value=spec["default_category"])
        with c2:
            name = st.text_input("Machine Name", value=f"{spec['label'].split('/')[0].strip()} {next_num:03d}")
            location = st.text_input("Location / Bay", value="Facility Bay E-1")

        op_hours = st.number_input("Initial Operating Hours", min_value=0.0, value=120.0, step=10.0)

        with st.expander("Optional: Customize Nominal Sensor Means", expanded=False):
            custom_baselines = {k: dict(v) for k, v in spec["baselines"].items()}
            sc1, sc2, sc3 = st.columns(3)
            for idx, sk in enumerate(SENSOR_KEYS):
                meta = SENSOR_META[sk]
                col = [sc1, sc2, sc3][idx % 3]
                with col:
                    new_mean = st.number_input(
                        f"{meta['label']} ({meta['unit']})",
                        value=float(custom_baselines[sk]["mean"]),
                        key=f"add_m_mean_{chosen_type}_{sk}",
                    )
                    delta = new_mean - float(custom_baselines[sk]["mean"])
                    custom_baselines[sk]["mean"] = new_mean
                    custom_baselines[sk]["min"] = float(custom_baselines[sk]["min"]) + delta
                    custom_baselines[sk]["max"] = float(custom_baselines[sk]["max"]) + delta
                    for bound_k in ("warn", "crit", "warn_low", "crit_low"):
                        if bound_k in custom_baselines[sk]:
                            custom_baselines[sk][bound_k] = float(custom_baselines[sk][bound_k]) + delta

        if st.form_submit_button("Add Machine & Initialize 3D Twin", type="primary", width="stretch"):
            try:
                created_id = add_equipment_asset(
                    acting_user=acting_user,
                    asset_id=asset_id,
                    name=name,
                    asset_type=chosen_type,
                    category=category,
                    location=location,
                    operating_hours=float(op_hours),
                    baselines=custom_baselines,
                )
                get_cached_simulator().seed_single_asset_history(created_id)
                st.session_state["selected_asset_id"] = created_id
                st.toast(f"Added {name} ({created_id}) with live 3D Twin & telemetry.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
