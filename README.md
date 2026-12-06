# BharatShild

**Intelligent Predictive Maintenance and 3D Digital Twin Platform**  
*"Predict Failures. Prevent Downtime. Improve Readiness."*

> **Research & Demonstration Prototype Disclaimer:** BharatShild runs 100% offline using fictional industrial/mobile equipment and synthetic telemetry. Reported ML precision, recall, F1, confusion matrices, experimental RUL horizons, and downtime-avoided estimates are for research demonstration and maintenance decision support only. No real-world or military validation is claimed.

---

## Architecture & Project Structure

```text
fleetmind-ai/
├── app.py                     # Streamlit multipage command-centre shell & login gate
├── requirements.txt           # Pinned Python 3.10+ dependencies
├── README.md                  # Setup, demo logins, presentation script & MQTT guide
├── .streamlit/config.toml       # Dark command-centre theme config
├── assets/style.css           # Custom technical dark UI styling
├── core/
│   ├── config.py              # Asset baselines, sensor ranges, fault signatures, colors
│   ├── database.py            # SQLite schema (9 tables), indexes, WAL mode, queries
│   ├── auth.py                # bcrypt authentication & backend-enforced RBAC
│   ├── simulator.py           # Multi-asset IoT telemetry simulator + fault injection
│   ├── ml_models.py           # Isolation Forest + Random Forest + experimental RUL
│   ├── twin.py                # Interactive Plotly Mesh3d/Scatter3d 3D digital twins
│   ├── workflows.py           # Maintenance tasks, alerts, explicit fault-clear & audit log
│   ├── reports.py             # CSV & ReportLab PDF export builders
│   └── ui.py                  # Shared UI shell, st.fragment ticker, Demo Mode & charts
├── pages/
│   ├── dashboard.py           # Fleet KPIs, asset cards, availability & live trends
│   ├── digital_twin.py        # 3-column 3D Digital Twin view + component health
│   ├── analytics.py           # Risk gauge, RUL, explainability & held-out model metrics
│   ├── alerts.py              # Severity filters, AI explanation & prefilled task dispatch
│   ├── maintenance.py         # Kanban board, spare parts, history & explicit fault clear
│   ├── simulator.py           # 5-asset fault injection control room & Guided Demo Mode
│   ├── reports.py             # CSV & PDF report downloads
│   └── settings.py            # Simulator interval, ML retraining, RBAC users & audit logs
├── models/                    # Saved joblib bundles (anomaly_model.joblib, failure_model.joblib)
├── data/
│   ├── raw/                   # Synthetic telemetry dataset CSV
│   └── processed/             # Normalized feature dataset CSV
└── tests/                     # Pytest unit, ML, workflow, and AppTest integration suite
```

---

## Quick Start (One-Command Offline Run)

1. Activate or use the virtual environment and install pinned packages (if not already installed):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Launch the application offline with one command (first run automatically initializes SQLite `data/fleetmind.db`, trains and saves `models/*.joblib`, and seeds initial simulated telemetry):
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

3. Run the automated test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

---

## Demo Accounts (Hashed with `bcrypt`)

| Username  | Password     | Role         | Backend-Enforced Permissions |
|-----------|--------------|--------------|------------------------------|
| `admin`   | `admin123`   | `admin`      | Full control, user management, settings, simulator, tasks, reports |
| `manager` | `manager123` | `manager`    | View fleet, manage & assign tasks, alerts, simulator, reports |
| `tech`    | `tech123`    | `technician` | View equipment, create & update tasks, clear faults, simulator, reports |
| `viewer`  | `viewer123`  | `viewer`     | Read-only monitoring & CSV/PDF report exports |

---

## Presentation Script for Live Demo

1. **Introduction & Login (0:30):** Open BharatShild and highlight the dark command-centre UI. Note the *Research Prototype / Simulated Telemetry* banner and sign in as `admin` (`admin123`).
2. **Fleet Dashboard (1:00):** Review the 6 live KPI cards (Total Assets, Online, Active Alerts, Avg Fleet Health, Readiness, Open Tasks), asset cards for all 5 units (`GEN-001`, `GEN-002`, `PUMP-001`, `COMP-001`, `ENG-001`), and real-time SQLite time-series charts with `1 / 5 / 15 / 60 min` filters.
3. **3D Digital Twin Inspection (1:30):** Click **Open Twin (GEN-001)** to view the 7-component interactive Plotly 3D generator (`Base Frame`, `Engine Block`, `Alternator`, `Exhaust Pipe`, `Fuel Tank`, `Control Panel`, `Cooling System`). Rotate, zoom, hover components for live sensor readings, and demonstrate **Reset 3D Camera**. Switch briefly to `PUMP-001` or `COMP-001` to show distinct 3D models.
4. **Guided Demo Mode (2:00):** Navigate to **Simulator** and click **▶ Run Guided Demo Mode**. Watch the automated pipeline:
   - Baseline normal operation across all 5 assets
   - Selecting `Generator 001` (`GEN-001`)
   - Injecting `overheating` and ramping severity gradually (`0.30 -> 0.62 -> 0.92`)
   - Isolation Forest detecting the anomaly and Random Forest escalating risk to `CRITICAL`
   - Alert raised in SQLite, 3D `Cooling System` turning **red** with an alert diamond marker, AI explanation displayed, and an inspection task automatically created.
5. **AI Explainability & Alert Triage (1:30):** Open **Analytics** to inspect the failure risk gauge, experimental RUL with uncertainty bounds, held-out synthetic model metrics (Precision, Recall, F1, Confusion Matrix), and **"Why did AI flag this as anomalous?"** deviation table. Then open **Alerts** to review the suggested inspection and task dispatch workflow.
6. **Maintenance Kanban & Explicit Fault Clearance (1:30):** Open **Maintenance**, move the inspection task from `Open -> In Progress -> Completed`, and point out that completing the task logs `maintenance_history` **without** auto-clearing the equipment fault. Click **Clear Fault (GEN-001)** to explicitly restore normal operation and record the audit trail.
7. **Reports & RBAC Verification (1:00):** Open **Reports** to export a PDF fleet report and CSV bundle (noting *Downtime Avoided* is explicitly labelled an illustrative estimate). Optionally sign out and sign in as `viewer` (`viewer123`) to show read-only enforcement.

---

## Short Future MQTT Integration Guide

To replace or supplement `core/simulator.py` with live industrial IoT telemetry over MQTT in a future phase:

1. **Broker & Topic Convention:** Publish JSON payloads from edge gateways to `fleetmind/v1/telemetry/<asset_id>` (e.g., `fleetmind/v1/telemetry/GEN-001`) containing `timestamp`, `temperature`, `vibration`, `pressure`, `oil_level`, `rpm`, and `current_load`.
2. **Ingestion Worker:** Add a lightweight `paho-mqtt` subscriber daemon (`core/mqtt_ingest.py`) that validates incoming payloads against `core.config.SENSOR_KEYS`, inserts rows via `core.database.insert_sensor_reading(..., is_simulated=False)`, runs `core.ml_models.evaluate_reading(...)`, and calls `insert_prediction_and_update_asset(...)` + `create_or_update_anomaly_event(...)`.
3. **Zero UI Rework:** Because all Dashboard, 3D Digital Twin, Analytics, Alerts, and Report pages read directly from SQLite (`sensor_readings`, `predictions`, `anomaly_events`, `equipment`), switching the UI from simulated mode to live MQTT ingestion only requires pausing the in-app simulator (`sim_running = False`) and labeling real streams with `is_simulated=0`.
