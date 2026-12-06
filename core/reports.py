"""CSV and PDF report generation for FLEETMIND AI."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from core.auth import require_permission
from core.config import APP_NAME, APP_TAGLINE, APP_VERSION
from core.database import (
    get_alerts,
    get_fleet_kpis,
    get_maintenance_history,
    get_maintenance_tasks,
    get_recent_predictions,
    list_equipment,
    log_audit,
    utc_now_iso,
)


def compute_illustrative_downtime_avoided(
    alerts: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Compute an illustrative downtime-avoided estimate from resolved alerts and completed tasks.
    Explicitly marked as an illustrative estimate for research demonstration only.
    """
    resolved_alerts = sum(1 for a in alerts if a["status"] == "resolved")
    open_or_ack_alerts = sum(1 for a in alerts if a["status"] in ("open", "acknowledged"))
    completed_tasks = sum(1 for t in tasks if t["status"] == "Completed")
    early_interventions = resolved_alerts + completed_tasks
    # Illustrative heuristic: ~3.5 hours per proactive catch (not field-validated)
    estimated_hours = round(early_interventions * 3.5 + len(history) * 1.0, 1)
    return {
        "estimated_hours_avoided": estimated_hours,
        "early_interventions": early_interventions,
        "resolved_alerts": resolved_alerts,
        "active_alerts": open_or_ack_alerts,
        "completed_tasks": completed_tasks,
        "label": "Illustrative Estimate (Not Field-Validated)",
        "note": (
            "Illustrative estimate assuming ~3.5 h unplanned downtime avoided per proactively "
            "resolved alert or completed preventive task and 1.0 h per logged service action. "
            "For research demonstration only."
        ),
    }


def _gather_report_payload(db_path: str | Path | None = None) -> dict[str, Any]:
    kpis = get_fleet_kpis(db_path=db_path)
    equipment = list_equipment(db_path=db_path)
    alerts = get_alerts(limit=200, db_path=db_path)
    predictions = get_recent_predictions(limit=100, db_path=db_path)
    tasks = get_maintenance_tasks(db_path=db_path)
    history = get_maintenance_history(limit=100, db_path=db_path)
    downtime = compute_illustrative_downtime_avoided(alerts, tasks, history)
    task_stats = {
        "open": sum(1 for t in tasks if t["status"] == "Open"),
        "in_progress": sum(1 for t in tasks if t["status"] == "In Progress"),
        "completed": sum(1 for t in tasks if t["status"] == "Completed"),
        "total": len(tasks),
    }
    return {
        "generated_at": utc_now_iso(),
        "kpis": kpis,
        "equipment": equipment,
        "alerts": alerts,
        "predictions": predictions,
        "tasks": tasks,
        "history": history,
        "task_stats": task_stats,
        "downtime": downtime,
    }


def generate_fleet_csv(
    acting_user: dict[str, Any] | None,
    section: str = "summary",
    db_path: str | Path | None = None,
) -> bytes:
    """Export fleet report data as UTF-8 CSV bytes (RBAC enforced)."""
    require_permission(acting_user, "export_reports")
    payload = _gather_report_payload(db_path=db_path)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([f"{APP_NAME} v{APP_VERSION} - Predictive Maintenance Report (Simulated Telemetry)"])
    writer.writerow(["Generated At (UTC)", payload["generated_at"]])
    writer.writerow(["Disclaimer", "Research demonstration using synthetic data; not validated for real-world/military certification."])
    writer.writerow([])

    if section in ("summary", "all"):
        kpis = payload["kpis"]
        dt = payload["downtime"]
        ts = payload["task_stats"]
        writer.writerow(["FLEET SUMMARY"])
        writer.writerow(["Metric", "Value", "Notes"])
        writer.writerow(["Total Assets", kpis["total_assets"], ""])
        writer.writerow(["Online Assets", kpis["online_assets"], ""])
        writer.writerow(["Active Alerts", kpis["active_alerts"], ""])
        writer.writerow(["Average Fleet Health (%)", kpis["avg_fleet_health"], "Simulated"])
        writer.writerow(["Fleet Readiness (%)", kpis["readiness_pct"], "Simulated"])
        writer.writerow(["Tasks Open / In Progress / Completed", f"{ts['open']} / {ts['in_progress']} / {ts['completed']}", ""])
        writer.writerow(["Downtime Avoided (Hours)", dt["estimated_hours_avoided"], dt["label"]])
        writer.writerow([])

        writer.writerow(["ASSET HEALTH"])
        writer.writerow(["ID", "Name", "Type", "Status", "Operating Hours", "Health (%)", "Failure Risk", "Risk Level", "Anomaly Score", "Active Fault", "Last Reading (UTC)"])
        for eq in payload["equipment"]:
            writer.writerow([
                eq["id"], eq["name"], eq["asset_type"], eq["status"],
                round(float(eq["operating_hours"]), 2), round(float(eq["health_score"]), 1),
                round(float(eq["failure_risk"]), 3), eq["risk_level"],
                round(float(eq["anomaly_score"]), 3), eq["active_fault"], eq.get("last_reading_at") or "",
            ])
        writer.writerow([])

    if section in ("anomalies", "all"):
        writer.writerow(["ANOMALY & ALERT HISTORY"])
        writer.writerow(["Alert ID", "Timestamp (UTC)", "Asset", "Severity", "Fault Type", "Anomaly Score", "Status", "Affected Sensors", "AI Explanation"])
        for a in payload["alerts"]:
            writer.writerow([
                a["id"], a["timestamp"], a["asset_id"], a["severity"], a["fault_type"],
                round(float(a["anomaly_score"]), 3), a["status"],
                ", ".join(a.get("affected_sensors", [])), a["explanation"],
            ])
        writer.writerow([])

    if section in ("predictions", "all"):
        writer.writerow(["PREDICTION HISTORY (SYNTHETIC MODEL)"])
        writer.writerow(["Prediction ID", "Timestamp (UTC)", "Asset", "Failure Prob", "Risk Level", "Health (%)", "Experimental RUL (h)", "RUL Uncertainty (+/- h)", "Model Version"])
        for p in payload["predictions"]:
            writer.writerow([
                p["id"], p["timestamp"], p["asset_id"],
                round(float(p["failure_probability"]), 3), p["risk_level"],
                round(float(p["health_score"]), 1), p["rul_hours"],
                p["rul_uncertainty_hours"], p["model_version"],
            ])
        writer.writerow([])

    if section in ("maintenance", "all"):
        writer.writerow(["MAINTENANCE TASKS"])
        writer.writerow(["Task ID", "Title", "Asset", "Priority", "Assignee", "Due Date", "Status", "Created At", "Completed At", "Notes"])
        for t in payload["tasks"]:
            writer.writerow([
                t["id"], t["title"], t["asset_id"], t["priority"], t["assignee"],
                t["due_date"], t["status"], t["created_at"], t.get("completed_at") or "", t["notes"],
            ])
        writer.writerow([])
        writer.writerow(["MAINTENANCE HISTORY"])
        writer.writerow(["History ID", "Task ID", "Asset", "Action", "Performed By", "Performed At (UTC)", "Op Hours", "Notes"])
        for h in payload["history"]:
            writer.writerow([
                h["id"], h.get("task_id") or "", h["asset_id"], h["action_type"],
                h["performed_by"], h["performed_at"], round(float(h["operating_hours_at_service"]), 1), h["notes"],
            ])

    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="REPORT_EXPORTED_CSV",
        target_type="report",
        target_id=section,
        details="Generated CSV telemetry/maintenance report.",
        db_path=db_path,
    )
    return buf.getvalue().encode("utf-8")


def generate_fleet_pdf(
    acting_user: dict[str, Any] | None,
    db_path: str | Path | None = None,
) -> bytes:
    """Generate a structured multi-section PDF fleet intelligence report with ReportLab."""
    require_permission(acting_user, "export_reports")
    payload = _gather_report_payload(db_path=db_path)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"{APP_NAME} Fleet Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FMTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "FMSubtitle", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#334155"), spaceAfter=8
    )
    h2_style = ParagraphStyle(
        "FMH2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0F172A"), spaceBefore=10, spaceAfter=4
    )
    cell_style = ParagraphStyle(
        "FMCell", parent=styles["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#1E293B")
    )
    disclaimer_style = ParagraphStyle(
        "FMDisclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        backColor=colors.HexColor("#F1F5F9"),
        borderPadding=6,
        textColor=colors.HexColor("#334155"),
    )

    story: list[Any] = []
    story.append(Paragraph(f"{APP_NAME} — Predictive Maintenance & Fleet Health Report", title_style))
    story.append(
        Paragraph(
            f"{APP_TAGLINE} | Generated (UTC): {payload['generated_at']} | Requested by: {acting_user['username']} ({acting_user['role']})",
            subtitle_style,
        )
    )
    story.append(
        Paragraph(
            "<b>SIMULATED DATA & RESEARCH PROTOTYPE NOTICE:</b> All sensor readings, ML risk probabilities, "
            "RUL horizons, and downtime-avoided figures in this document are generated from synthetic telemetry "
            "for demonstration and research decision support only. Not validated for military or real-world safety-critical use.",
            disclaimer_style,
        )
    )
    story.append(Spacer(1, 8))

    # 1. Fleet Summary & Illustrative Downtime Avoided
    kpis = payload["kpis"]
    ts = payload["task_stats"]
    dt = payload["downtime"]
    story.append(Paragraph("1. Fleet Health & Readiness Summary", h2_style))
    summary_rows = [
        ["Total Assets", str(kpis["total_assets"]), "Online Assets", str(kpis["online_assets"])],
        ["Avg Fleet Health (Sim)", f"{kpis['avg_fleet_health']}%", "Readiness Index (Sim)", f"{kpis['readiness_pct']}%"],
        ["Active Alerts", str(kpis["active_alerts"]), "Critical Alerts", str(kpis["critical_alerts"])],
        ["Tasks (Open / In Prog / Done)", f"{ts['open']} / {ts['in_progress']} / {ts['completed']}",
         "Downtime Avoided (Illustrative Estimate)", f"{dt['estimated_hours_avoided']} h"],
    ]
    summary_tbl = Table(summary_rows, colWidths=[48 * mm, 42 * mm, 52 * mm, 40 * mm])
    summary_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E2E8F0")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#E2E8F0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(summary_tbl)
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<i>Downtime Avoided Note:</i> {dt['note']}", cell_style))

    # 2. Asset Health Table
    story.append(Paragraph("2. Asset Health & Risk Snapshot", h2_style))
    eq_data = [["Asset ID", "Name", "Status", "Op Hrs", "Health", "Risk %", "Risk Level", "Active Fault"]]
    for eq in payload["equipment"]:
        eq_data.append([
            eq["id"],
            Paragraph(eq["name"], cell_style),
            eq["status"].upper(),
            f"{float(eq['operating_hours']):.1f}",
            f"{float(eq['health_score']):.1f}%",
            f"{float(eq['failure_risk'])*100:.1f}%",
            eq["risk_level"],
            eq["active_fault"],
        ])
    eq_tbl = Table(eq_data, colWidths=[21 * mm, 33 * mm, 22 * mm, 16 * mm, 16 * mm, 16 * mm, 22 * mm, 36 * mm])
    eq_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111B2A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(eq_tbl)

    # 3. Recent Anomaly Alerts
    story.append(Paragraph("3. Recent Anomaly & Alert Events (Top 12)", h2_style))
    alert_data = [["ID", "Asset", "Severity", "Fault", "Status", "AI Explanation"]]
    for a in payload["alerts"][:12]:
        alert_data.append([
            str(a["id"]),
            a["asset_id"],
            a["severity"],
            a["fault_type"],
            a["status"].upper(),
            Paragraph(a["explanation"], cell_style),
        ])
    if len(alert_data) == 1:
        alert_data.append(["-", "-", "-", "none", "-", "No anomaly events recorded."])
    al_tbl = Table(alert_data, colWidths=[11 * mm, 20 * mm, 20 * mm, 26 * mm, 24 * mm, 81 * mm])
    al_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111B2A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(al_tbl)

    # 4. Recent Predictions
    story.append(Paragraph("4. Recent AI Failure Risk & Experimental RUL Predictions (Top 10)", h2_style))
    pred_data = [["Asset", "Timestamp (UTC)", "Risk %", "Level", "Health", "Exp. RUL (h)", "Model"]]
    for p in payload["predictions"][:10]:
        pred_data.append([
            p["asset_id"],
            p["timestamp"],
            f"{float(p['failure_probability'])*100:.1f}%",
            p["risk_level"],
            f"{float(p['health_score']):.1f}%",
            f"{p['rul_hours']} +/- {p['rul_uncertainty_hours']}",
            p["model_version"],
        ])
    if len(pred_data) == 1:
        pred_data.append(["-", "-", "-", "-", "-", "-", "-"])
    pr_tbl = Table(pred_data, colWidths=[20 * mm, 38 * mm, 16 * mm, 20 * mm, 16 * mm, 32 * mm, 40 * mm])
    pr_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111B2A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(pr_tbl)

    # 5. Maintenance Tasks & History
    story.append(Paragraph("5. Maintenance Tasks & Recent Service History", h2_style))
    task_data = [["ID", "Asset", "Title", "Priority", "Assignee", "Status", "Due"]]
    for t in payload["tasks"][:12]:
        task_data.append([
            str(t["id"]),
            t["asset_id"],
            Paragraph(t["title"], cell_style),
            t["priority"],
            t["assignee"],
            t["status"],
            t["due_date"],
        ])
    if len(task_data) == 1:
        task_data.append(["-", "-", "No maintenance tasks created yet.", "-", "-", "-", "-"])
    tk_tbl = Table(task_data, colWidths=[10 * mm, 20 * mm, 58 * mm, 20 * mm, 24 * mm, 24 * mm, 26 * mm])
    tk_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111B2A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(tk_tbl)
    story.append(Spacer(1, 6))

    hist_data = [["Asset", "Action", "By", "Performed (UTC)", "Notes"]]
    for h in payload["history"][:8]:
        hist_data.append([
            h["asset_id"],
            Paragraph(h["action_type"], cell_style),
            h["performed_by"],
            h["performed_at"],
            Paragraph(h["notes"], cell_style),
        ])
    if len(hist_data) == 1:
        hist_data.append(["-", "No history", "-", "-", "-"])
    hs_tbl = Table(hist_data, colWidths=[20 * mm, 44 * mm, 20 * mm, 36 * mm, 62 * mm])
    hs_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(hs_tbl)

    doc.build(story)
    pdf_bytes = buf.getvalue()

    log_audit(
        username=acting_user["username"],
        role=acting_user["role"],
        action="REPORT_EXPORTED_PDF",
        target_type="report",
        target_id="fleet_pdf",
        details="Generated PDF fleet intelligence report.",
        db_path=db_path,
    )
    return pdf_bytes
