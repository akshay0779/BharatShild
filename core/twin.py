"""Interactive 3D Digital Twin models using Plotly Mesh3d and Scatter3d."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import plotly.graph_objects as go

from core.config import FAULT_PROFILES, SENSOR_META, THEME_COLORS
from core.database import get_asset_baselines

STATUS_COLORS = {
    "healthy": THEME_COLORS["green"],
    "warning": THEME_COLORS["amber"],
    "critical": THEME_COLORS["red"],
    "offline": THEME_COLORS["grey"],
}

EFFECT_MODES = ["CAD Metallic", "Holographic X-Ray", "Thermal Solid"]


def _box_mesh(
    cx: float,
    cy: float,
    cz: float,
    dx: float,
    dy: float,
    dz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[int], list[int]]:
    """Generate vertices and triangle indices for an axis-aligned 3D box."""
    hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
    x = np.array([cx - hx, cx + hx, cx + hx, cx - hx, cx - hx, cx + hx, cx + hx, cx - hx])
    y = np.array([cy - hy, cy - hy, cy + hy, cy + hy, cy - hy, cy - hy, cy + hy, cy + hy])
    z = np.array([cz - hz, cz - hz, cz - hz, cz - hz, cz + hz, cz + hz, cz + hz, cz + hz])
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]
    return x, y, z, i, j, k


def _box_wireframe(
    cx: float,
    cy: float,
    cz: float,
    dx: float,
    dy: float,
    dz: float,
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Return 12 edge line segments (None-separated) for a crisp 3D CAD box outline."""
    hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz
    pts = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    lx: list[float | None] = []
    ly: list[float | None] = []
    lz: list[float | None] = []
    for a, b in edges:
        lx.extend([pts[a][0], pts[b][0], None])
        ly.extend([pts[a][1], pts[b][1], None])
        lz.extend([pts[a][2], pts[b][2], None])
    return lx, ly, lz


def _cylinder_mesh(
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    length: float,
    axis: str = "z",
    segments: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[int], list[int]]:
    """Generate a closed triangulated cylinder aligned along x, y, or z."""
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    u = radius * np.cos(angles)
    v = radius * np.sin(angles)
    half = length / 2.0

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    for sign in (-1.0, 1.0):
        offset = sign * half
        for a, b in zip(u, v):
            if axis == "z":
                xs.append(cx + float(a))
                ys.append(cy + float(b))
                zs.append(cz + offset)
            elif axis == "x":
                xs.append(cx + offset)
                ys.append(cy + float(a))
                zs.append(cz + float(b))
            else:
                xs.append(cx + float(a))
                ys.append(cy + offset)
                zs.append(cz + float(b))

    if axis == "z":
        xs.extend([cx, cx])
        ys.extend([cy, cy])
        zs.extend([cz - half, cz + half])
    elif axis == "x":
        xs.extend([cx - half, cx + half])
        ys.extend([cy, cy])
        zs.extend([cz, cz])
    else:
        xs.extend([cx, cx])
        ys.extend([cy - half, cy + half])
        zs.extend([cz, cz])

    bot_center = 2 * segments
    top_center = 2 * segments + 1

    tri_i: list[int] = []
    tri_j: list[int] = []
    tri_k: list[int] = []

    for s in range(segments):
        s_next = (s + 1) % segments
        b0, b1 = s, s_next
        t0, t1 = segments + s, segments + s_next
        tri_i.extend([b0, b1])
        tri_j.extend([b1, t1])
        tri_k.extend([t0, t0])
        tri_i.append(bot_center)
        tri_j.append(b1)
        tri_k.append(b0)
        tri_i.append(top_center)
        tri_j.append(t0)
        tri_k.append(t1)

    return np.array(xs), np.array(ys), np.array(zs), tri_i, tri_j, tri_k


def _cylinder_wireframe(
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    length: float,
    axis: str = "z",
    segments: int = 24,
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Return end rings + 4 axial ribs for crisp CAD cylinder wireframe edges."""
    angles = np.linspace(0.0, 2.0 * math.pi, segments + 1, endpoint=True)
    half = length / 2.0
    lx: list[float | None] = []
    ly: list[float | None] = []
    lz: list[float | None] = []

    for sign in (-1.0, 1.0):
        off = sign * half
        for ang in angles:
            a = radius * math.cos(float(ang))
            b = radius * math.sin(float(ang))
            if axis == "z":
                lx.append(cx + a); ly.append(cy + b); lz.append(cz + off)
            elif axis == "x":
                lx.append(cx + off); ly.append(cy + a); lz.append(cz + b)
            else:
                lx.append(cx + a); ly.append(cy + off); lz.append(cz + b)
        lx.append(None); ly.append(None); lz.append(None)

    for q in (0.0, math.pi / 2.0, math.pi, 1.5 * math.pi):
        a = radius * math.cos(q)
        b = radius * math.sin(q)
        if axis == "z":
            lx.extend([cx + a, cx + a, None]); ly.extend([cy + b, cy + b, None]); lz.extend([cz - half, cz + half, None])
        elif axis == "x":
            lx.extend([cx - half, cx + half, None]); ly.extend([cy + a, cy + a, None]); lz.extend([cz + b, cz + b, None])
        else:
            lx.extend([cx + a, cx + a, None]); ly.extend([cy - half, cy + half, None]); lz.extend([cz + b, cz + b, None])
    return lx, ly, lz


def _merge_meshes(
    meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[int], list[int]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[int], list[int]]:
    """Combine multiple sub-meshes into a single Plotly Mesh3d vertex/face tuple."""
    all_x, all_y, all_z = [], [], []
    all_i, all_j, all_k = [], [], []
    offset = 0
    for x, y, z, i, j, k in meshes:
        all_x.append(x)
        all_y.append(y)
        all_z.append(z)
        all_i.extend([idx + offset for idx in i])
        all_j.extend([idx + offset for idx in j])
        all_k.extend([idx + offset for idx in k])
        offset += len(x)
    return (
        np.concatenate(all_x),
        np.concatenate(all_y),
        np.concatenate(all_z),
        all_i,
        all_j,
        all_k,
    )


def _merge_wireframes(
    wires: list[tuple[list[float | None], list[float | None], list[float | None]]],
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    lx, ly, lz = [], [], []
    for wx, wy, wz in wires:
        lx.extend(wx)
        ly.extend(wy)
        lz.extend(wz)
    return lx, ly, lz


ASSET_COMPONENTS: dict[str, list[dict[str, Any]]] = {
    "generator": [
        {
            "id": "base_frame",
            "label": "Base Frame",
            "sensors": ["vibration"],
            "marker": (0.0, 0.0, 0.42),
            "geom": lambda: _merge_meshes([
                _box_mesh(0.0, 0.0, 0.16, 4.4, 1.85, 0.28),
                _box_mesh(-1.9, 0.0, 0.34, 0.35, 1.70, 0.12),
                _box_mesh(1.9, 0.0, 0.34, 0.35, 1.70, 0.12),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(0.0, 0.0, 0.16, 4.4, 1.85, 0.28),
            ]),
        },
        {
            "id": "engine_block",
            "label": "Engine Block",
            "sensors": ["temperature", "oil_level", "rpm"],
            "marker": (-0.65, 0.0, 1.65),
            "geom": lambda: _merge_meshes([
                _box_mesh(-0.65, 0.0, 0.88, 1.65, 1.05, 1.05),
                _box_mesh(-0.65, 0.0, 1.48, 1.45, 0.72, 0.22),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(-0.65, 0.0, 0.88, 1.65, 1.05, 1.05),
                _box_wireframe(-0.65, 0.0, 1.48, 1.45, 0.72, 0.22),
            ]),
        },
        {
            "id": "alternator",
            "label": "Alternator",
            "sensors": ["vibration", "current_load", "rpm"],
            "marker": (0.95, 0.0, 1.65),
            "geom": lambda: _merge_meshes([
                _cylinder_mesh(0.95, 0.0, 0.88, 0.52, 1.25, axis="x"),
                _box_mesh(0.95, 0.0, 1.44, 0.55, 0.48, 0.22),
            ]),
            "wire": lambda: _merge_wireframes([
                _cylinder_wireframe(0.95, 0.0, 0.88, 0.52, 1.25, axis="x"),
                _box_wireframe(0.95, 0.0, 1.44, 0.55, 0.48, 0.22),
            ]),
        },
        {
            "id": "exhaust_pipe",
            "label": "Exhaust Pipe",
            "sensors": ["temperature"],
            "marker": (-0.75, 0.45, 2.45),
            "geom": lambda: _merge_meshes([
                _cylinder_mesh(-0.75, 0.45, 1.80, 0.13, 0.85, axis="z"),
                _cylinder_mesh(-0.75, 0.45, 2.20, 0.22, 0.48, axis="x"),
            ]),
            "wire": lambda: _merge_wireframes([
                _cylinder_wireframe(-0.75, 0.45, 1.80, 0.13, 0.85, axis="z"),
                _cylinder_wireframe(-0.75, 0.45, 2.20, 0.22, 0.48, axis="x"),
            ]),
        },
        {
            "id": "fuel_tank",
            "label": "Fuel Tank",
            "sensors": ["pressure", "oil_level"],
            "marker": (0.15, -0.95, 1.05),
            "geom": lambda: _merge_meshes([
                _box_mesh(0.15, -0.88, 0.64, 1.9, 0.44, 0.55),
                _cylinder_mesh(0.75, -0.88, 0.96, 0.10, 0.12, axis="z"),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(0.15, -0.88, 0.64, 1.9, 0.44, 0.55),
            ]),
        },
        {
            "id": "control_panel",
            "label": "Control Panel",
            "sensors": ["current_load"],
            "marker": (1.65, 0.65, 1.80),
            "geom": lambda: _merge_meshes([
                _box_mesh(1.65, 0.62, 1.24, 0.48, 0.56, 0.78),
                _box_mesh(1.65, 0.91, 1.34, 0.38, 0.04, 0.32),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(1.65, 0.62, 1.24, 0.48, 0.56, 0.78),
            ]),
        },
        {
            "id": "cooling_system",
            "label": "Cooling System",
            "sensors": ["temperature", "pressure"],
            "marker": (-1.80, 0.0, 1.82),
            "geom": lambda: _merge_meshes([
                _box_mesh(-1.80, 0.0, 0.98, 0.42, 1.25, 1.25),
                _cylinder_mesh(-1.55, 0.0, 0.98, 0.38, 0.18, axis="x"),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(-1.80, 0.0, 0.98, 0.42, 1.25, 1.25),
                _cylinder_wireframe(-1.55, 0.0, 0.98, 0.38, 0.18, axis="x"),
            ]),
        },
    ],
    "pump": [
        {
            "id": "base_plate",
            "label": "Base Skid",
            "sensors": ["vibration"],
            "marker": (0.0, 0.0, 0.35),
            "geom": lambda: _box_mesh(0.0, 0.0, 0.15, 3.8, 1.5, 0.24),
            "wire": lambda: _box_wireframe(0.0, 0.0, 0.15, 3.8, 1.5, 0.24),
        },
        {
            "id": "motor_housing",
            "label": "Drive Motor Housing",
            "sensors": ["temperature", "current_load"],
            "marker": (-0.95, 0.0, 1.55),
            "geom": lambda: _merge_meshes([
                _cylinder_mesh(-0.95, 0.0, 0.82, 0.50, 1.45, axis="x"),
                _box_mesh(-0.95, 0.0, 1.34, 0.45, 0.45, 0.22),
            ]),
            "wire": lambda: _merge_wireframes([
                _cylinder_wireframe(-0.95, 0.0, 0.82, 0.50, 1.45, axis="x"),
                _box_wireframe(-0.95, 0.0, 1.34, 0.45, 0.45, 0.22),
            ]),
        },
        {
            "id": "bearing_pedestal",
            "label": "Bearing Pedestal",
            "sensors": ["vibration", "temperature", "rpm"],
            "marker": (0.05, 0.0, 1.35),
            "geom": lambda: _merge_meshes([
                _box_mesh(0.05, 0.0, 0.64, 0.55, 0.65, 0.75),
                _cylinder_mesh(0.05, 0.0, 0.82, 0.16, 0.85, axis="x"),
            ]),
            "wire": lambda: _box_wireframe(0.05, 0.0, 0.64, 0.55, 0.65, 0.75),
        },
        {
            "id": "seal_chamber",
            "label": "Mechanical Seal Chamber",
            "sensors": ["oil_level", "pressure"],
            "marker": (0.55, 0.0, 1.30),
            "geom": lambda: _cylinder_mesh(0.55, 0.0, 0.82, 0.30, 0.35, axis="x"),
            "wire": lambda: _cylinder_wireframe(0.55, 0.0, 0.82, 0.30, 0.35, axis="x"),
        },
        {
            "id": "impeller_housing",
            "label": "Volute Impeller Casing",
            "sensors": ["vibration", "pressure", "rpm"],
            "marker": (1.05, 0.0, 1.75),
            "geom": lambda: _merge_meshes([
                _cylinder_mesh(1.05, 0.0, 0.90, 0.62, 0.52, axis="x"),
                _cylinder_mesh(1.05, 0.0, 1.64, 0.22, 0.55, axis="z"),
            ]),
            "wire": lambda: _merge_wireframes([
                _cylinder_wireframe(1.05, 0.0, 0.90, 0.62, 0.52, axis="x"),
                _cylinder_wireframe(1.05, 0.0, 1.64, 0.22, 0.55, axis="z"),
            ]),
        },
        {
            "id": "suction_manifold",
            "label": "Suction Manifold",
            "sensors": ["pressure"],
            "marker": (1.68, 0.0, 1.30),
            "geom": lambda: _merge_meshes([
                _cylinder_mesh(1.58, 0.0, 0.90, 0.24, 0.65, axis="x"),
                _cylinder_mesh(1.90, 0.0, 0.90, 0.34, 0.10, axis="x"),
            ]),
            "wire": lambda: _cylinder_wireframe(1.58, 0.0, 0.90, 0.24, 0.65, axis="x"),
        },
    ],
    "compressor": [
        {
            "id": "skid_frame",
            "label": "Compressor Skid",
            "sensors": ["vibration"],
            "marker": (0.0, 0.0, 0.32),
            "geom": lambda: _box_mesh(0.0, 0.0, 0.15, 4.2, 1.8, 0.24),
            "wire": lambda: _box_wireframe(0.0, 0.0, 0.15, 4.2, 1.8, 0.24),
        },
        {
            "id": "air_receiver_tank",
            "label": "Air Receiver Tank",
            "sensors": ["pressure"],
            "marker": (-0.60, -0.35, 1.65),
            "geom": lambda: _cylinder_mesh(-0.55, -0.35, 0.92, 0.55, 2.30, axis="x"),
            "wire": lambda: _cylinder_wireframe(-0.55, -0.35, 0.92, 0.55, 2.30, axis="x"),
        },
        {
            "id": "drive_motor",
            "label": "Primary Drive Motor",
            "sensors": ["current_load", "temperature"],
            "marker": (-0.95, 0.45, 1.48),
            "geom": lambda: _cylinder_mesh(-0.95, 0.45, 0.80, 0.42, 1.10, axis="x"),
            "wire": lambda: _cylinder_wireframe(-0.95, 0.45, 0.80, 0.42, 1.10, axis="x"),
        },
        {
            "id": "screw_element",
            "label": "Rotary Screw Airend",
            "sensors": ["vibration", "rpm", "pressure"],
            "marker": (0.35, 0.45, 1.44),
            "geom": lambda: _box_mesh(0.35, 0.45, 0.80, 0.95, 0.72, 0.72),
            "wire": lambda: _box_wireframe(0.35, 0.45, 0.80, 0.95, 0.72, 0.72),
        },
        {
            "id": "oil_separator",
            "label": "Oil Separator Vessel",
            "sensors": ["oil_level", "pressure"],
            "marker": (1.20, 0.35, 1.80),
            "geom": lambda: _cylinder_mesh(1.20, 0.35, 1.02, 0.34, 1.30, axis="z"),
            "wire": lambda: _cylinder_wireframe(1.20, 0.35, 1.02, 0.34, 1.30, axis="z"),
        },
        {
            "id": "intercooler",
            "label": "Aftercooler / Radiator",
            "sensors": ["temperature"],
            "marker": (1.45, -0.40, 1.85),
            "geom": lambda: _box_mesh(1.45, -0.40, 1.04, 0.46, 0.85, 1.25),
            "wire": lambda: _box_wireframe(1.45, -0.40, 1.04, 0.46, 0.85, 1.25),
        },
    ],
    "vehicle_engine": [
        {
            "id": "oil_sump_block",
            "label": "Oil Sump & Lower Block",
            "sensors": ["oil_level", "pressure"],
            "marker": (0.0, 0.0, 0.64),
            "geom": lambda: _box_mesh(0.0, 0.0, 0.36, 2.5, 1.05, 0.45),
            "wire": lambda: _box_wireframe(0.0, 0.0, 0.36, 2.5, 1.05, 0.45),
        },
        {
            "id": "cylinder_head",
            "label": "6-Cyl Block & Head",
            "sensors": ["temperature", "rpm"],
            "marker": (0.0, 0.0, 1.65),
            "geom": lambda: _merge_meshes([
                _box_mesh(0.0, 0.0, 0.94, 2.3, 0.92, 0.75),
                _box_mesh(0.0, 0.0, 1.42, 2.1, 0.68, 0.25),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(0.0, 0.0, 0.94, 2.3, 0.92, 0.75),
                _box_wireframe(0.0, 0.0, 1.42, 2.1, 0.68, 0.25),
            ]),
        },
        {
            "id": "turbo_intake",
            "label": "Turbo & Intake Manifold",
            "sensors": ["pressure", "temperature"],
            "marker": (0.25, 0.65, 1.60),
            "geom": lambda: _merge_meshes([
                _cylinder_mesh(0.25, 0.62, 1.12, 0.26, 0.60, axis="x"),
                _cylinder_mesh(-0.15, 0.56, 1.30, 0.16, 1.45, axis="x"),
            ]),
            "wire": lambda: _merge_wireframes([
                _cylinder_wireframe(0.25, 0.62, 1.12, 0.26, 0.60, axis="x"),
                _cylinder_wireframe(-0.15, 0.56, 1.30, 0.16, 1.45, axis="x"),
            ]),
        },
        {
            "id": "crankcase_drivetrain",
            "label": "Flywheel & Drivetrain",
            "sensors": ["vibration", "rpm"],
            "marker": (1.45, 0.0, 1.50),
            "geom": lambda: _cylinder_mesh(1.42, 0.0, 0.78, 0.58, 0.42, axis="x"),
            "wire": lambda: _cylinder_wireframe(1.42, 0.0, 0.78, 0.58, 0.42, axis="x"),
        },
        {
            "id": "radiator_cooling",
            "label": "Radiator & Cooling Fan",
            "sensors": ["temperature"],
            "marker": (-1.55, 0.0, 1.78),
            "geom": lambda: _merge_meshes([
                _box_mesh(-1.55, 0.0, 0.94, 0.28, 1.28, 1.22),
                _cylinder_mesh(-1.32, 0.0, 0.94, 0.38, 0.14, axis="x"),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(-1.55, 0.0, 0.94, 0.28, 1.28, 1.22),
                _cylinder_wireframe(-1.32, 0.0, 0.94, 0.38, 0.14, axis="x"),
            ]),
        },
        {
            "id": "alternator_pulley",
            "label": "Alternator & Belt Drive",
            "sensors": ["current_load", "vibration"],
            "marker": (-1.05, -0.65, 1.36),
            "geom": lambda: _cylinder_mesh(-1.05, -0.62, 0.94, 0.24, 0.42, axis="x"),
            "wire": lambda: _cylinder_wireframe(-1.05, -0.62, 0.94, 0.24, 0.42, axis="x"),
        },
    ],
    "turbine": [
        {
            "id": "turbine_skid",
            "label": "Turbine Mounting Skid",
            "sensors": ["vibration"],
            "marker": (0.0, 0.0, 0.34),
            "geom": lambda: _box_mesh(0.0, 0.0, 0.14, 4.4, 1.75, 0.24),
            "wire": lambda: _box_wireframe(0.0, 0.0, 0.14, 4.4, 1.75, 0.24),
        },
        {
            "id": "intake_diffuser",
            "label": "Air Intake Diffuser",
            "sensors": ["pressure"],
            "marker": (-1.55, 0.0, 1.68),
            "geom": lambda: _cylinder_mesh(-1.55, 0.0, 0.96, 0.62, 0.85, axis="x"),
            "wire": lambda: _cylinder_wireframe(-1.55, 0.0, 0.96, 0.62, 0.85, axis="x"),
        },
        {
            "id": "compressor_rotor",
            "label": "Axial Compressor Stage",
            "sensors": ["vibration", "rpm"],
            "marker": (-0.60, 0.0, 1.62),
            "geom": lambda: _cylinder_mesh(-0.60, 0.0, 0.96, 0.50, 0.95, axis="x"),
            "wire": lambda: _cylinder_wireframe(-0.60, 0.0, 0.96, 0.50, 0.95, axis="x"),
        },
        {
            "id": "combustion_chamber",
            "label": "Annular Combustor Core",
            "sensors": ["temperature", "pressure"],
            "marker": (0.45, 0.0, 1.72),
            "geom": lambda: _cylinder_mesh(0.45, 0.0, 0.96, 0.58, 1.05, axis="x"),
            "wire": lambda: _cylinder_wireframe(0.45, 0.0, 0.96, 0.58, 1.05, axis="x"),
        },
        {
            "id": "exhaust_nozzle",
            "label": "Exhaust Nozzle & Stack",
            "sensors": ["temperature"],
            "marker": (1.55, 0.0, 1.80),
            "geom": lambda: _merge_meshes([
                _cylinder_mesh(1.42, 0.0, 0.96, 0.44, 0.82, axis="x"),
                _cylinder_mesh(1.75, 0.0, 1.55, 0.28, 0.95, axis="z"),
            ]),
            "wire": lambda: _merge_wireframes([
                _cylinder_wireframe(1.42, 0.0, 0.96, 0.44, 0.82, axis="x"),
                _cylinder_wireframe(1.75, 0.0, 1.55, 0.28, 0.95, axis="z"),
            ]),
        },
        {
            "id": "bearing_sump",
            "label": "Bearing & Lube Oil Sump",
            "sensors": ["oil_level", "current_load", "vibration"],
            "marker": (0.0, -0.82, 1.10),
            "geom": lambda: _box_mesh(0.0, -0.78, 0.56, 1.6, 0.42, 0.54),
            "wire": lambda: _box_wireframe(0.0, -0.78, 0.56, 1.6, 0.42, 0.54),
        },
    ],
    "transformer": [
        {
            "id": "base_pad",
            "label": "Substation Base Pad",
            "sensors": ["vibration"],
            "marker": (0.0, 0.0, 0.30),
            "geom": lambda: _box_mesh(0.0, 0.0, 0.12, 3.8, 2.2, 0.22),
            "wire": lambda: _box_wireframe(0.0, 0.0, 0.12, 3.8, 2.2, 0.22),
        },
        {
            "id": "core_tank",
            "label": "Main Oil & Core Tank",
            "sensors": ["oil_level", "temperature", "vibration"],
            "marker": (0.0, 0.0, 1.72),
            "geom": lambda: _box_mesh(0.0, 0.0, 0.94, 2.0, 1.35, 1.40),
            "wire": lambda: _box_wireframe(0.0, 0.0, 0.94, 2.0, 1.35, 1.40),
        },
        {
            "id": "radiator_fins",
            "label": "Cooling Radiator Banks",
            "sensors": ["temperature"],
            "marker": (-1.45, 0.0, 1.55),
            "geom": lambda: _merge_meshes([
                _box_mesh(-1.35, -0.35, 0.94, 0.55, 0.45, 1.15),
                _box_mesh(-1.35, 0.35, 0.94, 0.55, 0.45, 1.15),
                _box_mesh(1.35, 0.0, 0.94, 0.55, 0.95, 1.15),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(-1.35, -0.35, 0.94, 0.55, 0.45, 1.15),
                _box_wireframe(-1.35, 0.35, 0.94, 0.55, 0.45, 1.15),
                _box_wireframe(1.35, 0.0, 0.94, 0.55, 0.95, 1.15),
            ]),
        },
        {
            "id": "hv_bushings",
            "label": "HV Ceramic Bushings",
            "sensors": ["current_load"],
            "marker": (0.0, 0.0, 2.52),
            "geom": lambda: _merge_meshes([
                _cylinder_mesh(-0.55, 0.0, 2.00, 0.13, 0.72, axis="z"),
                _cylinder_mesh(0.0, 0.0, 2.00, 0.13, 0.72, axis="z"),
                _cylinder_mesh(0.55, 0.0, 2.00, 0.13, 0.72, axis="z"),
            ]),
            "wire": lambda: _merge_wireframes([
                _cylinder_wireframe(-0.55, 0.0, 2.00, 0.13, 0.72, axis="z"),
                _cylinder_wireframe(0.0, 0.0, 2.00, 0.13, 0.72, axis="z"),
                _cylinder_wireframe(0.55, 0.0, 2.00, 0.13, 0.72, axis="z"),
            ]),
        },
        {
            "id": "conservator_tank",
            "label": "Oil Conservator Drum",
            "sensors": ["pressure", "oil_level"],
            "marker": (0.0, 0.75, 2.45),
            "geom": lambda: _cylinder_mesh(0.0, 0.62, 1.98, 0.28, 1.55, axis="x"),
            "wire": lambda: _cylinder_wireframe(0.0, 0.62, 1.98, 0.28, 1.55, axis="x"),
        },
        {
            "id": "tap_changer",
            "label": "On-Load Tap Changer",
            "sensors": ["current_load", "rpm"],
            "marker": (0.0, -0.88, 1.38),
            "geom": lambda: _box_mesh(0.0, -0.85, 0.90, 0.75, 0.35, 0.85),
            "wire": lambda: _box_wireframe(0.0, -0.85, 0.90, 0.75, 0.35, 0.85),
        },
    ],
    "hvac_chiller": [
        {
            "id": "chiller_frame",
            "label": "Structural Steel Base",
            "sensors": ["vibration"],
            "marker": (0.0, 0.0, 0.32),
            "geom": lambda: _box_mesh(0.0, 0.0, 0.14, 4.2, 1.85, 0.24),
            "wire": lambda: _box_wireframe(0.0, 0.0, 0.14, 4.2, 1.85, 0.24),
        },
        {
            "id": "evaporator_vessel",
            "label": "Evaporator Shell Vessel",
            "sensors": ["pressure"],
            "marker": (-0.65, -0.45, 1.25),
            "geom": lambda: _cylinder_mesh(-0.45, -0.42, 0.72, 0.36, 2.45, axis="x"),
            "wire": lambda: _cylinder_wireframe(-0.45, -0.42, 0.72, 0.36, 2.45, axis="x"),
        },
        {
            "id": "condenser_barrel",
            "label": "Condenser Heat Exchanger",
            "sensors": ["temperature", "pressure"],
            "marker": (-0.45, 0.45, 1.25),
            "geom": lambda: _cylinder_mesh(-0.45, 0.42, 0.72, 0.38, 2.45, axis="x"),
            "wire": lambda: _cylinder_wireframe(-0.45, 0.42, 0.72, 0.38, 2.45, axis="x"),
        },
        {
            "id": "compressor_unit",
            "label": "Twin Chiller Compressors",
            "sensors": ["vibration", "oil_level", "current_load"],
            "marker": (1.20, 0.0, 1.48),
            "geom": lambda: _merge_meshes([
                _cylinder_mesh(1.20, -0.35, 0.78, 0.30, 0.95, axis="z"),
                _cylinder_mesh(1.20, 0.35, 0.78, 0.30, 0.95, axis="z"),
            ]),
            "wire": lambda: _merge_wireframes([
                _cylinder_wireframe(1.20, -0.35, 0.78, 0.30, 0.95, axis="z"),
                _cylinder_wireframe(1.20, 0.35, 0.78, 0.30, 0.95, axis="z"),
            ]),
        },
        {
            "id": "fan_deck",
            "label": "Condenser Fan Deck",
            "sensors": ["rpm", "temperature"],
            "marker": (-0.45, 0.0, 2.10),
            "geom": lambda: _merge_meshes([
                _box_mesh(-0.45, 0.0, 1.55, 2.4, 1.45, 0.32),
                _cylinder_mesh(-1.05, 0.0, 1.78, 0.42, 0.16, axis="z"),
                _cylinder_mesh(0.15, 0.0, 1.78, 0.42, 0.16, axis="z"),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(-0.45, 0.0, 1.55, 2.4, 1.45, 0.32),
                _cylinder_wireframe(-1.05, 0.0, 1.78, 0.42, 0.16, axis="z"),
                _cylinder_wireframe(0.15, 0.0, 1.78, 0.42, 0.16, axis="z"),
            ]),
        },
    ],
    "cnc_machine": [
        {
            "id": "machine_bed",
            "label": "Cast Iron Machine Bed",
            "sensors": ["vibration"],
            "marker": (0.0, 0.0, 0.45),
            "geom": lambda: _box_mesh(0.0, 0.0, 0.30, 3.6, 2.1, 0.55),
            "wire": lambda: _box_wireframe(0.0, 0.0, 0.30, 3.6, 2.1, 0.55),
        },
        {
            "id": "linear_gantry",
            "label": "5-Axis Bridge Gantry",
            "sensors": ["vibration", "current_load"],
            "marker": (-0.35, 0.0, 2.10),
            "geom": lambda: _merge_meshes([
                _box_mesh(-0.45, -0.82, 1.25, 0.55, 0.36, 1.35),
                _box_mesh(-0.45, 0.82, 1.25, 0.55, 0.36, 1.35),
                _box_mesh(-0.45, 0.0, 1.85, 0.55, 2.0, 0.38),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(-0.45, -0.82, 1.25, 0.55, 0.36, 1.35),
                _box_wireframe(-0.45, 0.82, 1.25, 0.55, 0.36, 1.35),
                _box_wireframe(-0.45, 0.0, 1.85, 0.55, 2.0, 0.38),
            ]),
        },
        {
            "id": "spindle_head",
            "label": "High-Speed Spindle Head",
            "sensors": ["rpm", "temperature", "vibration"],
            "marker": (0.05, 0.0, 2.10),
            "geom": lambda: _merge_meshes([
                _box_mesh(0.05, 0.0, 1.65, 0.48, 0.48, 0.65),
                _cylinder_mesh(0.05, 0.0, 1.12, 0.14, 0.55, axis="z"),
            ]),
            "wire": lambda: _merge_wireframes([
                _box_wireframe(0.05, 0.0, 1.65, 0.48, 0.48, 0.65),
                _cylinder_wireframe(0.05, 0.0, 1.12, 0.14, 0.55, axis="z"),
            ]),
        },
        {
            "id": "coolant_manifold",
            "label": "High-Pressure Coolant Tank",
            "sensors": ["pressure", "temperature"],
            "marker": (1.45, -0.55, 1.25),
            "geom": lambda: _box_mesh(1.45, -0.55, 0.65, 0.65, 0.78, 0.78),
            "wire": lambda: _box_wireframe(1.45, -0.55, 0.65, 0.65, 0.78, 0.78),
        },
        {
            "id": "hydraulic_pack",
            "label": "Hydraulic Power Pack",
            "sensors": ["oil_level", "pressure"],
            "marker": (1.45, 0.55, 1.25),
            "geom": lambda: _box_mesh(1.45, 0.55, 0.65, 0.65, 0.78, 0.78),
            "wire": lambda: _box_wireframe(1.45, 0.55, 0.65, 0.65, 0.78, 0.78),
        },
    ],
}


def _sensor_severity(asset_id: str, sensor_key: str, value: float) -> str:
    """Evaluate single sensor status ('healthy', 'warning', 'critical') against asset baselines."""
    base = get_asset_baselines(asset_id)[sensor_key]
    if sensor_key in ("temperature", "vibration", "current_load"):
        if value >= base["crit"]:
            return "critical"
        if value >= base["warn"]:
            return "warning"
        return "healthy"
    if sensor_key in ("pressure", "oil_level"):
        if value <= base["crit_low"]:
            return "critical"
        if value <= base["warn_low"]:
            return "warning"
        return "healthy"
    dev = abs(value - base["mean"])
    if dev >= base["crit_dev"]:
        return "critical"
    if dev >= base["warn_dev"]:
        return "warning"
    return "healthy"


def get_component_health_breakdown(
    asset: dict[str, Any],
    latest_reading: dict[str, float] | None,
) -> list[dict[str, Any]]:
    """Compute per-component health status, color, and hover sensor summary."""
    asset_id = asset["id"]
    asset_type = asset["asset_type"] if asset["asset_type"] in ASSET_COMPONENTS else "generator"
    is_offline = asset["status"] == "offline"
    active_fault = asset.get("active_fault", "none") or "none"
    fault_sev = float(asset.get("fault_severity", 0.0) or 0.0)
    fault_target_comp = FAULT_PROFILES.get(active_fault, {}).get("component_map", {}).get(asset_type)

    sev_rank = {"healthy": 0, "warning": 1, "critical": 2, "offline": -1}
    breakdown: list[dict[str, Any]] = []

    for comp in ASSET_COMPONENTS[asset_type]:
        comp_id = comp["id"]
        if is_offline:
            status = "offline"
        else:
            status = "healthy"
            if latest_reading is not None:
                for sk in comp["sensors"]:
                    s_sev = _sensor_severity(asset_id, sk, float(latest_reading[sk]))
                    if sev_rank[s_sev] > sev_rank[status]:
                        status = s_sev

            if fault_target_comp == comp_id and active_fault != "none":
                if fault_sev >= 0.55 or asset.get("risk_level") == "CRITICAL":
                    status = "critical"
                elif fault_sev > 0.0 and sev_rank[status] < sev_rank["warning"]:
                    status = "warning"

        sensor_lines = []
        if latest_reading is not None:
            for sk in comp["sensors"]:
                meta = SENSOR_META[sk]
                val = float(latest_reading[sk])
                sensor_lines.append(f"{meta['label']}: {val:.{meta['decimals']}f} {meta['unit']}")
        else:
            sensor_lines.append("No telemetry available")

        breakdown.append(
            {
                "id": comp_id,
                "label": comp["label"],
                "status": status,
                "color": STATUS_COLORS[status],
                "sensors": comp["sensors"],
                "sensor_summary": " | ".join(sensor_lines),
                "marker": comp["marker"],
                "is_fault_target": (fault_target_comp == comp_id and active_fault != "none"),
            }
        )
    return breakdown


def _add_ground_halo(fig: go.Figure, ring_color: str, effect_mode: str) -> None:
    """Add dark platform plate and concentric 3D status rings."""
    gx = np.array([-3.0, 3.0, 3.0, -3.0])
    gy = np.array([-1.9, -1.9, 1.9, 1.9])
    gz = np.array([0.0, 0.0, 0.0, 0.0])
    fig.add_trace(
        go.Mesh3d(
            x=gx,
            y=gy,
            z=gz,
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#0B111C",
            opacity=0.92,
            hoverinfo="skip",
            showlegend=False,
            lighting=dict(ambient=0.9, diffuse=0.15, specular=0.05),
        )
    )

    theta = np.linspace(0.0, 2.0 * math.pi, 72)
    outer_r = 2.75
    inner_r = 2.35
    fig.add_trace(
        go.Scatter3d(
            x=outer_r * np.cos(theta),
            y=(outer_r * 0.65) * np.sin(theta),
            z=np.full_like(theta, 0.02),
            mode="lines",
            line=dict(color=ring_color, width=4 if effect_mode == "Holographic X-Ray" else 3),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=inner_r * np.cos(theta),
            y=(inner_r * 0.65) * np.sin(theta),
            z=np.full_like(theta, 0.02),
            mode="lines",
            line=dict(color="#27D8F2" if effect_mode != "Thermal Solid" else "#25354A", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        )
    )


def build_digital_twin_figure(
    asset: dict[str, Any],
    latest_reading: dict[str, float] | None,
    camera_reset_token: int = 0,
    height: int = 520,
    effect_mode: str = "CAD Metallic",
    focus_component: str = "All Components",
) -> tuple[go.Figure, list[dict[str, Any]]]:
    """Build an interactive Plotly 3D Digital Twin figure with CAD edges and selectable 3D effects."""
    asset_id = asset["id"]
    asset_type = asset["asset_type"] if asset["asset_type"] in ASSET_COMPONENTS else "generator"
    breakdown = get_component_health_breakdown(asset, latest_reading)
    comp_defs = {c["id"]: c for c in ASSET_COMPONENTS[asset_type]}

    fig = go.Figure()

    statuses = [c["status"] for c in breakdown]
    if "offline" in statuses:
        ring_color = THEME_COLORS["grey"]
    elif "critical" in statuses:
        ring_color = THEME_COLORS["red"]
    elif "warning" in statuses:
        ring_color = THEME_COLORS["amber"]
    else:
        ring_color = THEME_COLORS["green"]

    _add_ground_halo(fig, ring_color=ring_color, effect_mode=effect_mode)

    risk_pct = float(asset.get("failure_risk", 0.0)) * 100.0
    risk_lvl = asset.get("risk_level", "LOW")

    alert_x, alert_y, alert_z, alert_text, alert_colors = [], [], [], [], []

    for comp_state in breakdown:
        comp_def = comp_defs[comp_state["id"]]
        x, y, z, i, j, k = comp_def["geom"]()
        status = comp_state["status"]
        color = comp_state["color"]

        is_focused = focus_component in ("All Components", comp_state["label"])
        if effect_mode == "Holographic X-Ray":
            opacity = 0.48 if status in ("warning", "critical") else 0.28
            edge_color = color if status in ("warning", "critical") else "#27D8F2"
            edge_width = 3.2
        elif effect_mode == "Thermal Solid":
            opacity = 0.96 if is_focused else 0.25
            edge_color = "#080D16"
            edge_width = 2.0
        else:  # CAD Metallic
            opacity = (0.94 if status in ("warning", "critical") else 0.84) if is_focused else 0.22
            edge_color = "#F1F5F9" if status in ("warning", "critical") else "#1B2C3F"
            edge_width = 2.8 if status in ("warning", "critical") else 2.2

        if not is_focused:
            edge_width = 1.0

        hover_html = (
            f"<b>{comp_state['label']}</b><br>"
            f"Asset: {asset['name']} ({asset_id})<br>"
            f"Health Status: <b>{status.upper()}</b><br>"
            f"Telemetry (Sim): {comp_state['sensor_summary']}<br>"
            f"Failure Risk: {risk_pct:.1f}% ({risk_lvl})"
        )

        fig.add_trace(
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=i,
                j=j,
                k=k,
                color=color,
                opacity=opacity,
                name=comp_state["label"],
                text=hover_html,
                hoverinfo="text",
                flatshading=(effect_mode == "Thermal Solid"),
                lighting=dict(
                    ambient=0.48,
                    diffuse=0.82,
                    specular=0.60,
                    roughness=0.28,
                    fresnel=0.25,
                ),
                lightposition=dict(x=120, y=160, z=240),
                showlegend=False,
            )
        )

        if "wire" in comp_def:
            wx, wy, wz = comp_def["wire"]()
            fig.add_trace(
                go.Scatter3d(
                    x=wx,
                    y=wy,
                    z=wz,
                    mode="lines",
                    line=dict(color=edge_color, width=edge_width),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        if status in ("warning", "critical") or comp_state["is_fault_target"]:
            mx, my, mz = comp_state["marker"]
            alert_x.append(mx)
            alert_y.append(my)
            alert_z.append(mz + 0.22)
            alert_colors.append(THEME_COLORS["red"] if status == "critical" else THEME_COLORS["amber"])
            alert_text.append(
                f"<b>ALERT: {comp_state['label']}</b><br>"
                f"Condition: {status.upper()}<br>"
                f"{comp_state['sensor_summary']}"
            )

    if alert_x:
        fig.add_trace(
            go.Scatter3d(
                x=alert_x,
                y=alert_y,
                z=alert_z,
                mode="markers+text",
                marker=dict(
                    size=10,
                    color=alert_colors,
                    symbol="diamond",
                    line=dict(color="#F1F5F9", width=2),
                ),
                text=["!" for _ in alert_x],
                textposition="top center",
                textfont=dict(color="#F1F5F9", size=12),
                hovertext=alert_text,
                hoverinfo="text",
                name="Fault Marker",
                showlegend=False,
            )
        )

    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=4, b=0),
        paper_bgcolor="#080D16",
        plot_bgcolor="#080D16",
        uirevision=f"{asset_id}-{camera_reset_token}",
        hoverlabel=dict(
            bgcolor="#111B2A",
            bordercolor="#27D8F2",
            font=dict(color="#F1F5F9", size=12),
        ),
        scene=dict(
            bgcolor="#080D16",
            aspectmode="data",
            dragmode="turntable",
            camera=dict(
                eye=dict(x=1.60, y=-1.70, z=0.95),
                up=dict(x=0, y=0, z=1),
            ),
            xaxis=dict(
                showbackground=False,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                title="",
            ),
            yaxis=dict(
                showbackground=False,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                title="",
            ),
            zaxis=dict(
                showbackground=False,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                title="",
            ),
        ),
    )

    return fig, breakdown
