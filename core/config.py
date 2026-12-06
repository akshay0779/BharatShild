"""Central configuration, asset baselines, sensor specs, and fault profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

APP_NAME = "BharatShild"
APP_SUBTITLE = "Intelligent Predictive Maintenance and 3D Digital Twin Platform"
APP_TAGLINE = "Predict Failures. Prevent Downtime. Improve Readiness."
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
DEFAULT_DB_PATH = DATA_DIR / "fleetmind.db"

SENSOR_KEYS = [
    "temperature",
    "vibration",
    "pressure",
    "oil_level",
    "rpm",
    "current_load",
]

SENSOR_META: dict[str, dict[str, Any]] = {
    "temperature": {
        "label": "Temperature",
        "unit": "°C",
        "direction": "high",
        "decimals": 1,
    },
    "vibration": {
        "label": "Vibration",
        "unit": "mm/s",
        "direction": "high",
        "decimals": 2,
    },
    "pressure": {
        "label": "Pressure",
        "unit": "bar",
        "direction": "low",
        "decimals": 2,
    },
    "oil_level": {
        "label": "Oil Level",
        "unit": "%",
        "direction": "low",
        "decimals": 1,
    },
    "rpm": {
        "label": "RPM",
        "unit": "RPM",
        "direction": "both",
        "decimals": 0,
    },
    "current_load": {
        "label": "Current / Load",
        "unit": "A",
        "direction": "high",
        "decimals": 1,
    },
}

FAULT_PROFILES: dict[str, dict[str, Any]] = {
    "none": {
        "label": "Normal Operation",
        "affected_sensors": [],
        "suggested_inspection": "Routine scheduled telemetry verification.",
        "component_map": {},
    },
    "overheating": {
        "label": "Overheating",
        "affected_sensors": ["temperature", "current_load"],
        "suggested_inspection": (
            "Inspect cooling radiator fins, coolant level, thermostat valve, "
            "and fan drive belt tension."
        ),
        "component_map": {
            "generator": "cooling_system",
            "pump": "motor_housing",
            "compressor": "intercooler",
            "vehicle_engine": "radiator_cooling",
            "turbine": "combustion_chamber",
            "transformer": "radiator_fins",
            "hvac_chiller": "condenser_barrel",
            "cnc_machine": "spindle_head",
        },
    },
    "high_vibration": {
        "label": "High Vibration",
        "affected_sensors": ["vibration", "rpm"],
        "suggested_inspection": (
            "Check shaft alignment, mounting bolts, rotor balance, and "
            "coupling elastomer wear."
        ),
        "component_map": {
            "generator": "alternator",
            "pump": "impeller_housing",
            "compressor": "screw_element",
            "vehicle_engine": "crankcase_drivetrain",
            "turbine": "compressor_rotor",
            "transformer": "core_tank",
            "hvac_chiller": "compressor_unit",
            "cnc_machine": "spindle_head",
        },
    },
    "pressure_drop": {
        "label": "Pressure Drop",
        "affected_sensors": ["pressure", "rpm"],
        "suggested_inspection": (
            "Inspect intake seals, pressure relief valve, suction strainer, "
            "and line gaskets for leaks."
        ),
        "component_map": {
            "generator": "fuel_tank",
            "pump": "suction_manifold",
            "compressor": "air_receiver_tank",
            "vehicle_engine": "turbo_intake",
            "turbine": "intake_diffuser",
            "transformer": "conservator_tank",
            "hvac_chiller": "evaporator_vessel",
            "cnc_machine": "coolant_manifold",
        },
    },
    "oil_leak": {
        "label": "Oil Leak",
        "affected_sensors": ["oil_level", "pressure", "temperature"],
        "suggested_inspection": (
            "Check sump gasket, oil filter housing, drain plug torque, and "
            "lubrication feed lines."
        ),
        "component_map": {
            "generator": "engine_block",
            "pump": "seal_chamber",
            "compressor": "oil_separator",
            "vehicle_engine": "oil_sump_block",
            "turbine": "bearing_sump",
            "transformer": "core_tank",
            "hvac_chiller": "compressor_unit",
            "cnc_machine": "hydraulic_pack",
        },
    },
    "bearing_wear": {
        "label": "Bearing Wear",
        "affected_sensors": ["vibration", "temperature", "current_load"],
        "suggested_inspection": (
            "Perform acoustic bearing check, verify grease lubrication intervals, "
            "and schedule bearing race replacement."
        ),
        "component_map": {
            "generator": "alternator",
            "pump": "bearing_pedestal",
            "compressor": "drive_motor",
            "vehicle_engine": "alternator_pulley",
            "turbine": "bearing_sump",
            "transformer": "tap_changer",
            "hvac_chiller": "fan_deck",
            "cnc_machine": "linear_gantry",
        },
    },
}

ASSET_TYPE_SPECS: dict[str, dict[str, Any]] = {
    "generator": {
        "label": "Diesel / Backup Generator",
        "default_category": "Power Generation",
        "baselines": {
            "temperature": {"mean": 74.0, "std": 1.8, "min": 62.0, "max": 86.0, "warn": 90.0, "crit": 102.0},
            "vibration": {"mean": 2.4, "std": 0.25, "min": 1.4, "max": 3.6, "warn": 4.5, "crit": 6.5},
            "pressure": {"mean": 4.4, "std": 0.15, "min": 3.6, "max": 5.2, "warn_low": 3.1, "crit_low": 2.3},
            "oil_level": {"mean": 86.0, "std": 0.8, "min": 72.0, "max": 98.0, "warn_low": 65.0, "crit_low": 48.0},
            "rpm": {"mean": 1800.0, "std": 12.0, "min": 1740.0, "max": 1860.0, "warn_dev": 90.0, "crit_dev": 180.0},
            "current_load": {"mean": 68.0, "std": 3.5, "min": 45.0, "max": 92.0, "warn": 96.0, "crit": 108.0},
        },
    },
    "pump": {
        "label": "Industrial Centrifugal Pump",
        "default_category": "Fluid Handling",
        "baselines": {
            "temperature": {"mean": 58.0, "std": 1.5, "min": 46.0, "max": 70.0, "warn": 76.0, "crit": 88.0},
            "vibration": {"mean": 2.8, "std": 0.30, "min": 1.6, "max": 4.0, "warn": 4.8, "crit": 6.8},
            "pressure": {"mean": 6.8, "std": 0.20, "min": 5.8, "max": 7.8, "warn_low": 5.0, "crit_low": 3.8},
            "oil_level": {"mean": 84.0, "std": 0.8, "min": 70.0, "max": 96.0, "warn_low": 62.0, "crit_low": 45.0},
            "rpm": {"mean": 2950.0, "std": 20.0, "min": 2850.0, "max": 3050.0, "warn_dev": 140.0, "crit_dev": 260.0},
            "current_load": {"mean": 42.0, "std": 2.2, "min": 28.0, "max": 60.0, "warn": 66.0, "crit": 76.0},
        },
    },
    "compressor": {
        "label": "Rotary Screw Air Compressor",
        "default_category": "Compressed Air",
        "baselines": {
            "temperature": {"mean": 80.0, "std": 2.0, "min": 68.0, "max": 92.0, "warn": 96.0, "crit": 108.0},
            "vibration": {"mean": 3.1, "std": 0.32, "min": 1.8, "max": 4.4, "warn": 5.2, "crit": 7.2},
            "pressure": {"mean": 8.5, "std": 0.22, "min": 7.4, "max": 9.6, "warn_low": 6.5, "crit_low": 5.0},
            "oil_level": {"mean": 82.0, "std": 0.9, "min": 68.0, "max": 96.0, "warn_low": 60.0, "crit_low": 42.0},
            "rpm": {"mean": 3400.0, "std": 25.0, "min": 3280.0, "max": 3520.0, "warn_dev": 180.0, "crit_dev": 320.0},
            "current_load": {"mean": 58.0, "std": 2.8, "min": 40.0, "max": 78.0, "warn": 84.0, "crit": 94.0},
        },
    },
    "vehicle_engine": {
        "label": "Heavy-Duty Vehicle Engine",
        "default_category": "Mobile Propulsion",
        "baselines": {
            "temperature": {"mean": 86.0, "std": 2.2, "min": 74.0, "max": 98.0, "warn": 102.0, "crit": 114.0},
            "vibration": {"mean": 3.4, "std": 0.35, "min": 2.0, "max": 4.8, "warn": 5.8, "crit": 8.0},
            "pressure": {"mean": 3.9, "std": 0.16, "min": 3.1, "max": 4.7, "warn_low": 2.6, "crit_low": 1.9},
            "oil_level": {"mean": 85.0, "std": 0.8, "min": 70.0, "max": 98.0, "warn_low": 62.0, "crit_low": 45.0},
            "rpm": {"mean": 2200.0, "std": 35.0, "min": 1950.0, "max": 2450.0, "warn_dev": 280.0, "crit_dev": 450.0},
            "current_load": {"mean": 72.0, "std": 4.0, "min": 45.0, "max": 98.0, "warn": 104.0, "crit": 116.0},
        },
    },
    "turbine": {
        "label": "Gas / Micro Power Turbine",
        "default_category": "Turbomachinery",
        "baselines": {
            "temperature": {"mean": 92.0, "std": 2.4, "min": 78.0, "max": 106.0, "warn": 112.0, "crit": 124.0},
            "vibration": {"mean": 2.2, "std": 0.24, "min": 1.1, "max": 3.4, "warn": 4.2, "crit": 6.0},
            "pressure": {"mean": 11.2, "std": 0.30, "min": 9.8, "max": 12.6, "warn_low": 8.6, "crit_low": 6.8},
            "oil_level": {"mean": 88.0, "std": 0.8, "min": 74.0, "max": 98.0, "warn_low": 66.0, "crit_low": 50.0},
            "rpm": {"mean": 8400.0, "std": 55.0, "min": 8150.0, "max": 8650.0, "warn_dev": 320.0, "crit_dev": 550.0},
            "current_load": {"mean": 84.0, "std": 4.2, "min": 55.0, "max": 110.0, "warn": 116.0, "crit": 128.0},
        },
    },
    "transformer": {
        "label": "High-Voltage Power Transformer",
        "default_category": "Grid Substation",
        "baselines": {
            "temperature": {"mean": 64.0, "std": 1.6, "min": 50.0, "max": 78.0, "warn": 84.0, "crit": 96.0},
            "vibration": {"mean": 1.2, "std": 0.15, "min": 0.5, "max": 2.0, "warn": 2.6, "crit": 3.8},
            "pressure": {"mean": 2.4, "std": 0.10, "min": 1.8, "max": 3.0, "warn_low": 1.4, "crit_low": 0.9},
            "oil_level": {"mean": 92.0, "std": 0.6, "min": 80.0, "max": 99.0, "warn_low": 74.0, "crit_low": 58.0},
            "rpm": {"mean": 1200.0, "std": 10.0, "min": 1120.0, "max": 1280.0, "warn_dev": 95.0, "crit_dev": 180.0},
            "current_load": {"mean": 115.0, "std": 5.0, "min": 70.0, "max": 150.0, "warn": 160.0, "crit": 178.0},
        },
    },
    "hvac_chiller": {
        "label": "Industrial HVAC Chiller",
        "default_category": "Thermal Management",
        "baselines": {
            "temperature": {"mean": 48.0, "std": 1.4, "min": 36.0, "max": 60.0, "warn": 66.0, "crit": 78.0},
            "vibration": {"mean": 2.0, "std": 0.22, "min": 1.0, "max": 3.1, "warn": 3.8, "crit": 5.4},
            "pressure": {"mean": 9.4, "std": 0.24, "min": 8.2, "max": 10.6, "warn_low": 7.2, "crit_low": 5.6},
            "oil_level": {"mean": 85.0, "std": 0.8, "min": 72.0, "max": 97.0, "warn_low": 64.0, "crit_low": 48.0},
            "rpm": {"mean": 1750.0, "std": 14.0, "min": 1680.0, "max": 1820.0, "warn_dev": 110.0, "crit_dev": 210.0},
            "current_load": {"mean": 62.0, "std": 3.0, "min": 40.0, "max": 86.0, "warn": 92.0, "crit": 104.0},
        },
    },
    "cnc_machine": {
        "label": "5-Axis CNC Machining Center",
        "default_category": "Precision Manufacturing",
        "baselines": {
            "temperature": {"mean": 54.0, "std": 1.5, "min": 42.0, "max": 66.0, "warn": 72.0, "crit": 84.0},
            "vibration": {"mean": 1.8, "std": 0.20, "min": 0.8, "max": 2.8, "warn": 3.6, "crit": 5.2},
            "pressure": {"mean": 6.2, "std": 0.18, "min": 5.2, "max": 7.2, "warn_low": 4.4, "crit_low": 3.2},
            "oil_level": {"mean": 87.0, "std": 0.7, "min": 74.0, "max": 98.0, "warn_low": 66.0, "crit_low": 50.0},
            "rpm": {"mean": 6000.0, "std": 45.0, "min": 5750.0, "max": 6250.0, "warn_dev": 260.0, "crit_dev": 480.0},
            "current_load": {"mean": 48.0, "std": 2.5, "min": 28.0, "max": 68.0, "warn": 76.0, "crit": 88.0},
        },
    },
}

EQUIPMENT_CATALOG: list[dict[str, Any]] = [
    {
        "id": "GEN-001",
        "name": "Generator 001",
        "asset_type": "generator",
        "category": "Power Generation (500 kVA Diesel)",
        "location": "Substation Bay A-1",
        "operating_hours": 1420.5,
        "last_maintenance": "2026-11-12",
        "baselines": {
            "temperature": {"mean": 74.0, "std": 1.8, "min": 62.0, "max": 86.0, "warn": 90.0, "crit": 102.0},
            "vibration": {"mean": 2.4, "std": 0.25, "min": 1.4, "max": 3.6, "warn": 4.5, "crit": 6.5},
            "pressure": {"mean": 4.4, "std": 0.15, "min": 3.6, "max": 5.2, "warn_low": 3.1, "crit_low": 2.3},
            "oil_level": {"mean": 86.0, "std": 0.8, "min": 72.0, "max": 98.0, "warn_low": 65.0, "crit_low": 48.0},
            "rpm": {"mean": 1800.0, "std": 12.0, "min": 1740.0, "max": 1860.0, "warn_dev": 90.0, "crit_dev": 180.0},
            "current_load": {"mean": 68.0, "std": 3.5, "min": 45.0, "max": 92.0, "warn": 96.0, "crit": 108.0},
        },
    },
    {
        "id": "GEN-002",
        "name": "Generator 002",
        "asset_type": "generator",
        "category": "Power Generation (350 kVA Backup)",
        "location": "Substation Bay A-2",
        "operating_hours": 985.2,
        "last_maintenance": "2026-11-20",
        "baselines": {
            "temperature": {"mean": 70.0, "std": 1.6, "min": 60.0, "max": 84.0, "warn": 88.0, "crit": 100.0},
            "vibration": {"mean": 2.1, "std": 0.22, "min": 1.2, "max": 3.3, "warn": 4.2, "crit": 6.2},
            "pressure": {"mean": 4.2, "std": 0.14, "min": 3.5, "max": 5.0, "warn_low": 3.0, "crit_low": 2.2},
            "oil_level": {"mean": 89.0, "std": 0.7, "min": 74.0, "max": 98.0, "warn_low": 65.0, "crit_low": 48.0},
            "rpm": {"mean": 1800.0, "std": 10.0, "min": 1740.0, "max": 1860.0, "warn_dev": 90.0, "crit_dev": 180.0},
            "current_load": {"mean": 54.0, "std": 3.0, "min": 35.0, "max": 85.0, "warn": 92.0, "crit": 104.0},
        },
    },
    {
        "id": "PUMP-001",
        "name": "Pump 001",
        "asset_type": "pump",
        "category": "Fluid Handling (Centrifugal High-Head)",
        "location": "Booster Station B-1",
        "operating_hours": 2140.0,
        "last_maintenance": "2026-10-29",
        "baselines": {
            "temperature": {"mean": 58.0, "std": 1.5, "min": 46.0, "max": 70.0, "warn": 76.0, "crit": 88.0},
            "vibration": {"mean": 2.8, "std": 0.30, "min": 1.6, "max": 4.0, "warn": 4.8, "crit": 6.8},
            "pressure": {"mean": 6.8, "std": 0.20, "min": 5.8, "max": 7.8, "warn_low": 5.0, "crit_low": 3.8},
            "oil_level": {"mean": 84.0, "std": 0.8, "min": 70.0, "max": 96.0, "warn_low": 62.0, "crit_low": 45.0},
            "rpm": {"mean": 2950.0, "std": 20.0, "min": 2850.0, "max": 3050.0, "warn_dev": 140.0, "crit_dev": 260.0},
            "current_load": {"mean": 42.0, "std": 2.2, "min": 28.0, "max": 60.0, "warn": 66.0, "crit": 76.0},
        },
    },
    {
        "id": "COMP-001",
        "name": "Compressor 001",
        "asset_type": "compressor",
        "category": "Compressed Air (Rotary Screw 90 kW)",
        "location": "Pneumatic Plant C-3",
        "operating_hours": 1765.8,
        "last_maintenance": "2026-11-05",
        "baselines": {
            "temperature": {"mean": 80.0, "std": 2.0, "min": 68.0, "max": 92.0, "warn": 96.0, "crit": 108.0},
            "vibration": {"mean": 3.1, "std": 0.32, "min": 1.8, "max": 4.4, "warn": 5.2, "crit": 7.2},
            "pressure": {"mean": 8.5, "std": 0.22, "min": 7.4, "max": 9.6, "warn_low": 6.5, "crit_low": 5.0},
            "oil_level": {"mean": 82.0, "std": 0.9, "min": 68.0, "max": 96.0, "warn_low": 60.0, "crit_low": 42.0},
            "rpm": {"mean": 3400.0, "std": 25.0, "min": 3280.0, "max": 3520.0, "warn_dev": 180.0, "crit_dev": 320.0},
            "current_load": {"mean": 58.0, "std": 2.8, "min": 40.0, "max": 78.0, "warn": 84.0, "crit": 94.0},
        },
    },
    {
        "id": "ENG-001",
        "name": "Vehicle Engine 001",
        "asset_type": "vehicle_engine",
        "category": "Mobile Propulsion (6-Cyl Turbo Diesel)",
        "location": "Motor Pool Yard D-1",
        "operating_hours": 640.4,
        "last_maintenance": "2026-11-26",
        "baselines": {
            "temperature": {"mean": 86.0, "std": 2.2, "min": 74.0, "max": 98.0, "warn": 102.0, "crit": 114.0},
            "vibration": {"mean": 3.4, "std": 0.35, "min": 2.0, "max": 4.8, "warn": 5.8, "crit": 8.0},
            "pressure": {"mean": 3.9, "std": 0.16, "min": 3.1, "max": 4.7, "warn_low": 2.6, "crit_low": 1.9},
            "oil_level": {"mean": 85.0, "std": 0.8, "min": 70.0, "max": 98.0, "warn_low": 62.0, "crit_low": 45.0},
            "rpm": {"mean": 2200.0, "std": 35.0, "min": 1950.0, "max": 2450.0, "warn_dev": 280.0, "crit_dev": 450.0},
            "current_load": {"mean": 72.0, "std": 4.0, "min": 45.0, "max": 98.0, "warn": 104.0, "crit": 116.0},
        },
    },
]

EQUIPMENT_BY_ID: dict[str, dict[str, Any]] = {item["id"]: item for item in EQUIPMENT_CATALOG}

THEME_COLORS = {
    "bg_primary": "#080D16",
    "bg_secondary": "#0D1421",
    "bg_card": "#111B2A",
    "bg_elevated": "#162235",
    "border": "#25354A",
    "cyan": "#27D8F2",
    "blue": "#4285F4",
    "green": "#22C55E",
    "amber": "#F5A623",
    "red": "#EF4444",
    "grey": "#64748B",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
}
