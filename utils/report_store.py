"""
Report Store
============
In-memory + JSON-backed store for distress reports.
In production, replace with PostgreSQL / Firebase / Redis.
"""

import json
import os
import uuid
import datetime
from typing import List, Dict, Optional
import pandas as pd


STORE_PATH = os.path.join("/tmp", "crisisnet_reports.json")


def _ensure_store():
    os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
    if not os.path.exists(STORE_PATH):
        with open(STORE_PATH, "w") as f:
            json.dump([], f)


def load_reports() -> List[Dict]:
    _ensure_store()
    try:
        with open(STORE_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return []


def save_report(report: Dict) -> str:
    reports = load_reports()
    report["id"] = str(uuid.uuid4())[:8].upper()
    report["timestamp"] = datetime.datetime.now().isoformat()
    reports.append(report)
    _ensure_store()
    with open(STORE_PATH, "w") as f:
        json.dump(reports, f, indent=2)
    return report["id"]


def get_report_by_id(report_id: str) -> Optional[Dict]:
    return next((r for r in load_reports() if r["id"] == report_id), None)


def update_report_status(report_id: str, status: str):
    reports = load_reports()
    for r in reports:
        if r["id"] == report_id:
            r["status"] = status
            r["updated_at"] = datetime.datetime.now().isoformat()
            break
    with open(STORE_PATH, "w") as f:
        json.dump(reports, f, indent=2)


def get_reports_df() -> pd.DataFrame:
    reports = load_reports()
    if not reports:
        return pd.DataFrame(columns=[
            "id", "timestamp", "message", "reporter_name", "location_name",
            "latitude", "longitude", "urgency_level", "urgency_label",
            "urgency_score", "confidence", "status", "contact"
        ])
    df = pd.DataFrame(reports)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp", ascending=False).reset_index(drop=True)


def clear_all_reports():
    _ensure_store()
    with open(STORE_PATH, "w") as f:
        json.dump([], f)


def seed_demo_data():
    """Seed realistic demo reports for demonstration."""
    import random
    demo_reports = [
        {
            "message": "Major building collapse near old market, at least 20 people trapped under rubble",
            "reporter_name": "Ramesh Kumar",
            "location_name": "Chandni Chowk, Delhi",
            "latitude": 28.6508, "longitude": 77.2311,
            "urgency_level": 3, "urgency_label": "CRITICAL",
            "urgency_score": 0.97, "confidence": 0.92,
            "urgency_color": "#7c3aed", "urgency_emoji": "🚨",
            "status": "active", "contact": "9876543210",
        },
        {
            "message": "Fire broke out in textile factory, workers unable to escape",
            "reporter_name": "Priya Sharma",
            "location_name": "Surat Industrial Area",
            "latitude": 21.1702, "longitude": 72.8311,
            "urgency_level": 2, "urgency_label": "HIGH",
            "urgency_score": 0.81, "confidence": 0.88,
            "urgency_color": "#ef4444", "urgency_emoji": "🔴",
            "status": "dispatched", "contact": "9123456789",
        },
        {
            "message": "Road accident with 3 vehicles near NH8, multiple people injured",
            "reporter_name": "Anil Verma",
            "location_name": "NH8, Gurugram",
            "latitude": 28.4595, "longitude": 77.0266,
            "urgency_level": 2, "urgency_label": "HIGH",
            "urgency_score": 0.74, "confidence": 0.79,
            "urgency_color": "#ef4444", "urgency_emoji": "🔴",
            "status": "active", "contact": "9988776655",
        },
        {
            "message": "Suspicious gas leak smell in apartment complex, residents evacuating",
            "reporter_name": "Meena Patel",
            "location_name": "Andheri West, Mumbai",
            "latitude": 19.1358, "longitude": 72.8267,
            "urgency_level": 1, "urgency_label": "MEDIUM",
            "urgency_score": 0.52, "confidence": 0.74,
            "urgency_color": "#f59e0b", "urgency_emoji": "🟡",
            "status": "investigating", "contact": "9765432100",
        },
        {
            "message": "Elderly person collapsed on street, unresponsive, need ambulance",
            "reporter_name": "Citizen",
            "location_name": "MG Road, Bengaluru",
            "latitude": 12.9756, "longitude": 77.6097,
            "urgency_level": 2, "urgency_label": "HIGH",
            "urgency_score": 0.78, "confidence": 0.84,
            "urgency_color": "#ef4444", "urgency_emoji": "🔴",
            "status": "resolved", "contact": "N/A",
        },
        {
            "message": "Pothole on the road causing traffic slowdown near bus stand",
            "reporter_name": "Suresh Das",
            "location_name": "Salt Lake, Kolkata",
            "latitude": 22.5726, "longitude": 88.4197,
            "urgency_level": 0, "urgency_label": "LOW",
            "urgency_score": 0.11, "confidence": 0.90,
            "urgency_color": "#22c55e", "urgency_emoji": "🟢",
            "status": "acknowledged", "contact": "9432198765",
        },
        {
            "message": "Flash floods in low-lying areas, families stranded on rooftops",
            "reporter_name": "District Admin",
            "location_name": "Patna Ghat Area",
            "latitude": 25.5941, "longitude": 85.1376,
            "urgency_level": 3, "urgency_label": "CRITICAL",
            "urgency_score": 0.95, "confidence": 0.91,
            "urgency_color": "#7c3aed", "urgency_emoji": "🚨",
            "status": "active", "contact": "9900887766",
        },
        {
            "message": "Power line down on road blocking traffic, sparks visible",
            "reporter_name": "Kavitha R",
            "location_name": "Anna Nagar, Chennai",
            "latitude": 13.0827, "longitude": 80.2707,
            "urgency_level": 1, "urgency_label": "MEDIUM",
            "urgency_score": 0.48, "confidence": 0.71,
            "urgency_color": "#f59e0b", "urgency_emoji": "🟡",
            "status": "active", "contact": "8877665544",
        },
    ]
    for r in demo_reports:
        r["id"] = str(uuid.uuid4())[:8].upper()
        r["timestamp"] = (
            datetime.datetime.now() - datetime.timedelta(minutes=random.randint(2, 180))
        ).isoformat()
    _ensure_store()
    with open(STORE_PATH, "w") as f:
        json.dump(demo_reports, f, indent=2)
