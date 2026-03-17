"""
Map Utilities
=============
Folium-based map rendering for distress reports.
"""

import folium
from folium import plugins
import pandas as pd
from typing import List, Dict


URGENCY_ICONS = {
    "CRITICAL": ("purple", "exclamation-sign"),
    "HIGH":     ("red",    "fire"),
    "MEDIUM":   ("orange", "warning-sign"),
    "LOW":      ("green",  "info-sign"),
}

STATUS_OPACITY = {
    "active":        1.0,
    "dispatched":    0.85,
    "investigating": 0.75,
    "resolved":      0.45,
    "acknowledged":  0.60,
}


def build_live_map(df: pd.DataFrame, center_lat: float = 22.5, center_lon: float = 80.0,
                   zoom: int = 5, filter_min_urgency: int = 0) -> folium.Map:
    """
    Build a Folium map with distress markers, heatmap layer, and cluster layer.
    """
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles="CartoDB dark_matter",
        prefer_canvas=True,
    )

    # Heatmap layer
    heat_data = []
    for _, row in df.iterrows():
        if row.get("urgency_level", 0) >= filter_min_urgency:
            weight = (row.get("urgency_score", 0.5) + 0.2) * row.get("urgency_level", 1)
            heat_data.append([row["latitude"], row["longitude"], weight])

    if heat_data:
        plugins.HeatMap(
            heat_data,
            radius=30,
            blur=20,
            gradient={0.2: "blue", 0.5: "lime", 0.8: "orange", 1.0: "red"},
            min_opacity=0.35,
        ).add_to(m)

    # Marker cluster
    marker_cluster = plugins.MarkerCluster(
        options={"maxClusterRadius": 60, "disableClusteringAtZoom": 11}
    ).add_to(m)

    for _, row in df.iterrows():
        level = row.get("urgency_level", 0)
        if level < filter_min_urgency:
            continue

        label = row.get("urgency_label", "LOW")
        icon_color, icon_name = URGENCY_ICONS.get(label, ("gray", "question-sign"))
        opacity = STATUS_OPACITY.get(row.get("status", "active"), 1.0)

        popup_html = _build_popup(row)
        tooltip = f"{row.get('urgency_emoji', '')} {label} — {row.get('location_name', 'Unknown')}"

        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=tooltip,
            icon=folium.Icon(
                color=icon_color,
                icon=icon_name,
                prefix="glyphicon",
            ),
        ).add_to(marker_cluster)

        # Urgency radius circle
        if level >= 2:
            folium.Circle(
                location=[row["latitude"], row["longitude"]],
                radius=level * 3000,
                color=row.get("urgency_color", "#ef4444"),
                fill=True,
                fill_opacity=0.07,
                weight=1.5,
                opacity=opacity,
            ).add_to(m)

    # Scale & layer controls
    folium.LayerControl().add_to(m)
    plugins.MiniMap(toggle_display=True).add_to(m)
    plugins.Fullscreen().add_to(m)

    return m


def _build_popup(row: pd.Series) -> str:
    status_badge = {
        "active": "🔴 Active",
        "dispatched": "🚑 Dispatched",
        "investigating": "🔍 Investigating",
        "resolved": "✅ Resolved",
        "acknowledged": "👁 Acknowledged",
    }.get(row.get("status", "active"), row.get("status", "active"))

    ts = str(row.get("timestamp", ""))[:16].replace("T", " ")

    return f"""
    <div style="font-family:Arial,sans-serif;min-width:250px;max-width:300px;">
        <div style="background:{row.get('urgency_color','#666')};color:white;
                    padding:8px 12px;border-radius:6px 6px 0 0;font-weight:bold;font-size:13px;">
            {row.get('urgency_emoji','')} {row.get('urgency_label','UNKNOWN')} ALERT — #{row.get('id','')}
        </div>
        <div style="padding:10px 12px;background:#1a1a2e;color:#e0e0e0;border-radius:0 0 6px 6px;">
            <p style="margin:4px 0;font-size:12px;color:#aaa;">📍 {row.get('location_name','Unknown')}</p>
            <p style="margin:6px 0;font-size:13px;line-height:1.4;color:#fff;">
                "{str(row.get('message',''))[:120]}..."
            </p>
            <hr style="border-color:#333;margin:8px 0"/>
            <p style="margin:3px 0;font-size:11px;">👤 <b>{row.get('reporter_name','Anonymous')}</b></p>
            <p style="margin:3px 0;font-size:11px;">📊 Confidence: <b>{int(row.get('confidence',0)*100)}%</b></p>
            <p style="margin:3px 0;font-size:11px;">⚡ Urgency Score: <b>{row.get('urgency_score',0):.2f}</b></p>
            <p style="margin:3px 0;font-size:11px;">🕐 {ts}</p>
            <p style="margin:6px 0 0 0;font-size:11px;">Status: <b>{status_badge}</b></p>
        </div>
    </div>
    """


def get_india_cities() -> List[Dict]:
    """Return list of major Indian cities for location selection."""
    return [
        {"name": "Custom (enter coordinates)", "lat": None, "lon": None},
        {"name": "New Delhi", "lat": 28.6139, "lon": 77.2090},
        {"name": "Mumbai", "lat": 19.0760, "lon": 72.8777},
        {"name": "Bengaluru", "lat": 12.9716, "lon": 77.5946},
        {"name": "Chennai", "lat": 13.0827, "lon": 80.2707},
        {"name": "Kolkata", "lat": 22.5726, "lon": 88.3639},
        {"name": "Hyderabad", "lat": 17.3850, "lon": 78.4867},
        {"name": "Ahmedabad", "lat": 23.0225, "lon": 72.5714},
        {"name": "Pune", "lat": 18.5204, "lon": 73.8567},
        {"name": "Jaipur", "lat": 26.9124, "lon": 75.7873},
        {"name": "Lucknow", "lat": 26.8467, "lon": 80.9462},
        {"name": "Patna", "lat": 25.5941, "lon": 85.1376},
        {"name": "Bhopal", "lat": 23.2599, "lon": 77.4126},
        {"name": "Chandigarh", "lat": 30.7333, "lon": 76.7794},
        {"name": "Shimla", "lat": 31.1048, "lon": 77.1734},
        {"name": "Srinagar", "lat": 34.0837, "lon": 74.7973},
        {"name": "Guwahati", "lat": 26.1445, "lon": 91.7362},
        {"name": "Kochi", "lat": 9.9312, "lon": 76.2673},
        {"name": "Visakhapatnam", "lat": 17.6868, "lon": 83.2185},
        {"name": "Nagpur", "lat": 21.1458, "lon": 79.0882},
        {"name": "Surat", "lat": 21.1702, "lon": 72.8311},
        {"name": "Amritsar", "lat": 31.6340, "lon": 74.8723},
        {"name": "Varanasi", "lat": 25.3176, "lon": 82.9739},
        {"name": "Indore", "lat": 22.7196, "lon": 75.8577},
        {"name": "Coimbatore", "lat": 11.0168, "lon": 76.9558},
    ]
