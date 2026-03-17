"""
CrisisNet — Real-Time Distress Reporting & Visualization System
===============================================================
A machine-learning powered emergency response platform for civilians and authorities.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from streamlit_folium import st_folium
import time
import datetime
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from models.urgency_classifier import DistressUrgencyClassifier, URGENCY_LEVELS
from utils.report_store import (
    load_reports, save_report, get_reports_df,
    update_report_status, clear_all_reports, seed_demo_data,
)
from utils.map_utils import build_live_map, get_india_cities

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CrisisNet — Distress Intelligence",
    page_icon="🆘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;700&display=swap');

:root {
    --bg: #0a0e1a;
    --surface: #111827;
    --surface2: #1f2937;
    --border: #374151;
    --accent: #f43f5e;
    --accent2: #818cf8;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --critical: #7c3aed;
    --high: #ef4444;
    --medium: #f59e0b;
    --low: #22c55e;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.stApp { background: var(--bg); }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}

/* Header */
.crisis-header {
    background: linear-gradient(135deg, #0a0e1a 0%, #1a0a2e 50%, #0a1a2e 100%);
    border: 1px solid #f43f5e33;
    border-radius: 12px;
    padding: 24px 32px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.crisis-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, #f43f5e11 0%, transparent 60%);
    animation: pulse 4s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { transform: scale(1); opacity: 0.5; }
    50% { transform: scale(1.1); opacity: 1; }
}
.crisis-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    color: #f43f5e;
    letter-spacing: -1px;
    text-shadow: 0 0 30px #f43f5e66;
    margin: 0;
}
.crisis-subtitle {
    color: var(--muted);
    font-size: 0.9rem;
    margin-top: 6px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* Metric cards */
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    line-height: 1;
}
.metric-label {
    color: var(--muted);
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 6px;
}

/* Urgency badges */
.badge-critical { background: #7c3aed22; border: 1px solid #7c3aed; color: #a78bfa; border-radius: 6px; padding: 3px 10px; font-size: 0.75rem; font-weight: 700; }
.badge-high     { background: #ef444422; border: 1px solid #ef4444; color: #fca5a5; border-radius: 6px; padding: 3px 10px; font-size: 0.75rem; font-weight: 700; }
.badge-medium   { background: #f59e0b22; border: 1px solid #f59e0b; color: #fcd34d; border-radius: 6px; padding: 3px 10px; font-size: 0.75rem; font-weight: 700; }
.badge-low      { background: #22c55e22; border: 1px solid #22c55e; color: #86efac; border-radius: 6px; padding: 3px 10px; font-size: 0.75rem; font-weight: 700; }

/* Report card */
.report-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 12px;
    border-left: 4px solid var(--border);
    transition: all 0.2s;
}
.report-card:hover { border-color: var(--accent2); }

/* Model card */
.model-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    height: 100%;
}

/* Prediction result */
.prediction-box {
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    margin: 16px 0;
}
.prediction-level {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
}

/* Alert ticker */
.ticker {
    background: #1a0a0a;
    border: 1px solid #f43f5e44;
    border-radius: 8px;
    padding: 10px 16px;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    color: #f43f5e;
    overflow: hidden;
}

/* Buttons */
.stButton button {
    background: linear-gradient(135deg, #f43f5e, #e11d48) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 10px 24px !important;
    transition: all 0.2s !important;
}
.stButton button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px #f43f5e44 !important;
}

/* Input fields */
.stTextInput input, .stTextArea textarea, .stSelectbox select {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface);
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: var(--muted);
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: white !important;
}

/* Live indicator */
.live-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    background: #22c55e;
    border-radius: 50%;
    animation: blink 1.5s ease-in-out infinite;
    margin-right: 6px;
}
@keyframes blink {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.2; }
}

/* Divider */
hr { border-color: var(--border) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "classifier" not in st.session_state:
    with st.spinner("⚡ Initializing ML models..."):
        st.session_state.classifier = DistressUrgencyClassifier()

if "demo_seeded" not in st.session_state:
    if len(load_reports()) == 0:
        seed_demo_data()
    st.session_state.demo_seeded = True

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "selected_model_tab" not in st.session_state:
    st.session_state.selected_model_tab = "ensemble"


clf = st.session_state.classifier


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:12px 0 20px;'>
        <span style='font-size:2.5rem;'>🆘</span>
        <div style='font-family:Space Mono,monospace;font-size:1.1rem;color:#f43f5e;font-weight:700;'>CrisisNet</div>
        <div style='font-size:0.7rem;color:#64748b;letter-spacing:2px;'>DISTRESS INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Live indicator
    df_all = get_reports_df()
    active_count = len(df_all[df_all["status"] == "active"]) if not df_all.empty else 0
    critical_count = len(df_all[df_all["urgency_label"] == "CRITICAL"]) if not df_all.empty else 0

    st.markdown(f"""
    <div style='background:#111827;border:1px solid #1f2937;border-radius:10px;padding:14px;margin-bottom:16px;'>
        <div style='font-size:0.7rem;color:#64748b;letter-spacing:2px;margin-bottom:8px;'>SYSTEM STATUS</div>
        <div style='display:flex;align-items:center;gap:8px;margin-bottom:6px;'>
            <span class='live-dot'></span>
            <span style='font-size:0.85rem;color:#22c55e;font-weight:600;'>ONLINE</span>
        </div>
        <div style='font-size:0.8rem;color:#94a3b8;'>Active Incidents: <b style='color:#f1f5f9;'>{active_count}</b></div>
        <div style='font-size:0.8rem;color:#94a3b8;'>Critical Alerts: <b style='color:#a78bfa;'>{critical_count}</b></div>
        <div style='font-size:0.8rem;color:#94a3b8;'>ML Engine: <b style='color:#f1f5f9;'>Ensemble (LR+RF+GBM)</b></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 🗺️ Map Filters")
    urgency_filter = st.selectbox(
        "Min urgency to show",
        options=[0, 1, 2, 3],
        format_func=lambda x: URGENCY_LEVELS[x]["label"],
        index=0,
    )

    status_filter = st.multiselect(
        "Filter by status",
        options=["active", "dispatched", "investigating", "resolved", "acknowledged"],
        default=["active", "dispatched", "investigating"],
    )

    st.markdown("---")
    st.markdown("#### ⚙️ Admin Tools")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🌱 Reseed", use_container_width=True):
            seed_demo_data()
            st.success("Demo data reloaded!")
            st.rerun()
    with col_b:
        if st.button("🗑️ Clear", use_container_width=True):
            clear_all_reports()
            st.warning("All reports cleared.")
            st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem;color:#475569;text-align:center;line-height:1.6;'>
        Built with Streamlit + scikit-learn<br>
        TF-IDF · LR · RF · GBM Ensemble<br>
        <b style='color:#818cf8;'>v1.0.0</b>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class='crisis-header'>
    <p class='crisis-title'>🆘 CrisisNet</p>
    <p class='crisis-subtitle'>Real-Time Distress Reporting & ML-Powered Response Intelligence</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TOP METRICS
# ─────────────────────────────────────────────
df = get_reports_df()
if not df.empty and status_filter:
    df_filtered = df[df["status"].isin(status_filter)]
else:
    df_filtered = df

total = len(df)
critical_n = len(df[df["urgency_label"] == "CRITICAL"]) if not df.empty else 0
high_n = len(df[df["urgency_label"] == "HIGH"]) if not df.empty else 0
resolved_n = len(df[df["status"] == "resolved"]) if not df.empty else 0
avg_score = df["urgency_score"].mean() if not df.empty and "urgency_score" in df.columns else 0

c1, c2, c3, c4, c5 = st.columns(5)
metrics = [
    (c1, str(total), "Total Reports", "#818cf8"),
    (c2, str(critical_n), "🚨 Critical", "#a78bfa"),
    (c3, str(high_n), "🔴 High", "#fca5a5"),
    (c4, str(resolved_n), "✅ Resolved", "#86efac"),
    (c5, f"{avg_score:.2f}", "Avg Urgency", "#fcd34d"),
]

for col, val, label, color in metrics:
    with col:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value' style='color:{color};'>{val}</div>
            <div class='metric-label'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────
tab_report, tab_map, tab_dashboard, tab_models, tab_admin = st.tabs([
    "📝 Submit Report",
    "🗺️ Live Map",
    "📊 Dashboard",
    "🤖 ML Models",
    "🛡️ Authority View",
])


# ═══════════════════════════════════════════════
# TAB 1: SUBMIT REPORT
# ═══════════════════════════════════════════════
with tab_report:
    st.markdown("### 📝 Report an Emergency")

    col_form, col_preview = st.columns([3, 2])

    with col_form:
        st.markdown("""
        <div style='background:#111827;border:1px solid #374151;border-radius:10px;padding:20px;'>
        <div style='color:#94a3b8;font-size:0.8rem;margin-bottom:16px;letter-spacing:1px;'>
        YOUR REPORT WILL BE ANALYZED BY OUR ML ENGINE AND DISPATCHED TO AUTHORITIES INSTANTLY.
        </div>
        """, unsafe_allow_html=True)

        reporter_name = st.text_input(
            "Your Name (optional)",
            placeholder="Anonymous Citizen",
        )

        contact = st.text_input(
            "Contact Number (optional)",
            placeholder="+91 XXXXX XXXXX",
        )

        cities = get_india_cities()
        city_names = [c["name"] for c in cities]
        selected_city = st.selectbox("📍 Select Location", city_names)

        city_obj = next((c for c in cities if c["name"] == selected_city), None)

        if city_obj and city_obj["lat"] is None:
            col_lat, col_lon = st.columns(2)
            with col_lat:
                lat = st.number_input("Latitude", value=20.0, format="%.4f")
            with col_lon:
                lon = st.number_input("Longitude", value=78.0, format="%.4f")
            location_name = st.text_input("Location Name", placeholder="e.g. Near Nehru Park Gate 3")
        else:
            lat = city_obj["lat"] if city_obj else 20.0
            lon = city_obj["lon"] if city_obj else 78.0
            location_name = selected_city

        message = st.text_area(
            "🆘 Describe the Emergency",
            placeholder="Describe what's happening, how many people are affected, and any other relevant details...",
            height=140,
        )

        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("🚨 Submit Emergency Report", use_container_width=True):
            if not message.strip():
                st.error("Please describe the emergency.")
            elif len(message.strip()) < 10:
                st.error("Please provide more details about the emergency.")
            else:
                with st.spinner("🤖 ML model analyzing urgency..."):
                    prediction = clf.predict(message)
                    time.sleep(0.4)

                report = {
                    "message": message,
                    "reporter_name": reporter_name or "Anonymous",
                    "contact": contact or "N/A",
                    "location_name": location_name,
                    "latitude": float(lat),
                    "longitude": float(lon),
                    **prediction,
                    "status": "active",
                }

                report_id = save_report(report)
                st.session_state.last_prediction = {**prediction, "id": report_id, "message": message}

                urgency_label = prediction["urgency_label"]
                if urgency_label == "CRITICAL":
                    st.error(f"🚨 CRITICAL ALERT #{report_id} — Authorities notified with highest priority!")
                elif urgency_label == "HIGH":
                    st.warning(f"🔴 HIGH urgency report #{report_id} submitted. Help is on the way.")
                elif urgency_label == "MEDIUM":
                    st.info(f"🟡 MEDIUM urgency report #{report_id} logged and under review.")
                else:
                    st.success(f"🟢 LOW urgency report #{report_id} registered.")

                st.rerun()

    with col_preview:
        st.markdown("### 🤖 ML Prediction")
        pred = st.session_state.last_prediction

        if pred is None:
            st.markdown("""
            <div style='background:#111827;border:2px dashed #374151;border-radius:12px;
                        padding:40px 20px;text-align:center;'>
                <div style='font-size:3rem;margin-bottom:12px;'>🔍</div>
                <div style='color:#475569;'>Submit a report to see<br>ML urgency analysis here</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            color = pred["urgency_color"]
            st.markdown(f"""
            <div class='prediction-box' style='background:{color}22;border:2px solid {color};'>
                <div style='font-size:2.5rem;'>{pred['urgency_emoji']}</div>
                <div class='prediction-level' style='color:{color};'>{pred['urgency_label']}</div>
                <div style='color:#94a3b8;font-size:0.85rem;margin-top:8px;'>
                    Confidence: <b style='color:#f1f5f9;'>{int(pred['confidence']*100)}%</b> &nbsp;|&nbsp;
                    Score: <b style='color:#f1f5f9;'>{pred['urgency_score']:.3f}</b>
                </div>
                <div style='color:#64748b;font-size:0.75rem;margin-top:6px;'>Report ID: #{pred['id']}</div>
            </div>
            """, unsafe_allow_html=True)

            # Ensemble probabilities
            if pred.get("ensemble_proba"):
                st.markdown("**Probability Distribution**")
                proba_data = pred["ensemble_proba"]
                labels = list(proba_data.keys())
                values = [v * 100 for v in proba_data.values()]
                colors_map = {
                    "LOW": "#22c55e", "MEDIUM": "#f59e0b",
                    "HIGH": "#ef4444", "CRITICAL": "#7c3aed"
                }

                fig = go.Figure(go.Bar(
                    x=labels,
                    y=values,
                    marker_color=[colors_map.get(l, "#818cf8") for l in labels],
                    text=[f"{v:.1f}%" for v in values],
                    textposition="outside",
                ))
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#94a3b8",
                    margin=dict(t=10, b=10, l=10, r=10),
                    height=200,
                    yaxis=dict(showgrid=False, showticklabels=False),
                    xaxis=dict(showgrid=False),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

            # Message snippet
            st.markdown(f"""
            <div style='background:#111827;border-radius:8px;padding:12px;
                        border-left:3px solid {color};font-size:0.85rem;color:#94a3b8;'>
                "{pred['message'][:120]}..."
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# TAB 2: LIVE MAP
# ═══════════════════════════════════════════════
with tab_map:
    st.markdown("""
    <div style='display:flex;align-items:center;gap:10px;margin-bottom:16px;'>
        <span class='live-dot'></span>
        <span style='font-family:Space Mono,monospace;font-size:1rem;font-weight:700;'>LIVE INCIDENT MAP</span>
        <span style='font-size:0.75rem;color:#64748b;'>Auto-refresh every 30s</span>
    </div>
    """, unsafe_allow_html=True)

    df_map = get_reports_df()

    if not df_map.empty:
        if status_filter:
            df_map = df_map[df_map["status"].isin(status_filter)]
        df_map = df_map[df_map["urgency_level"] >= urgency_filter]

    if df_map.empty:
        st.info("No incidents match current filters. Try adjusting the sidebar filters.")
    else:
        map_obj = build_live_map(
            df_map,
            center_lat=22.0,
            center_lon=79.0,
            zoom=5,
            filter_min_urgency=urgency_filter,
        )
        st_folium(map_obj, width=None, height=560, returned_objects=[])

    # Recent critical alerts ticker
    df_critical = get_reports_df()
    if not df_critical.empty:
        crits = df_critical[df_critical["urgency_label"].isin(["CRITICAL", "HIGH"])].head(5)
        if not crits.empty:
            ticker_items = " &nbsp;|&nbsp; ".join([
                f"🚨 #{r['id']} {r['location_name']} — {str(r['message'])[:60]}..."
                for _, r in crits.iterrows()
            ])
            st.markdown(f"""
            <div class='ticker'>
                ⚡ ALERT FEED &nbsp;→&nbsp; {ticker_items}
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# TAB 3: DASHBOARD
# ═══════════════════════════════════════════════
with tab_dashboard:
    st.markdown("### 📊 Analytics Dashboard")

    df_dash = get_reports_df()

    if df_dash.empty:
        st.info("No reports yet. Submit some reports or reseed demo data.")
    else:
        c1, c2 = st.columns(2)

        # Urgency distribution donut
        with c1:
            urgency_counts = df_dash["urgency_label"].value_counts().reset_index()
            urgency_counts.columns = ["Urgency", "Count"]
            color_map = {
                "CRITICAL": "#7c3aed", "HIGH": "#ef4444",
                "MEDIUM": "#f59e0b", "LOW": "#22c55e"
            }
            fig1 = px.pie(
                urgency_counts, names="Urgency", values="Count",
                title="Urgency Level Distribution",
                color="Urgency", color_discrete_map=color_map,
                hole=0.55,
            )
            fig1.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8", title_font_color="#f1f5f9",
                legend=dict(bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig1, use_container_width=True)

        # Status breakdown
        with c2:
            status_counts = df_dash["status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]
            fig2 = px.bar(
                status_counts, x="Status", y="Count",
                title="Reports by Response Status",
                color="Count",
                color_continuous_scale=["#1f2937", "#f43f5e"],
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8", title_font_color="#f1f5f9",
                showlegend=False, coloraxis_showscale=False,
                xaxis=dict(showgrid=False), yaxis=dict(showgrid=False, gridcolor="#1f2937"),
            )
            st.plotly_chart(fig2, use_container_width=True)

        # Timeline
        df_timeline = df_dash.copy()
        df_timeline["hour"] = df_timeline["timestamp"].dt.floor("H")
        timeline = df_timeline.groupby(["hour", "urgency_label"]).size().reset_index(name="count")

        fig3 = px.line(
            timeline, x="hour", y="count", color="urgency_label",
            title="Incident Timeline",
            color_discrete_map={
                "CRITICAL": "#7c3aed", "HIGH": "#ef4444",
                "MEDIUM": "#f59e0b", "LOW": "#22c55e"
            },
            markers=True,
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#94a3b8", title_font_color="#f1f5f9",
            xaxis=dict(showgrid=False, gridcolor="#1f2937"),
            yaxis=dict(showgrid=True, gridcolor="#1f2937"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            height=280,
        )
        st.plotly_chart(fig3, use_container_width=True)

        # Urgency score scatter
        if "latitude" in df_dash.columns and "longitude" in df_dash.columns:
            fig4 = px.scatter(
                df_dash,
                x="longitude", y="latitude",
                color="urgency_label",
                size="urgency_score",
                size_max=22,
                hover_name="location_name",
                hover_data=["message", "status", "confidence"],
                title="Geographic Urgency Scatter",
                color_discrete_map={
                    "CRITICAL": "#7c3aed", "HIGH": "#ef4444",
                    "MEDIUM": "#f59e0b", "LOW": "#22c55e"
                },
            )
            fig4.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0d1117",
                font_color="#94a3b8", title_font_color="#f1f5f9",
                xaxis=dict(showgrid=False), yaxis=dict(showgrid=False),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
                height=320,
            )
            st.plotly_chart(fig4, use_container_width=True)


# ═══════════════════════════════════════════════
# TAB 4: ML MODELS
# ═══════════════════════════════════════════════
with tab_models:
    st.markdown("### 🤖 ML Model Architecture & Tradeoffs")

    st.markdown("""
    <div style='background:#111827;border:1px solid #374151;border-radius:10px;
                padding:16px 20px;margin-bottom:20px;'>
        <b style='color:#818cf8;'>Ensemble Strategy</b>: CrisisNet combines three classical ML pipelines
        via <b>soft voting with weighted probabilities</b>: LR (25%) + RF (35%) + GBM (40%).
        This outperforms any single model and provides redundancy. DistilBERT is listed as an optional
        upgrade for high-stakes production environments.
    </div>
    """, unsafe_allow_html=True)

    model_info = clf.get_model_info()
    cols = st.columns(len(model_info))

    for i, (col, m) in enumerate(zip(cols, model_info)):
        with col:
            is_bert = m["key"] == "bert"
            border_color = "#818cf8" if not is_bert else "#334155"
            st.markdown(f"""
            <div class='model-card' style='border-color:{border_color};'>
                <div style='font-size:0.7rem;color:#64748b;text-transform:uppercase;
                            letter-spacing:1px;margin-bottom:8px;'>{m["type"]}</div>
                <div style='font-size:1rem;font-weight:700;color:#f1f5f9;margin-bottom:12px;'>
                    {m["name"]} {"🔒" if is_bert else ""}
                </div>
                <div style='font-size:0.8rem;color:#94a3b8;line-height:1.8;'>
                    <div>📊 Accuracy: <b style='color:#fcd34d;'>{m["accuracy"]}</b></div>
                    <div>⚡ Inference: <b style='color:#86efac;'>{m["inference_time"]}</b></div>
                    <div>💾 Memory: <b style='color:#93c5fd;'>{m["memory"]}</b></div>
                    {"<div>⚖️ Weight: <b style='color:#f43f5e;'>" + m["weight"] + "</b></div>" if not is_bert else ""}
                </div>
                <hr style='border-color:#1f2937;margin:10px 0;'/>
                <div style='font-size:0.75rem;'>
                    <div style='color:#86efac;margin-bottom:4px;'>✅ {m["pros"]}</div>
                    <div style='color:#fca5a5;margin-bottom:4px;'>⚠️ {m["cons"]}</div>
                    <div style='color:#93c5fd;'>🎯 Best for: {m["best_for"]}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Comparison table
    st.markdown("#### 📋 Full Tradeoff Comparison")
    comparison_df = pd.DataFrame(model_info)[
        ["name", "accuracy", "inference_time", "memory", "weight", "best_for"]
    ]
    comparison_df.columns = ["Model", "Accuracy", "Inference Time", "Memory", "Ensemble Weight", "Best For"]
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    # Live tester
    st.markdown("#### 🧪 Live Model Tester")
    test_msg = st.text_area(
        "Enter a message to test the ML pipeline",
        placeholder="e.g. Building on fire, 5 people trapped on third floor...",
        height=80,
    )
    if st.button("⚡ Run Prediction", key="test_btn"):
        if test_msg.strip():
            with st.spinner("Analyzing..."):
                result = clf.predict(test_msg)

            st.markdown(f"""
            <div class='prediction-box'
                 style='background:{result["urgency_color"]}22;border:2px solid {result["urgency_color"]};'>
                {result["urgency_emoji"]} <b style='color:{result["urgency_color"]};font-size:1.3rem;'>
                {result["urgency_label"]}</b> &nbsp;—&nbsp; Confidence: {int(result["confidence"]*100)}%
                &nbsp;|&nbsp; Score: {result["urgency_score"]:.3f}
            </div>
            """, unsafe_allow_html=True)

            if result.get("model_probas"):
                st.markdown("**Per-model probabilities:**")
                prob_rows = []
                for model_name, probas in result["model_probas"].items():
                    row = {"Model": model_name.upper()}
                    row.update({k: f"{v*100:.1f}%" for k, v in probas.items()})
                    prob_rows.append(row)
                st.dataframe(pd.DataFrame(prob_rows), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════
# TAB 5: AUTHORITY VIEW
# ═══════════════════════════════════════════════
with tab_admin:
    st.markdown("### 🛡️ Authority Command View")

    df_admin = get_reports_df()

    if df_admin.empty:
        st.info("No reports to display.")
    else:
        # Priority queue — active HIGH + CRITICAL
        priority_df = df_admin[
            (df_admin["urgency_label"].isin(["CRITICAL", "HIGH"])) &
            (df_admin["status"].isin(["active", "dispatched"]))
        ].copy()

        if not priority_df.empty:
            st.markdown(f"""
            <div style='background:#200a2e;border:1px solid #7c3aed;border-radius:10px;
                        padding:12px 16px;margin-bottom:20px;'>
                🚨 <b style='color:#a78bfa;'>{len(priority_df)} PRIORITY INCIDENTS</b>
                require immediate attention
            </div>
            """, unsafe_allow_html=True)

        # Report cards
        st.markdown("#### All Reports — Priority Sorted")
        df_sorted = df_admin.sort_values(
            ["urgency_level", "urgency_score"], ascending=[False, False]
        ).reset_index(drop=True)

        for _, row in df_sorted.iterrows():
            color = row.get("urgency_color", "#64748b")
            ts = str(row.get("timestamp", ""))[:16].replace("T", " ")

            with st.container():
                st.markdown(f"""
                <div class='report-card' style='border-left-color:{color};'>
                    <div style='display:flex;justify-content:space-between;align-items:center;'>
                        <span style='font-family:Space Mono,monospace;font-size:0.85rem;color:#64748b;'>
                            #{row.get("id","")} &nbsp;·&nbsp; {ts}
                        </span>
                        <span style='font-size:0.75rem;color:#94a3b8;'>
                            {row.get("urgency_emoji","")} {row.get("urgency_label","")}
                            &nbsp;|&nbsp; 📍 {row.get("location_name","")}
                            &nbsp;|&nbsp; 🎯 {row.get("confidence", 0)*100:.0f}%
                        </span>
                    </div>
                    <p style='margin:8px 0 4px;color:#f1f5f9;font-size:0.9rem;'>
                        {str(row.get("message",""))[:200]}
                    </p>
                    <div style='font-size:0.8rem;color:#64748b;'>
                        👤 {row.get("reporter_name","Anonymous")} &nbsp;·&nbsp;
                        📞 {row.get("contact","N/A")}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)
                report_id = row.get("id", "")
                current_status = row.get("status", "active")

                for status_val, label, col_btn in [
                    ("active",        "🔴 Active",      col_s1),
                    ("dispatched",    "🚑 Dispatch",    col_s2),
                    ("investigating", "🔍 Investigate", col_s3),
                    ("acknowledged",  "👁 Acknowledge", col_s4),
                    ("resolved",      "✅ Resolve",     col_s5),
                ]:
                    with col_btn:
                        is_current = current_status == status_val
                        btn_key = f"status_{report_id}_{status_val}"
                        if st.button(
                            label,
                            key=btn_key,
                            use_container_width=True,
                            disabled=is_current,
                        ):
                            update_report_status(report_id, status_val)
                            st.rerun()

                st.markdown("<hr style='border-color:#1f2937;margin:4px 0 16px;'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;padding:24px 0 8px;color:#374151;font-size:0.75rem;'>
    <b style='color:#475569;'>CrisisNet</b> — ML-Powered Emergency Response Intelligence Platform<br>
    Built with Streamlit · scikit-learn · Folium · Plotly
</div>
""", unsafe_allow_html=True)
