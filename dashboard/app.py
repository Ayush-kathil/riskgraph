
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import textwrap

from pathlib import Path

import os
import requests


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="RiskGraph | Financial Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
CASE_DIR = BASE_DIR / "artifacts" / "cases"


# ============================================================
# RISKGRAPH_LIVE_API_INTEGRATION_77D
# FASTAPI CLIENT
# ============================================================

try:
    _streamlit_secret_api_url = st.secrets.get("RISKGRAPH_API_URL", "")
except Exception:
    _streamlit_secret_api_url = ""

API_BASE_URL = (
    os.getenv("RISKGRAPH_API_URL")
    or _streamlit_secret_api_url
    or ""
).rstrip("/")



DEMO_DIR = Path(__file__).resolve().parent / "demo_data"
DEMO_MODE = not bool(API_BASE_URL)

def api_request_json(method, endpoint, payload=None, timeout=30):

    if not API_BASE_URL:
        return None, "Live backend is not configured. Public demo mode is active."

    url = f"{API_BASE_URL}{endpoint}"

    try:

        response = requests.request(
            method=method.upper(),
            url=url,
            json=payload,
            timeout=timeout
        )

        try:
            data = response.json()
        except Exception:
            data = {
                "response_text": response.text[:3000]
            }

        if not response.ok:
            return None, (
                f"HTTP {response.status_code}: "
                f"{data}"
            )

        return data, None

    except requests.exceptions.ConnectionError:

        return None, (
            "Cannot connect to RiskGraph FastAPI. "
            f"Check that the backend is running at {API_BASE_URL}."
        )

    except requests.exceptions.Timeout:

        return None, "RiskGraph API request timed out."

    except Exception as exc:

        return None, str(exc)


def api_get_json(endpoint, timeout=20):

    return api_request_json(
        "GET",
        endpoint,
        timeout=timeout
    )


def api_post_json(endpoint, payload, timeout=60):

    data, error = api_request_json(
        "POST",
        endpoint,
        payload=payload,
        timeout=timeout
    )

    if error or not isinstance(data, dict):
        return data, error

    # Normalize only the prediction route.
    if endpoint.rstrip("/") != "/predict":
        return data, error

    raw = data.get("prediction", data)

    if not isinstance(raw, dict):
        return data, error

    scores = raw.get("model_scores", {})

    if not isinstance(scores, dict):
        scores = {}

    lightgbm_score = scores.get(
        "lightgbm",
        raw.get("lightgbm_probability")
    )

    graphsage_score = scores.get(
        "graphsage",
        scores.get(
            "temporal_graphsage",
            raw.get("graphsage_probability")
        )
    )

    hybrid_score = scores.get(
        "hybrid",
        raw.get(
            "hybrid_probability",
            raw.get("fraud_probability")
        )
    )

    threshold = raw.get(
        "threshold",
        data.get("threshold")
    )

    alert_status = raw.get("alert_status")

    if alert_status is None and hybrid_score is not None and threshold is not None:
        alert_status = (
            "above_threshold"
            if float(hybrid_score) >= float(threshold)
            else "below_threshold"
        )

    risk_level = raw.get("risk_level")

    if risk_level is None:
        risk_level = (
            "High"
            if alert_status == "above_threshold"
            else "Low"
        )

    normalized = dict(raw)

    normalized.update({

        "node_id": data.get(
            "node_id",
            raw.get(
                "node_id",
                (payload or {}).get("node_id")
            )
        ),

        "lightgbm_probability": lightgbm_score,
        "graphsage_probability": graphsage_score,
        "hybrid_probability": hybrid_score,
        "fraud_probability": hybrid_score,

        "threshold": threshold,
        "alert_status": alert_status,
        "risk_level": risk_level,

        "fraud_confirmed": data.get(
            "fraud_confirmed",
            raw.get("fraud_confirmed", False)
        ),

        "human_review_required": data.get(
            "human_review_required",
            raw.get("human_review_required", True)
        )
    })

    return normalized, None


def api_probability(value):

    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return "N/A"




# ============================================================
# CSS DESIGN SYSTEM
# ============================================================

st.markdown("""
<style>

/* -----------------------------------------------------------
   GLOBAL
----------------------------------------------------------- */

:root {
    --background: #080808;
    --surface: #111111;
    --surface-2: #171717;
    --border: rgba(255,255,255,0.09);
    --white: #ffffff;
    --muted: #858585;
    --soft: #c3c3c3;
}

* {
    box-sizing: border-box;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 75% 0%,
            rgba(255,255,255,0.045),
            transparent 37%
        ),
        #080808;
    color: #ffffff;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1600px;
    padding: 2rem 3rem 3rem 3rem;
    animation: pageReveal .55s cubic-bezier(.2,.7,.2,1);
}


/* -----------------------------------------------------------
   ANIMATIONS
----------------------------------------------------------- */

@keyframes pageReveal {
    from {
        opacity: 0;
        transform: translateY(13px);
        filter: blur(3px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
        filter: blur(0);
    }
}

@keyframes islandGlow {
    0%, 100% {
        box-shadow: 0 0 0 rgba(255,255,255,0);
    }
    50% {
        box-shadow: 0 0 22px rgba(255,255,255,.055);
    }
}

@keyframes statusPulse {
    0%, 100% {
        opacity: .55;
        transform: scale(.88);
    }
    50% {
        opacity: 1;
        transform: scale(1.1);
    }
}

@keyframes cardReveal {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes lineReveal {
    from {
        width: 0;
    }
    to {
        width: 100%;
    }
}


/* -----------------------------------------------------------
   SIDEBAR
----------------------------------------------------------- */

[data-testid="stSidebar"] {
    background: #080808;
    border-right: 1px solid rgba(255,255,255,.08);
}

[data-testid="stSidebar"] > div:first-child {
    padding: 22px 14px 28px 14px;
}

[data-testid="stSidebarContent"] {
    padding: 0 7px;
}


/* -----------------------------------------------------------
   BRAND
----------------------------------------------------------- */

.brand-shell {
    padding: 13px 13px 25px 13px;
}

.brand-word {
    font-size: 27px;
    font-weight: 850;
    color: #ffffff;
    letter-spacing: 4px;
}

.brand-caption {
    color: #777777;
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 2.2px;
    margin-top: 7px;
    text-transform: uppercase;
}

.brand-line {
    height: 1px;
    background: linear-gradient(
        90deg,
        #555555,
        rgba(255,255,255,0.04)
    );
    margin-top: 22px;
}


/* -----------------------------------------------------------
   DYNAMIC ISLAND NAVIGATION SHELL
----------------------------------------------------------- */

div[class*="st-key-dynamic_island"] {
    background: linear-gradient(
        160deg,
        rgba(35,35,35,.88),
        rgba(13,13,13,.98)
    );

    border: 1px solid rgba(255,255,255,.12);
    border-radius: 25px;

    padding: 13px 10px 15px 10px;

    box-shadow:
        0 15px 45px rgba(0,0,0,.45),
        inset 0 1px 0 rgba(255,255,255,.05);

    position: relative;
    overflow: hidden;

    animation: islandGlow 5s ease-in-out infinite;
}

div[class*="st-key-dynamic_island"]::before {
    content: "";
    height: 3px;
    width: 35px;
    border-radius: 20px;
    display: block;
    background: #ffffff;
    opacity: .72;
    margin: 0 auto 15px auto;
}


/* NAVIGATION CAPTION */

.island-heading {
    text-align: center;
    color: #777777;
    font-size: 9px;
    letter-spacing: 2.5px;
    font-weight: 700;
    margin-bottom: 13px;
}


/* -----------------------------------------------------------
   NAVIGATION BUTTONS
----------------------------------------------------------- */

[data-testid="stSidebar"] .stButton {
    margin: 4px 0;
}

[data-testid="stSidebar"] .stButton button {
    width: 100%;
    min-height: 45px;

    border-radius: 15px;

    padding: 0 15px;

    text-align: left;
    justify-content: flex-start;

    font-size: 12px;
    font-weight: 550;

    transition:
        background .25s ease,
        color .25s ease,
        transform .22s ease,
        border .25s ease,
        box-shadow .25s ease;
}


/* INACTIVE */

[data-testid="stSidebar"] button[kind="secondary"] {
    background: transparent;
    border: 1px solid transparent;
    color: #979797;
}

[data-testid="stSidebar"] button[kind="secondary"]:hover {
    background: rgba(255,255,255,.07);
    border: 1px solid rgba(255,255,255,.09);
    color: #ffffff;

    transform: translateX(4px);
}


/* ACTIVE DYNAMIC PILL */

[data-testid="stSidebar"] button[kind="primary"] {
    background: linear-gradient(
        115deg,
        #ffffff,
        #dcdcdc
    );

    color: #090909;

    border: 1px solid #ffffff;

    border-radius: 15px;

    font-weight: 750;

    box-shadow:
        0 4px 18px rgba(255,255,255,.10),
        inset 0 1px 0 rgba(255,255,255,.8);

    transform: scale(1.015);
}

[data-testid="stSidebar"] button[kind="primary"]:hover {
    background: #e5e5e5;
    color: #000000;
    transform: scale(1.025);
}


/* -----------------------------------------------------------
   SIDEBAR FOOTER
----------------------------------------------------------- */

.island-footer {
    margin-top: 21px;
    padding: 13px 8px 4px 8px;
    border-top: 1px solid rgba(255,255,255,.08);
}

.island-footer-label {
    font-size: 9px;
    color: #666666;
    letter-spacing: 1.8px;
    font-weight: 700;
}

.island-footer-value {
    font-size: 11px;
    color: #d6d6d6;
    margin-top: 9px;
}

.live-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    margin-right: 7px;
    border-radius: 50%;
    background: #eeeeee;
    animation: statusPulse 2s ease-in-out infinite;
}


/* -----------------------------------------------------------
   MAIN HEADER
----------------------------------------------------------- */

.main-topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
}

.page-kicker {
    font-size: 9px;
    font-weight: 750;
    color: #858585;
    letter-spacing: 3px;
    margin-bottom: 13px;
}

.page-title {
    color: #ffffff;
    font-size: 36px;
    font-weight: 760;
    line-height: 1.1;
    letter-spacing: -1.8px;
}

.page-description {
    color: #888888;
    font-size: 12px;
    margin-top: 10px;
    line-height: 1.7;
}

.system-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;

    color: #d8d8d8;

    background: rgba(255,255,255,.045);
    border: 1px solid rgba(255,255,255,.12);

    border-radius: 30px;

    padding: 10px 15px;

    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.4px;
}

.header-divider {
    height: 1px;
    width: 100%;
    margin: 27px 0 31px 0;

    background: linear-gradient(
        90deg,
        rgba(255,255,255,.25),
        rgba(255,255,255,.025)
    );
}


/* -----------------------------------------------------------
   METRIC CARDS
----------------------------------------------------------- */

.metric-card {
    position: relative;
    overflow: hidden;

    background: linear-gradient(
        145deg,
        #171717,
        #101010
    );

    border: 1px solid rgba(255,255,255,.085);

    border-radius: 14px;

    min-height: 150px;

    padding: 22px 21px;

    transition:
        transform .3s cubic-bezier(.2,.7,.2,1),
        border .3s ease,
        box-shadow .3s ease;

    animation: cardReveal .55s ease both;
}

.metric-card::after {
    content: "";

    position: absolute;
    top: -55px;
    right: -55px;

    width: 110px;
    height: 110px;

    background: radial-gradient(
        circle,
        rgba(255,255,255,.10),
        transparent 70%
    );
}

.metric-card:hover {
    transform: translateY(-5px);

    border-color: rgba(255,255,255,.28);

    box-shadow:
        0 14px 35px rgba(0,0,0,.3);
}

.metric-label {
    color: #858585;
    font-size: 9px;
    letter-spacing: 1.7px;
    font-weight: 700;
    text-transform: uppercase;
}

.metric-value {
    color: #ffffff;
    font-size: 31px;
    font-weight: 760;
    margin-top: 18px;
    letter-spacing: -1.2px;
}

.metric-description {
    color: #777777;
    font-size: 10px;
    margin-top: 8px;
}


/* -----------------------------------------------------------
   CONTENT PANELS
----------------------------------------------------------- */

.content-panel {
    background: #111111;

    border: 1px solid rgba(255,255,255,.08);

    border-radius: 13px;

    padding: 22px;
}

.section-title {
    color: #f1f1f1;
    font-size: 17px;
    font-weight: 720;
    letter-spacing: -.4px;
}

.section-subtitle {
    color: #777777;
    font-size: 11px;
    margin-top: 5px;
    margin-bottom: 17px;
}


/* -----------------------------------------------------------
   BUTTONS
----------------------------------------------------------- */

.stButton button,
.stDownloadButton button {

    min-height: 40px;

    border-radius: 9px;

    font-size: 11px;

    font-weight: 700;

    transition:
        background .22s ease,
        transform .2s ease,
        border-color .22s ease;

}

.stButton button:hover,
.stDownloadButton button:hover {
    transform: translateY(-2px);
}


/* -----------------------------------------------------------
   INPUTS
----------------------------------------------------------- */

.stTextInput input,
.stNumberInput input {

    background: #141414 !important;

    color: white !important;

    border: 1px solid #303030 !important;

    border-radius: 9px !important;

}

.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {

    background: #141414;

    border-radius: 9px;

    border-color: #343434;

}


/* -----------------------------------------------------------
   TABS
----------------------------------------------------------- */

.stTabs [data-baseweb="tab-list"] {

    border-bottom: 1px solid #303030;

    gap: 18px;

    background: transparent;

}

.stTabs [data-baseweb="tab"] {

    color: #888888;

    font-size: 11px;

    padding: 12px 16px;

}

.stTabs [aria-selected="true"] {

    color: white !important;

    border-bottom: 2px solid white !important;

}


/* -----------------------------------------------------------
   TABLES
----------------------------------------------------------- */

[data-testid="stDataFrame"] {

    border: 1px solid #292929;

    border-radius: 10px;

    overflow: hidden;

}


/* -----------------------------------------------------------
   FOOTER
----------------------------------------------------------- */

.footer {

    border-top: 1px solid #292929;

    margin-top: 45px;

    padding-top: 18px;

    color: #666666;

    font-size: 9px;

    letter-spacing: 1.5px;

}



/* ==========================================================
   RISKGRAPH 73E — PREMIUM INTERACTION REFINEMENTS
========================================================== */

/* APPLE-INSPIRED TYPOGRAPHY */

html, body, .stApp,
[data-testid="stAppViewContainer"] {

    font-family:
        -apple-system,
        BlinkMacSystemFont,
        "SF Pro Display",
        "Inter",
        "Helvetica Neue",
        Arial,
        sans-serif !important;

    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}

/* MORE EXPANSIVE LAYOUT */

.block-container {

    max-width: 1800px !important;
    width: 100%;

    padding-left: clamp(1.5rem, 3vw, 3.5rem) !important;
    padding-right: clamp(1.5rem, 3vw, 3.5rem) !important;

    padding-top: 2.5rem !important;
}

/* SIDEBAR WIDTH */

section[data-testid="stSidebar"] {

    min-width: 300px !important;
    max-width: 340px !important;

}

/* REFINED FLOATING NAVIGATION */

div[class*="st-key-dynamic_island"] {

    background:
        linear-gradient(
            145deg,
            rgba(35,35,35,.94),
            rgba(12,12,12,.98)
        );

    border: 1px solid rgba(255,255,255,.12);

    border-radius: 29px;

    padding: 17px 11px 17px 11px;

    box-shadow:
        0 18px 55px rgba(0,0,0,.48),
        inset 0 1px 0 rgba(255,255,255,.07);

    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);

}

/* MORPHING NAVIGATION BUTTONS */

[data-testid="stSidebar"] .stButton button {

    position: relative;

    transform-origin: center left;

    overflow: hidden;

    border-radius: 14px !important;

    transition:
        transform .38s cubic-bezier(.16,1,.3,1),
        border-radius .38s cubic-bezier(.16,1,.3,1),
        background .30s ease,
        border-color .30s ease,
        box-shadow .38s ease,
        color .25s ease !important;

    will-change: transform, border-radius;

}

/* INACTIVE BUTTON MORPH */

[data-testid="stSidebar"]
.stButton button[kind="secondary"]:hover {

    transform:
        translateX(6px)
        scale(1.025);

    border-radius:
        25px 11px 25px 11px !important;

    background: #242424 !important;

    border-color:
        rgba(255,255,255,.20) !important;

    color: #ffffff !important;

    box-shadow:
        0 6px 20px rgba(0,0,0,.24),
        inset 0 1px 0 rgba(255,255,255,.07);

}

/* ACTIVE BUTTON */

[data-testid="stSidebar"]
.stButton button[kind="primary"] {

    border-radius:
        20px 12px 20px 12px !important;

    transform: scale(1.015);

    box-shadow:
        0 5px 24px rgba(255,255,255,.10),
        inset 0 1px 0 rgba(255,255,255,.85);

}

/* ACTIVE HOVER MORPH */

[data-testid="stSidebar"]
.stButton button[kind="primary"]:hover {

    transform:
        translateX(4px)
        scale(1.035);

    border-radius:
        26px 12px 26px 12px !important;

    box-shadow:
        0 9px 28px rgba(255,255,255,.15);

}

/* IMPROVED MAIN HEADER */

.page-title {

    font-family:
        -apple-system,
        BlinkMacSystemFont,
        "SF Pro Display",
        "Inter",
        sans-serif;

    font-size: clamp(30px, 2.5vw, 43px);

    font-weight: 760;

    letter-spacing: -1.9px;

    line-height: 1.12;

}

/* SUBTLE ANIMATED HEADER UNDERLINE */

.header-divider {

    position: relative;
    overflow: hidden;

    background: #242424;

}

.header-divider::after {

    content: "";

    display: block;

    height: 1px;
    width: 35%;

    background:
        linear-gradient(
            90deg,
            transparent,
            rgba(255,255,255,.45),
            transparent
        );

    animation:
        headerSweep 7s ease-in-out infinite;

}

@keyframes headerSweep {

    0% {
        transform: translateX(-110%);
    }

    100% {
        transform: translateX(400%);
    }

}

/* MORE POLISHED METRIC CARDS */

.metric-card {

    min-height: 145px;

    border-radius: 15px;

    transition:
        transform .45s cubic-bezier(.16,1,.3,1),
        border-color .3s ease,
        box-shadow .4s ease;

}

.metric-card:hover {

    transform: translateY(-6px) scale(1.012);

    border-color:
        rgba(255,255,255,.28);

    box-shadow:
        0 17px 38px rgba(0,0,0,.35);

}

/* SHORTER, PRESENTATION-FRIENDLY CHARTS */

[data-testid="stPlotlyChart"] {

    background: #101010;

    border: 1px solid rgba(255,255,255,.07);

    border-radius: 13px;

    padding: 8px;

    transition: border-color .3s ease;

}

[data-testid="stPlotlyChart"]:hover {

    border-color: rgba(255,255,255,.20);

}

/* IMPROVED TABS */

.stTabs [data-baseweb="tab-list"] {

    display: flex;

    gap: 7px;

    padding: 6px;

    background: #121212;

    border: 1px solid #2B2B2B;

    border-radius: 14px;

}

.stTabs [data-baseweb="tab"] {

    min-height: 40px;

    padding: 9px 17px;

    border-radius: 10px;

    color: #999999;

    font-size: 11px;

    font-weight: 600;

    transition:
        background .3s ease,
        color .3s ease,
        transform .25s ease;

}

.stTabs [data-baseweb="tab"]:hover {

    background: #252525;

    color: #ffffff;

}

.stTabs [aria-selected="true"] {

    background: #EEEEEE !important;

    color: #080808 !important;

    border-radius: 10px !important;

    border-bottom: none !important;

    box-shadow:
        0 3px 12px rgba(255,255,255,.07);

}

/* CLEAN TAB HIGHLIGHT */

.stTabs [data-baseweb="tab-highlight"] {

    display: none;

}

/* INPUT FOCUS ANIMATION */

.stTextInput input,
.stNumberInput input {

    transition:
        border-color .25s ease,
        box-shadow .25s ease;

}

.stTextInput input:focus,
.stNumberInput input:focus {

    border-color: #BFBFBF !important;

    box-shadow:
        0 0 0 3px rgba(255,255,255,.07);

}

/* BUTTON MICRO-INTERACTIONS */

.stButton button,
.stDownloadButton button {

    transition:
        transform .25s cubic-bezier(.16,1,.3,1),
        box-shadow .25s ease,
        background .25s ease;

}

.stButton button:active,
.stDownloadButton button:active {

    transform: scale(.97);

}

/* RESPONSIVE LAYOUT */

@media screen and (max-width: 900px) {

    .block-container {
        padding: 1.2rem !important;
    }

    .page-title {
        font-size: 29px;
    }

}

/* ACCESSIBILITY */

@media (prefers-reduced-motion: reduce) {

    *,
    *::before,
    *::after {

        animation-duration: .01ms !important;

        animation-iteration-count: 1 !important;

        transition-duration: .01ms !important;

    }

}




/* COLOUR ACCENTS — RESTRAINED FINTECH PALETTE */

:root {
    --accent-blue: #7DD3FC;
    --accent-violet: #C4B5FD;
    --accent-teal: #5EEAD4;
    --accent-amber: #FBBF24;
}

/* CHART CONTAINERS */

[data-testid="stPlotlyChart"] {
    background: #101010;
    border: 1px solid rgba(255,255,255,.09);
    border-radius: 13px;
    padding: 8px;
    transition: border-color .25s ease,
                box-shadow .25s ease;
}

[data-testid="stPlotlyChart"]:hover {
    border-color: rgba(125,211,252,.45);
    box-shadow: 0 8px 25px rgba(0,0,0,.25);
}

/* NAVIGATION FOOTER */

[data-testid="stSidebar"] hr {
    border-color: #303030;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #777777;
    font-size: 10px;
    letter-spacing: .7px;
}

/* CLEAN SELECTED NAVIGATION */

[data-testid="stSidebar"] button[kind="primary"] {
    background: #F2F2F2 !important;
    color: #080808 !important;
    border: 1px solid #FFFFFF !important;
}


</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA HELPERS
# ============================================================

def load_json(path):

    if not path.exists():
        return None

    try:

        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    except Exception:
        return None


def load_csv(path):

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except Exception:
        return pd.DataFrame()




# ============================================================
# COLOURED DATA TABLE COMPONENT
# ============================================================

def render_table(data, **kwargs):

    if data is None:
        st.info("No records available.")
        return

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    if data.empty:
        st.info("No records available.")
        return

    # Preserve the layout options used by the original tables.
    width = kwargs.get("width", "stretch")

    hide_index = kwargs.get(
        "hide_index", True
    )

    # Styler and Streamlit column_config are not combined here.
    # Numeric values are formatted directly through Styler.
    numeric_columns = data.select_dtypes(
        include="number"
    ).columns.tolist()

    text_columns = data.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    styled = (
        data.style
        .set_properties(**{
            "background-color": "#151515",
            "color": "#E5E5E5",
            "border-color": "#303030",
            "font-size": "12px",
            "padding": "10px"
        })
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#242424"),
                    ("color", "#FFFFFF"),
                    ("font-weight", "700"),
                    ("border-color", "#383838"),
                    ("font-size", "11px"),
                    ("padding", "12px")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("border-color", "#292929"),
                    ("padding", "10px")
                ]
            },
            {
                "selector": "tbody tr:hover",
                "props": [
                    ("background-color", "#252525")
                ]
            }
        ])
    )

    # Blue-violet-teal gradient for valid numeric columns.
    # Skip columns containing only NaN values to prevent Styler warnings.
    valid_numeric_columns = [
        column
        for column in numeric_columns
        if data[column].notna().any()
    ]

    if valid_numeric_columns:

        styled = styled.background_gradient(
            cmap="PuBuGn",
            subset=valid_numeric_columns,
            low=0.15,
            high=0.65
        )

    # Preserve numeric formatting, including NaN display.
    if numeric_columns:

        styled = styled.format(
            precision=5,
            na_rep="—"
        )

    # Semantic highlighting for risk and status fields.
    def semantic_color(value):

        value = str(value).strip().lower()

        if value in ["high", "critical", "very high"]:
            return (
                "background-color: #48291F;"
                "color: #FFB58A;"
                "font-weight: 700;"
            )

        if value in ["medium", "moderate"]:
            return (
                "background-color: #263B55;"
                "color: #A8D5FF;"
                "font-weight: 650;"
            )

        if value in ["low"]:
            return (
                "background-color: #193B35;"
                "color: #8EE3CB;"
                "font-weight: 650;"
            )

        if value in ["completed", "success", "passed"]:
            return (
                "background-color: #193B35;"
                "color: #8EE3CB;"
            )

        if "human review" in value:
            return (
                "background-color: #40341E;"
                "color: #F4D28C;"
            )

        return ""

    for column in text_columns:

        column_name = str(column).lower()

        if any(
            keyword in column_name
            for keyword in [
                "risk", "status", "review", "result"
            ]
        ):

            if hasattr(styled, "map"):
                styled = styled.map(
                    semantic_color,
                    subset=[column]
                )
            else:
                styled = styled.applymap(
                    semantic_color,
                    subset=[column]
                )

    if hide_index:
        styled = styled.hide(axis="index")

    st.dataframe(
        styled,
        width=width
    )



def get_case_id(item):

    if not isinstance(item, dict):
        return "Unknown"

    if item.get("case_id"):
        return str(item["case_id"])

    case = item.get("case", {})

    if isinstance(case, dict):
        return str(case.get("case_id", "Unknown"))

    return "Unknown"


def html(markup):

    st.markdown(
        textwrap.dedent(markup).strip(),
        unsafe_allow_html=True
    )


# ============================================================
# LOAD SAVED DATA
# ============================================================

model_comparison = load_csv(
    BASE_DIR / "riskgraph_final_model_comparison.csv"
)

component_scorecard = load_csv(
    BASE_DIR / "riskgraph_component_scorecard.csv"
)

case_summary = load_csv(
    CASE_DIR / "riskgraph_langgraph_investigation_summary.csv"
)

graph_summary = load_csv(
    CASE_DIR / "graph_investigation_summary.csv"
)

investigation_results = load_json(
    CASE_DIR / "riskgraph_langgraph_investigation_results.json"
)

gemini_raw = load_json(
    CASE_DIR / "Gemini_LLM_Reports"
    / "gemini_investigation_reports.json"
)

gemini_summary = load_csv(
    CASE_DIR / "Gemini_LLM_Reports"
    / "gemini_investigation_summary.csv"
)

if not isinstance(investigation_results, list):
    investigation_results = []

if isinstance(gemini_raw, list):
    gemini_reports = gemini_raw
elif isinstance(gemini_raw, dict):
    gemini_reports = (
        gemini_raw.get("reports")
        if isinstance(gemini_raw.get("reports"), list)
        else list(gemini_raw.values())
    )
else:
    gemini_reports = []


# ============================================================
# VISUAL COMPONENTS
# ============================================================

def metric_card(label, value, description):

    html(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-description">{description}</div>
    </div>
    """)


def heading(title, subtitle=""):

    html(f"""
    <div class="section-title">{title}</div>
    <div class="section-subtitle">{subtitle}</div>
    """)


def chart_style(fig, height=275):

    fig.update_layout(
        template="plotly_dark",

        paper_bgcolor="rgba(0,0,0,0)",

        plot_bgcolor="#111111",

        font=dict(
            color="#D7D7D7",
            family="Arial"
        ),

        height=height,

        margin=dict(
            l=20, r=20, t=45, b=20
        ),

        hoverlabel=dict(
            bgcolor="#222222",
            bordercolor="#777777",
            font_color="white"
        ),

        transition=dict(
            duration=400,
            easing="cubic-in-out"
        )
    )

    fig.update_xaxes(
        gridcolor="#272727",
        zerolinecolor="#333333"
    )

    fig.update_yaxes(
        gridcolor="#272727",
        zerolinecolor="#333333"
    )

    return fig


# ============================================================
# DYNAMIC ISLAND NAVIGATION
# ============================================================

PAGES = [
    "Overview",
    "Model Performance",
    "Transaction Explorer",
    "Investigation Centre",
    "Graph Intelligence",
    "Investigation Reports"
]

NAV_LABELS = {
    "Overview": "Overview",
    "Model Performance": "Model Performance",
    "Transaction Explorer": "Transaction Explorer",
    "Investigation Centre": "Investigation Centre",
    "Graph Intelligence": "Graph Intelligence",
    "Investigation Reports": "Investigation Reports"
}

if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"

if st.session_state.active_page not in PAGES:
    st.session_state.active_page = "Overview"


# ============================================================
# SIDEBAR BRAND
# ============================================================

with st.sidebar:

    st.markdown('<div class="brand-shell"><div class="brand-word">RISKGRAPH</div><div class="brand-caption">Financial Intelligence</div><div class="brand-line"></div></div>', unsafe_allow_html=True)

    with st.container(key="dynamic_island"):

        html("""
        <div class="island-heading">
            NAVIGATION
        </div>
        """)

        for number, name in enumerate(PAGES, start=1):

            active = (
                st.session_state.active_page == name
            )

            if st.button(
                f"{number:02d}     {NAV_LABELS[name]}",
                key=f"island_{name.replace(' ', '_')}",
                type="primary" if active else "secondary",
                width="stretch"
            ):

                st.session_state.active_page = name
                st.rerun()

# ============================================================
# MAIN HEADER
# ============================================================

page = st.session_state.active_page

PAGE_DESCRIPTIONS = {
    "Overview": (
        "FINANCIAL INTELLIGENCE / OVERVIEW",
        "A consolidated view of transaction risk and investigation activity."
    ),
    "Model Performance": (
        "MODEL EVALUATION",
        "Compare the performance of the fraud detection models."
    ),
    "Transaction Explorer": (
        "TRANSACTION MONITORING",
        "Inspect selected transactions and their historical risk scores."
    ),
    "Investigation Centre": (
        "CASE MANAGEMENT",
        "Explore case assessments, relationships and supporting evidence."
    ),
    "Graph Intelligence": (
        "RELATIONSHIP ANALYSIS",
        "Inspect historical transaction relationships and graph evidence."
    ),
    "Investigation Reports": (
        "REPORT ARCHIVE",
        "Review and export previously generated investigation reports."
    )
}

kicker, subtitle = PAGE_DESCRIPTIONS[page]


st.markdown(
    f'<div class="page-kicker">{kicker}</div>'
    f'<div class="page-title">{page}</div>'
    f'<div class="page-description">{subtitle}</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="header-divider"></div>',
    unsafe_allow_html=True
)



# ============================================================
# OVERVIEW
# ============================================================


# ============================================================
# SAFE DATAFRAME STYLING — CELL 78B
# ============================================================

def riskgraph_safe_style(data):

    styled = data.style

    numeric_columns = data.select_dtypes(
        include="number"
    ).columns.tolist()

    valid_numeric_columns = [
        column
        for column in numeric_columns
        if data[column].notna().any()
    ]

    if valid_numeric_columns:

        styled = styled.background_gradient(
            subset=valid_numeric_columns
        )

    return styled



# ============================================================
# SAFE DATAFRAME STYLING — CELL 78B
# ============================================================

def riskgraph_safe_style(data):

    styled = data.style

    numeric_columns = data.select_dtypes(
        include="number"
    ).columns.tolist()

    valid_numeric_columns = [
        column
        for column in numeric_columns
        if data[column].notna().any()
    ]

    if valid_numeric_columns:

        styled = styled.background_gradient(
            subset=valid_numeric_columns
        )

    return styled



# ============================================================
# SAFE DATAFRAME STYLING — CELL 78B
# ============================================================

def riskgraph_safe_style(data):

    styled = data.style

    numeric_columns = data.select_dtypes(
        include="number"
    ).columns.tolist()

    valid_numeric_columns = [
        column
        for column in numeric_columns
        if data[column].notna().any()
    ]

    if valid_numeric_columns:

        styled = styled.background_gradient(
            subset=valid_numeric_columns
        )

    return styled



# ============================================================
# SAFE DATAFRAME STYLING — CELL 78B
# ============================================================

def riskgraph_safe_style(data):

    styled = data.style

    numeric_columns = data.select_dtypes(
        include="number"
    ).columns.tolist()

    valid_numeric_columns = [
        column
        for column in numeric_columns
        if data[column].notna().any()
    ]

    if valid_numeric_columns:

        styled = styled.background_gradient(
            subset=valid_numeric_columns
        )

    return styled



# ============================================================
# SAFE DATAFRAME STYLING — CELL 78B
# ============================================================

def riskgraph_safe_style(data):

    styled = data.style

    numeric_columns = data.select_dtypes(
        include="number"
    ).columns.tolist()

    valid_numeric_columns = [
        column
        for column in numeric_columns
        if data[column].notna().any()
    ]

    if valid_numeric_columns:

        styled = styled.background_gradient(
            subset=valid_numeric_columns
        )

    return styled


if page == "Overview":

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Transactions",
            "590,540",
            "IEEE-CIS dataset"
        )

    with c2:
        metric_card(
            "Fraud records",
            "20,663",
            "3.499% transaction prevalence"
        )

    with c3:
        metric_card(
            "Hybrid PR-AUC",
            "0.555157",
            "Independent test set"
        )

    with c4:
        metric_card(
            "Investigation cases",
            str(len(investigation_results)),
            "Completed case records"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    chart_col, insight_col = st.columns([1.5, 1])

    with chart_col:

        heading(
            "Model performance",
            "Independent test-set comparison."
        )

        df = pd.DataFrame({
            "Model": [
                "LightGBM",
                "GraphSAGE",
                "Hybrid"
            ],
            "ROC-AUC": [
                0.895362,
                0.869239,
                0.903417
            ],
            "PR-AUC": [
                0.542560,
                0.398441,
                0.555157
            ]
        })

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=df["Model"],
            y=df["ROC-AUC"],
            name="ROC-AUC",
            marker_color="#7DD3FC"
        ))

        fig.add_trace(go.Bar(
            x=df["Model"],
            y=df["PR-AUC"],
            name="PR-AUC",
            marker_color="#C4B5FD"
        ))

        fig.update_layout(
            barmode="group",
            title="Detection metrics",
            yaxis=dict(range=[0, 1])
        )

        st.plotly_chart(
            chart_style(fig),
            width="stretch"
        )

    with insight_col:

        heading(
            "Performance summary",
            "Best results from the independent test."
        )

        metric_card(
            "ROC-AUC",
            "0.903417",
            "Hybrid model"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        metric_card(
            "PR-AUC",
            "0.555157",
            "Hybrid model"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        metric_card(
            "Recall",
            "48.23%",
            "Hybrid model"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    heading(
        "Recent investigation records",
        "Available completed cases."
    )

    rows = []

    for case in investigation_results:

        report = case.get("final_report", {})

        risk = case.get(
            "risk_assessment_result", {}
        )

        rows.append({
            "Case reference": get_case_id(case),
            "Risk level": (
                report.get("risk_level")
                or risk.get("risk_level")
                or "Not specified"
            ),
            "Status": "Completed",
            "Review": "Human review required"
        })

    if rows:

        render_table(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    heading(
        "Quick access",
        "Open a workspace."
    )

    q1, q2, q3 = st.columns(3)

    with q1:

        if st.button(
            "View model performance",
            width="stretch"
        ):

            st.session_state.active_page = "Model Performance"
            st.rerun()

    with q2:

        if st.button(
            "Open investigations",
            width="stretch"
        ):

            st.session_state.active_page = "Investigation Centre"
            st.rerun()

    with q3:

        if st.button(
            "View reports",
            width="stretch"
        ):

            st.session_state.active_page = "Investigation Reports"
            st.rerun()


# ============================================================
# MODEL PERFORMANCE
# ============================================================


elif page == "Model Performance":

    # Live model registry from FastAPI
    live_model_info, live_model_error = api_get_json(
        "/model-info"
    )

    heading(
        "Live backend model registry",
        "Model configuration retrieved from the RiskGraph API."
    )

    if live_model_info:

        live_models = live_model_info.get("models", {})

        m1, m2, m3 = st.columns(3)

        model_specs = [
            ("LightGBM", m1),
            ("Temporal_GraphSAGE", m2),
            ("Hybrid_Model", m3)
        ]

        for model_name, col in model_specs:

            details = live_models.get(model_name, {})

            with col:

                metric_card(
                    model_name.replace("_", " "),
                    api_probability(details.get("roc_auc")),
                    "Live API ROC-AUC"
                )

                st.caption(
                    "PR-AUC: "
                    + api_probability(details.get("pr_auc"))
                )

        st.caption(
            "Model registry connected: "
            + str(live_model_info.get("project", "RiskGraph"))
        )

        architecture = live_model_info.get(
            "graphsage_architecture", {}
        )

        if architecture:
            with st.expander("GraphSAGE architecture from API"):
                st.json(architecture)

    else:

        st.warning(
            "Live model registry unavailable. "
            "The saved model-performance information remains available."
        )

        if live_model_error:
            st.caption(live_model_error)



    df = pd.DataFrame({
        "Model": [
            "LightGBM",
            "GraphSAGE",
            "Hybrid"
        ],
        "ROC-AUC": [
            0.895362,
            0.869239,
            0.903417
        ],
        "PR-AUC": [
            0.542560,
            0.398441,
            0.555157
        ],
        "Precision": [
            0.647268,
            0.392835,
            0.637991
        ],
        "Recall": [
            0.472592,
            0.416153,
            0.473889
        ],
        "F1": [
            0.546307,
            0.404158,
            0.543830
        ]
    })

    heading(
        "Evaluation results",
        "Independent test-set model comparison."
    )

    render_table(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            col: st.column_config.NumberColumn(
                col,
                format="%.5f"
            )
            for col in df.columns[1:]
        }
    )

    selected_metric = st.selectbox(
        "Select evaluation metric",
        [
            "ROC-AUC",
            "PR-AUC",
            "Precision",
            "Recall",
            "F1"
        ]
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df["Model"],
        y=df[selected_metric],
        marker_color=["#7DD3FC", "#C4B5FD", "#5EEAD4"],
        text=df[selected_metric].round(4),
        textposition="outside"
    ))

    fig.update_layout(
        title=f"{selected_metric} comparison",
        yaxis=dict(range=[0, 1])
    )

    st.plotly_chart(
        chart_style(fig, 320),
        width="stretch"
    )

    heading(
        "Project scorecard",
        "Saved component evaluation results."
    )

    if not component_scorecard.empty:

        render_table(
            component_scorecard,
            width="stretch",
            hide_index=True
        )


# ============================================================
# TRANSACTION EXPLORER
# ============================================================

elif page == "Transaction Explorer":

    if DEMO_MODE:

        demo_transactions = load_csv(
            DEMO_DIR / "transactions.csv"
        )

        required_columns = {
            "Transaction reference",
            "Illustrative risk score",
            "Illustrative risk tier"
        }

        if demo_transactions.empty or not required_columns.issubset(
            demo_transactions.columns
        ):
            st.error("Synthetic demonstration transaction data is unavailable.")
            st.stop()

        df = pd.DataFrame({
            "Transaction reference": demo_transactions[
                "Transaction reference"
            ],
            "Illustrative risk score": pd.to_numeric(
                demo_transactions["Illustrative risk score"],
                errors="coerce"
            ),
            "Risk level": demo_transactions[
                "Illustrative risk tier"
            ],
            "Record type": demo_transactions.get(
                "Record type",
                "Synthetic demonstration"
            )
        })

        record_id_col = "Transaction reference"
        record_score_col = "Illustrative risk score"

    else:

        df = pd.DataFrame({
            "Node ID": [
                553439,
                553441,
                553431,
                569658,
                505819
            ],
            "GraphSAGE Probability": [
                1.000000,
                1.000000,
                0.999999,
                1.000000,
                0.999976
            ],
            "Risk level": [
                "High", "High", "High", "High", "High"
            ]
        })

        record_id_col = "Node ID"
        record_score_col = "GraphSAGE Probability"

    heading(
        "Transaction records",
        (
            "Synthetic demonstration transactions."
            if DEMO_MODE
            else "Previously evaluated high-risk transactions."
        )
    )

    search = st.text_input(
        (
            "Search transaction reference"
            if DEMO_MODE
            else "Search transaction ID"
        ),
        placeholder="Enter a transaction reference or node ID"
    )

    filtered = df.copy()

    if search:
        filtered = filtered[
            filtered[record_id_col].astype(str).str.contains(
                search,
                regex=False,
                case=False
            )
        ]

    render_table(
        filtered,
        width="stretch",
        hide_index=True
    )

    if not filtered.empty:

        selected = st.selectbox(
            "Select transaction",
            filtered[record_id_col].tolist()
        )

        record = df[
            df[record_id_col].astype(str) == str(selected)
        ].iloc[0]

        a, b = st.columns(2)

        with a:
            metric_card(
                (
                    "Transaction reference"
                    if DEMO_MODE
                    else "Node ID"
                ),
                str(selected),
                (
                    "Synthetic demonstration record"
                    if DEMO_MODE
                    else "Historical dataset record"
                )
            )

        with b:
            metric_card(
                (
                    "Illustrative risk score"
                    if DEMO_MODE
                    else "GraphSAGE probability"
                ),
                f"{record[record_score_col]:.6f}",
                (
                    "Synthetic example; not a model prediction"
                    if DEMO_MODE
                    else "Saved model prediction"
                )
            )

        st.download_button(
            "Export displayed records",
            data=filtered.to_csv(index=False),
            file_name=(
                "riskgraph_synthetic_demo_transactions.csv"
                if DEMO_MODE
                else "riskgraph_transactions.csv"
            ),
            mime="text/csv"
        )

    else:
        st.info("No matching transaction records found.")

    st.markdown("<br>", unsafe_allow_html=True)

    if API_BASE_URL:
        heading(
            "Live hybrid inference",
            "Run the trained LightGBM + Temporal GraphSAGE ensemble "
            "through the RiskGraph API."
        )

        node_input = st.number_input(
            "Transaction node ID",
            min_value=501959,
            max_value=590539,
            value=553439,
            step=1,
            key="riskgraph_live_node_input"
        )

        if st.button(
            "Run live prediction",
            key="riskgraph_run_live_prediction"
        ):

            with st.spinner("Running hybrid inference..."):

                prediction, prediction_error = api_post_json(
                    "/predict",
                    {"node_id": int(node_input)}
                )

            if prediction_error:

                st.error(prediction_error)

            elif prediction:

                st.session_state[
                    "riskgraph_live_prediction_result"
                ] = prediction

        live_prediction = st.session_state.get(
            "riskgraph_live_prediction_result"
        )

        if (
            isinstance(live_prediction, dict)
            and live_prediction.get("node_id") == int(node_input)
        ):

            st.markdown("<br>", unsafe_allow_html=True)

            p1, p2, p3 = st.columns(3)

            with p1:
                metric_card(
                    "Hybrid probability",
                    api_probability(
                        live_prediction.get("hybrid_probability")
                    ),
                    "Live ensemble risk estimate"
                )

            with p2:
                metric_card(
                    "LightGBM probability",
                    api_probability(
                        live_prediction.get("lightgbm_probability")
                    ),
                    "Gradient boosting model"
                )

            with p3:
                metric_card(
                    "GraphSAGE probability",
                    api_probability(
                        live_prediction.get("graphsage_probability")
                    ),
                    "Temporal graph model"
                )

            risk_level = live_prediction.get(
                "risk_level", "Unknown"
            )

            alert_status = live_prediction.get(
                "alert_status", "Unknown"
            )

            st.markdown(
                f"**Risk level:** {risk_level} "
                f"&nbsp;&nbsp; | &nbsp;&nbsp; "
                f"**Alert:** {alert_status}"
                ,
                unsafe_allow_html=True
            )

            st.caption(
                "Threshold: "
                + api_probability(
                    live_prediction.get("hybrid_threshold")
                )
                + " | Human review required: "
                + str(
                    live_prediction.get(
                        "human_review_required", False
                    )
                )
            )

            st.warning(
                live_prediction.get(
                    "disclaimer",
                    "Model-generated risk estimate. "
                    "A prediction is not confirmation of fraud."
                )
            )

            with st.expander("Prediction response details"):
                st.json(live_prediction)
    else:
        st.info("Live hybrid inference is disabled in public demo mode. No hosted RiskGraph API is connected.")



# ============================================================
# INVESTIGATION CENTRE
# ============================================================

elif page == "Investigation Centre":

    heading(
        "Investigation register",
        "Search, filter and inspect completed cases."
    )

    rows = []

    for item in investigation_results:

        final_report = item.get("final_report", {})
        risk_result = item.get("risk_assessment_result", {})

        rows.append({
            "Case reference": get_case_id(item),
            "Risk level": (
                final_report.get("risk_level")
                or risk_result.get("risk_level")
                or "Not specified"
            ),
            "Status": "Completed"
        })

    case_df = pd.DataFrame(rows)

    if not case_df.empty:

        f1, f2 = st.columns([2, 1])

        with f1:

            search = st.text_input(
                "Search case reference"
            )

        with f2:

            risk_filter = st.selectbox(
                "Risk level",
                ["All", "High", "Medium", "Low"]
            )

        filtered = case_df.copy()

        if search:

            filtered = filtered[
                filtered["Case reference"].str.contains(
                    search,
                    case=False,
                    regex=False
                )
            ]

        if risk_filter != "All":

            filtered = filtered[
                filtered["Risk level"].str.lower()
                == risk_filter.lower()
            ]

        render_table(
            filtered,
            width="stretch",
            hide_index=True
        )

        if not filtered.empty:

            selected_id = st.selectbox(
                "Open investigation",
                filtered["Case reference"].tolist()
            )

            item = next(
                x for x in investigation_results
                if get_case_id(x) == selected_id
            )

            st.markdown("<br>", unsafe_allow_html=True)

            heading(
                "Live investigation workflow",
                "Execute the RiskGraph LangGraph workflow "
                "using the FastAPI backend."
            )

            if st.button(
                "Run live investigation",
                key="riskgraph_live_investigate"
            ):

                with st.spinner(
                    "Executing risk assessment, graph investigation "
                    "and knowledge retrieval..."
                ):

                    live_result, live_error = api_post_json(
                        "/investigate",
                        {"case_id": selected_id},
                        timeout=90
                    )

                if live_error:

                    st.error(live_error)

                elif live_result is not None:

                    st.session_state[
                        "riskgraph_live_investigation_result"
                    ] = {
                        "case_id": selected_id,
                        "result": live_result
                    }

            saved_live_result = st.session_state.get(
                "riskgraph_live_investigation_result"
            )

            if (
                isinstance(saved_live_result, dict)
                and saved_live_result.get("case_id") == selected_id
            ):

                st.success(
                    "Live investigation response received."
                )

                with st.expander(
                    "Live LangGraph investigation response",
                    expanded=True
                ):

                    st.json(
                        saved_live_result.get("result", {})
                    )

            tabs = st.tabs([
                "Risk Assessment",
                "Graph Evidence",
                "Retrieved Knowledge",
                "Complete Record"
            ])

            with tabs[0]:

                st.json(
                    item.get(
                        "risk_assessment_result", {}
                    )
                )

            with tabs[1]:

                st.json(
                    item.get(
                        "graph_investigation_result", {}
                    )
                )

            with tabs[2]:

                st.json(
                    item.get(
                        "rag_retrieval_result", {}
                    )
                )

            with tabs[3]:

                st.json(item)

                st.download_button(
                    "Download investigation record",
                    data=json.dumps(
                        item,
                        indent=4,
                        default=str
                    ),
                    file_name=f"{selected_id}.json",
                    mime="application/json"
                )

    else:

        st.warning("No investigation records available.")


# ============================================================
# GRAPH INTELLIGENCE
# ============================================================

elif page == "Graph Intelligence":

    heading(
        "Historical graph analysis",
        "Inspect transaction relationships and collected graph evidence."
    )

    if not graph_summary.empty:

        render_table(
            graph_summary,
            width="stretch",
            hide_index=True
        )

        numeric = graph_summary.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric:

            metric = st.selectbox(
                "Select graph measure",
                numeric
            )

            fig = go.Figure()

            fig.add_trace(go.Bar(
                x=graph_summary.iloc[:, 0],
                y=graph_summary[metric],
                marker_color="#5EEAD4"
            ))

            fig.update_layout(
                title=metric
            )

            st.plotly_chart(
                chart_style(fig),
                width="stretch"
            )

    else:

        st.info("Graph summary is not available.")

    if investigation_results:

        selected = st.selectbox(
            "Select investigation case",
            [
                get_case_id(x)
                for x in investigation_results
            ]
        )

        item = next(
            x for x in investigation_results
            if get_case_id(x) == selected
        )

        st.subheader("Historical graph evidence")

        st.json(
            item.get(
                "graph_investigation_result", {}
            )
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button(
            "Refresh graph evidence through API",
            key="riskgraph_live_graph_refresh"
        ):

            with st.spinner(
                "Refreshing graph and RAG investigation..."
            ):

                graph_live_result, graph_live_error = api_post_json(
                    "/investigate",
                    {"case_id": selected},
                    timeout=90
                )

            if graph_live_error:

                st.error(graph_live_error)

            elif graph_live_result is not None:

                st.session_state[
                    "riskgraph_live_graph_result"
                ] = {
                    "case_id": selected,
                    "result": graph_live_result
                }

        graph_saved = st.session_state.get(
            "riskgraph_live_graph_result"
        )

        if (
            isinstance(graph_saved, dict)
            and graph_saved.get("case_id") == selected
        ):

            with st.expander(
                "Live graph investigation response",
                expanded=True
            ):

                st.json(
                    graph_saved.get("result", {})
                )

    st.warning(
        "Shared fingerprints indicate constructed relationships, "
        "not independently verified identity or ownership."
    )


# ============================================================
# REPORT ARCHIVE
# ============================================================

elif page == "Investigation Reports":

    heading(
        "Investigation archive",
        "Review and export completed reports."
    )

    if not gemini_reports:

        st.warning("No reports are available.")

    else:

        report_ids = [
            get_case_id(x)
            for x in gemini_reports
        ]

        selected = st.selectbox(
            "Choose report",
            report_ids
        )

        report = next(
            x for x in gemini_reports
            if get_case_id(x) == selected
        )

        metric_card(
            "Report reference",
            selected,
            "Completed investigation report"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.subheader("Report information")

        st.json(report)

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button(
            "Fetch saved report from FastAPI",
            key="riskgraph_fetch_live_report"
        ):

            with st.spinner("Retrieving saved Gemini report..."):

                live_report, live_report_error = api_get_json(
                    f"/reports/{selected}"
                )

            if live_report_error:

                st.error(live_report_error)

            elif live_report is not None:

                st.session_state[
                    "riskgraph_live_report_result"
                ] = {
                    "case_id": selected,
                    "result": live_report
                }

        report_from_api = st.session_state.get(
            "riskgraph_live_report_result"
        )

        if (
            isinstance(report_from_api, dict)
            and report_from_api.get("case_id") == selected
        ):

            live_report_data = report_from_api.get(
                "result", {}
            )

            st.success(
                "Saved report successfully retrieved from FastAPI."
            )

            st.caption(
                "Provider: "
                + str(live_report_data.get("provider", "N/A"))
                + " | Model: "
                + str(live_report_data.get("model", "N/A"))
            )

            with st.expander(
                "Live API report response",
                expanded=True
            ):

                st.json(
                    live_report_data.get(
                        "report",
                        live_report_data
                    )
                )

        st.download_button(
            "Download report",
            data=json.dumps(
                report,
                indent=4,
                default=str
            ),
            file_name=f"{selected}_report.json",
            mime="application/json"
        )

    if not gemini_summary.empty:

        st.markdown("<br>", unsafe_allow_html=True)

        heading(
            "Report evaluation",
            "Saved structural evaluation results."
        )

        render_table(
            gemini_summary,
            width="stretch",
            hide_index=True
        )


# ============================================================
# FOOTER
# ============================================================

html("""
<div class="footer">
    RISKGRAPH &nbsp; / &nbsp;
    FINANCIAL INTELLIGENCE PLATFORM
    <br><br>
    RESEARCH PROTOTYPE &nbsp; | &nbsp;
    RISK SCORES ARE DECISION-SUPPORT INDICATORS
</div>
""")
