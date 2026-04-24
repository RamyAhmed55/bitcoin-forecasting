import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.seasonal import seasonal_decompose

from modules.csv_picker import load_csv_picker

st.set_page_config(
    page_title="BTC Forecast",
    page_icon="assets/favicon.png" if False else "₿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

.stApp, .main, .block-container, .stMarkdown, .stText,
h1, h2, h3, h4, p, li, .nav-bar, .lp-stack, .lp-card, .lp-pill, .kpi-card, .kpi-label,
.kpi-value, .preview-card, .metric-box, [data-testid="stTabs"] {
    font-family: 'Space Grotesk', sans-serif !important;
}
.stApp code, .stCodeBlock, [data-testid="stCodeBlock"], .kpi-label, .section-label, .lp-badge {
    font-family: 'JetBrains Mono', monospace !important;
}

.main { background-color: #080C14; position: relative; z-index: 1; }
.block-container { padding: 0 !important; max-width: 100% !important; }
div[data-testid="stToolbar"] { display: none !important; }
div[data-testid="stDecoration"] { display: none !important; }
section[data-testid="stSidebar"] { display: none; }

.lp-bg {
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(ellipse 80% 50% at 50% -20%, rgba(56, 189, 248, 0.18), transparent 55%),
        radial-gradient(ellipse 50% 40% at 100% 50%, rgba(14, 165, 233, 0.08), transparent 50%),
        #080C14;
}
.lp-stack {
    position: relative;
    z-index: 1;
    max-width: 720px;
    margin: 0 auto;
    padding: 1.5rem 1rem 3rem;
}
.lp-card {
    background: linear-gradient(160deg, #111A2A 0%, #0C1422 100%);
    border: 1px solid #1E3A5F;
    border-radius: 20px;
    padding: 2.25rem 2rem 1.75rem;
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.06) inset, 0 20px 50px rgba(0, 0, 0, 0.45);
}
.lp-card::before {
    content: "";
    display: block;
    height: 3px;
    width: 56px;
    border-radius: 2px;
    background: linear-gradient(90deg, #38BDF8, #0EA5E9);
    margin-bottom: 1.25rem;
}
.lp-pill {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7DD3FC;
    padding: 0.4rem 0.75rem;
    border-radius: 999px;
    border: 1px solid #1E3A5F;
    background: rgba(56, 189, 248, 0.1);
    margin-bottom: 1.25rem;
}
.lp-h1 {
    font-size: clamp(1.65rem, 4.5vw, 2.1rem);
    font-weight: 700;
    color: #F1F5F9;
    line-height: 1.2;
    margin: 0 0 0.6rem 0;
    letter-spacing: -0.02em;
}
.lp-lead {
    font-size: 0.95rem;
    line-height: 1.7;
    color: #94A3B8;
    margin: 0 0 1.5rem 0;
    max-width: 38em;
}
.lp-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.25rem;
}
.lp-badge {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.65rem;
    color: #64748B;
    padding: 0.35rem 0.65rem;
    border: 1px solid #1E2D40;
    border-radius: 8px;
    background: #0A0F19;
}
.lp-stage {
    margin-top: 1.75rem;
    padding: 1.25rem 1.25rem 0.5rem;
    background: #080C12;
    border: 1px solid #1E2D40;
    border-radius: 14px;
}
.lp-stage h3 {
    font-size: 0.8rem;
    font-weight: 600;
    color: #E2E8F0;
    margin: 0 0 0.25rem 0;
    letter-spacing: 0.02em;
}
.lp-stage .lp-stage-sub {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.65rem;
    color: #64748B;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.9rem;
}
.lp-foot {
    font-size: 0.7rem;
    color: #475569;
    font-family: 'JetBrains Mono', monospace !important;
    margin: 0.75rem 0 0 0;
    line-height: 1.5;
}

/* ── Nav bar ── */
.nav-bar {
    height: 52px;
    background: #080C14;
    border-bottom: 1px solid #0F1724;
    display: flex;
    align-items: center;
    padding: 0 40px;
    position: sticky;
    top: 0;
    z-index: 100;
}
.nav-logo {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px;
    color: #38BDF8;
    letter-spacing: 0.2em;
    text-transform: uppercase;
}
.nav-file {
    margin-left: auto;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px;
    color: #334155;
}

/* ── KPI Cards ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 12px;
    padding: 32px 40px 0;
}
.kpi-card {
    background: #0F1724;
    border: 1px solid #1E2D40;
    border-radius: 10px;
    padding: 18px 16px;
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px;
    color: #334155;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 18px;
    font-weight: 600;
    color: #E2E8F0;
}

/* ── Section ── */
.section-wrap { padding: 32px 40px; }
.section-label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px;
    color: #334155;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    margin-bottom: 16px;
}

/* ── Data Preview Card ── */
.preview-card {
    background: #0F1724;
    border: 1px solid #1E2D40;
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 12px;
}
.preview-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid #1E2D40;
    font-size: 13px;
}
.preview-row:last-child { border-bottom: none; }
.preview-key { color: #475569; font-family: 'JetBrains Mono', monospace !important; font-size: 11px; }
.preview-val { color: #E2E8F0; font-weight: 500; }

/* ── Forecast Button ── */
.forecast-btn-wrap {
    padding: 20px 40px 8px;
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 16px;
    position: sticky;
    top: 52px;
    z-index: 95;
    background: rgba(8, 12, 20, 0.96);
    border-bottom: 1px solid #0F1724;
}

/* ── Metric cards ── */
.metric-box {
    background: #0F1724;
    border: 1px solid #1E2D40;
    border-radius: 10px;
    padding: 20px;
}
.metric-box .m-label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px;
    color: #334155;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 10px;
}
.metric-box .m-value {
    font-size: 22px;
    font-weight: 600;
    color: #E2E8F0;
}
.metric-box .m-sub {
    font-size: 11px;
    color: #334155;
    margin-top: 4px;
    font-family: 'JetBrains Mono', monospace !important;
}

/* ── Model tag colors ── */
.model-tag {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px;
    padding: 3px 10px;
    border-radius: 6px;
    margin-bottom: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.model-tag.prophet  { background: rgba(249,115,22,0.12); color: #F97316; border: 1px solid rgba(249,115,22,0.3); }
.model-tag.arima    { background: rgba(52,211,153,0.12); color: #34D399; border: 1px solid rgba(52,211,153,0.3); }
.model-tag.xgboost  { background: rgba(167,139,250,0.12); color: #A78BFA; border: 1px solid rgba(167,139,250,0.3); }
.model-tag.lstm     { background: rgba(251,191,36,0.12); color: #FBBF24; border: 1px solid rgba(251,191,36,0.3); }

div[data-testid="stFileUploader"] {
    background: #080C14;
    border: 1px dashed #1E3A5F;
    border-radius: 10px;
    padding: 8px 12px;
}
div[data-testid="stFileUploader"]:hover { border-color: #38BDF8; }
div[data-testid="stButton"] > button {
    background: #38BDF8 !important;
    color: #080C14 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 28px !important;
    letter-spacing: 0.04em !important;
}
div[data-testid="stButton"] > button:hover { background: #7DD3FC !important; }
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stSelectSlider"] label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    color: #475569 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}
div[data-testid="stTabs"] [role="tablist"] {
    gap: 10px;
    border-bottom: 1px solid #1E2D40;
    padding-bottom: 6px;
}
div[data-testid="stTabs"] [role="tab"] {
    height: 44px;
    padding: 0 20px;
    border: 1px solid #1E2D40 !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 10px 10px 0 0;
    background: #0F1724 !important;
    color: #94A3B8 !important;
    font-weight: 600 !important;
}
div[data-testid="stTabs"] [role="tab"]:hover {
    border-color: #38BDF8 !important;
    color: #E2E8F0 !important;
}
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    border-color: #38BDF8 !important;
    border-bottom-color: #38BDF8 !important;
    color: #E2E8F0 !important;
}
.stAlert { border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════
# STATE
# ════════════════════════════════════════════════════════
defaults = {
    "page"           : "upload",
    "df"             : None,
    "filename"       : "",
    "show_settings"  : False,
    "forecast_done"  : False,
    "model_choice"   : "XGBoost",
    "horizon"        : 30,
    # Prophet
    "prophet_hist"   : None,
    "prophet_future" : None,
    "prophet_metrics": None,
    # ARIMA
    "arima_hist"     : None,
    "arima_future"   : None,
    "arima_metrics"  : None,
    # XGBoost
    "xgb_hist"       : None,
    "xgb_future"     : None,
    "xgb_metrics"    : None
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════
COLORS = {
    "bg"       : "#080C14",
    "card"     : "#0F1724",
    "grid"     : "#1E2D40",
    "actual"   : "#38BDF8",
    "predicted": "#F97316",
    "sma20"    : "#34D399",
    "sma50"    : "#FBBF24",
    "xgb"      : "#A78BFA",
    "lstm"     : "#FBBF24",
    "text"     : "#E2E8F0",
    "muted"    : "#475569",
}
FONT = "JetBrains Mono"

MODEL_COLORS = {
    "Prophet" : "#F97316",
    "ARIMA"   : "#34D399",
    "XGBoost" : "#A78BFA"
}

ALL_MODELS   = ["Prophet", "ARIMA", "XGBoost"]
SINGLE_MODELS = ALL_MODELS


def base_layout(title, height=420):
    return dict(
        title=dict(text=title, font=dict(family=FONT, size=13, color=COLORS["text"]), x=0.01),
        height=height,
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["card"],
        font=dict(family=FONT, color=COLORS["muted"], size=10),
        xaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=False,
                   tickfont=dict(size=9), rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=False,
                   tickprefix="$", tickformat=",.0f", tickfont=dict(size=9)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        margin=dict(l=60, r=30, t=44, b=36),
        hovermode="x unified",
    )


@st.cache_data(show_spinner=False)
def load_data(file_bytes, filename, col):
    import io
    from modules.data_loader import resample_to_daily
    df = pd.read_csv(io.BytesIO(file_bytes))
    date_col = next((c for c in df.columns if c.lower() in ["date", "timestamp"]), None)
    if date_col is None:
        raise ValueError(f"No date column found. Columns: {list(df.columns)}")
    sample = df[date_col].dropna().iloc[0]
    try:
        v = float(sample)
        df[date_col] = pd.to_datetime(df[date_col], unit="ms" if v > 1e12 else "s")
    except (ValueError, TypeError):
        df[date_col] = pd.to_datetime(df[date_col], infer_datetime_format=True)
    df = df.rename(columns={date_col: "Date"})
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found.")
    df = df[["Date", col]].rename(columns={col: "Price"})
    df = df.dropna().sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    if len(df) / df["Date"].dt.date.nunique() > 1.5:
        df = df.set_index("Date")["Price"].resample("D").last().dropna().reset_index()
        df.columns = ["Date", "Price"]
    return df


def kpi_html(summary: dict) -> str:
    cards = ""
    for label, value in summary.items():
        cards += f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>"""
    return f'<div class="kpi-grid">{cards}</div>'


def preview_html(rows: list) -> str:
    items = ""
    for k, v in rows:
        items += f'<div class="preview-row"><span class="preview-key">{k}</span><span class="preview-val">{v}</span></div>'
    return f'<div class="preview-card">{items}</div>'


def metric_box_html(label, value, sub="", color="#E2E8F0"):
    return f"""
    <div class="metric-box">
        <div class="m-label">{label}</div>
        <div class="m-value" style="color:{color}">{value}</div>
        <div class="m-sub">{sub}</div>
    </div>"""


def model_tag_html(name: str) -> str:
    cls = name.lower()
    return f'<span class="model-tag {cls}">{name}</span>'


def _model_keys(name: str):
    """Return session_state keys for hist/future/metrics of a model."""
    prefix = {"Prophet": "prophet", "ARIMA": "arima",
               "XGBoost": "xgb",    "LSTM": "lstm"}[name]
    return f"{prefix}_hist", f"{prefix}_future", f"{prefix}_metrics"


def _active_models(model_choice: str):
    if model_choice == "All":
        return ["Prophet", "ARIMA", "XGBoost"]
    if model_choice == "Both":
        return ["Prophet", "ARIMA"]
    return [model_choice]


# ── Forecast runner ────────────────────────────────────────────
def run_forecast(df, model_choice, horizon, confidence):
    from modules.forecaster import forecast_prophet, forecast_arima, forecast_xgboost

    models_to_run = _active_models(model_choice)

    runners = {
        "Prophet" : lambda: forecast_prophet(df,  horizon=horizon, interval_width=confidence),
        "ARIMA"   : lambda: forecast_arima(df,    horizon=horizon, interval_width=confidence),
        "XGBoost" : lambda: forecast_xgboost(df,  horizon=horizon, interval_width=confidence)
    }

    with st.spinner("Training models — this may take a minute..."):
        for name in models_to_run:
            try:
                hist, future, metrics = runners[name]()
                hk, fk, mk = _model_keys(name)
                st.session_state[hk] = hist
                st.session_state[fk] = future
                st.session_state[mk] = metrics
            except Exception as e:
                st.error(f"{name} failed: {e}")
                return

    st.session_state.model_choice  = model_choice
    st.session_state.horizon       = horizon
    st.session_state.forecast_done = True
    st.session_state.page          = "results"
    st.rerun()


@st.dialog("Forecast Configuration")
def forecast_dialog(df):
    model_choice = st.selectbox(
        "Forecasting Model",
        ["XGBoost", "Prophet", "ARIMA", "Both", "All"],
        index=0,
    )
    if model_choice == "Both":
        st.caption("Both = Prophet + ARIMA only.")
    if model_choice == "All":
        st.caption("All = Prophet + ARIMA + XGBoost.")
    horizon            = st.slider("Forecast Horizon (days)", 7, 365, 30, step=7)
    confidence_percent = st.slider("Confidence Interval (%)", 80, 100, 95, step=1)
    confidence         = confidence_percent / 100
    if st.button("Generate Forecast", use_container_width=True):
        run_forecast(df, model_choice, horizon, confidence)


# ════════════════════════════════════════════════════════
# PAGE 1 — UPLOAD
# ════════════════════════════════════════════════════════
if st.session_state.page == "upload":
    st.markdown('<div class="lp-bg" aria-hidden="true"></div>', unsafe_allow_html=True)

    _, col_main, _ = st.columns([1, 2.2, 1], gap="large")
    with col_main:
        st.markdown(
            """
            <div class="lp-stack">
                <div class="lp-card">
                    <div class="lp-pill">BTC &nbsp;·&nbsp; Forecast Terminal</div>
                    <h1 class="lp-h1">Bitcoin time-series analysis &amp; forecasting</h1>
                    <p class="lp-lead">
                        Import a historical Kaggle-style CSV, review data quality, then run
                        Prophet, ARIMA, XGBoost or LSTM with a configurable horizon and
                        confidence level. The pipeline resamples to daily for consistent modeling.
                    </p>
                    <div class="lp-badges">
                        <span class="lp-badge">Daily resample</span>
                        <span class="lp-badge">Prophet · ARIMA · XGBoost · LSTM</span>
                        <span class="lp-badge">Max 1 GB</span>
                        <span class="lp-badge">CI 80%–100%</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="lp-stack" style="padding-top:0;">
                <div class="lp-stage">
                    <h3>Import dataset</h3>
                    <p class="lp-stage-sub">CSV · date column + OHLCV · resampled to daily</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        price_col = st.selectbox("Select Price Type", ["Close", "Open", "High", "Low"], index=0)
        picked    = load_csv_picker()

        st.markdown(
            """
            <div class="lp-stack" style="padding-top:0.5rem;">
                <p class="lp-foot">
                    After import you go to analysis: charts, quality metrics, and Run forecast.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if picked is not None:
            file_bytes, fname = picked
            with st.spinner("Processing data..."):
                try:
                    df = load_data(file_bytes, fname, col=price_col)
                    st.session_state.df       = df
                    st.session_state.filename = fname
                    st.session_state.page     = "analysis"
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))


# ════════════════════════════════════════════════════════
# PAGE 2 — ANALYSIS
# ════════════════════════════════════════════════════════
elif st.session_state.page == "analysis":
    df = st.session_state.df

    st.markdown(f"""
    <div class="nav-bar">
        <span class="nav-logo">BTC / Forecast Terminal</span>
        <span class="nav-file">{st.session_state.filename}</span>
    </div>
    """, unsafe_allow_html=True)

    from modules.data_loader import get_summary
    summary = get_summary(df)
    st.markdown(kpi_html(summary), unsafe_allow_html=True)

    # ── Price chart ────────────────────────────────────
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Price History</div>', unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Price"],
        line=dict(color=COLORS["actual"], width=1.5),
        name="BTC/USD",
        hovertemplate="$%{y:,.0f}<extra></extra>",
    ))
    sma20 = df["Price"].rolling(20).mean()
    fig.add_trace(go.Scatter(
        x=df["Date"], y=sma20,
        line=dict(color=COLORS["sma20"], width=1.2), name="SMA 20",
    ))
    sma50 = df["Price"].rolling(50).mean()
    fig.add_trace(go.Scatter(
        x=df["Date"], y=sma50,
        line=dict(color=COLORS["sma50"], width=1.2), name="SMA 50",
    ))

    layout = base_layout("BTC / USD — Full History", height=380)
    layout["xaxis"].update(dict(
        rangeselector=dict(
            buttons=[
                dict(count=6,  label="6M", step="month", stepmode="backward"),
                dict(count=1,  label="1Y", step="year",  stepmode="backward"),
                dict(count=3,  label="3Y", step="year",  stepmode="backward"),
                dict(step="all", label="All"),
            ],
            bgcolor=COLORS["card"], activecolor=COLORS["predicted"],
            font=dict(family=FONT, size=10, color=COLORS["text"]),
        ),
        rangeslider=dict(visible=True, bgcolor=COLORS["bg"], thickness=0.03),
        type="date",
    ))
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Data Quality + Decomposition ──────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Data Quality</div>', unsafe_allow_html=True)
        missing       = df["Price"].isna().sum()
        full_range    = pd.date_range(df["Date"].min(), df["Date"].max())
        missing_days  = len(full_range) - len(df)
        daily_returns = df["Price"].pct_change().dropna()
        volatility    = daily_returns.std() * np.sqrt(365) * 100
        rows = [
            ("Total trading days", f"{len(df):,}"),
            ("Missing prices",     f"{missing}"),
            ("Missing date gaps",  f"{missing_days} days"),
            ("Annual volatility",  f"{volatility:.1f}%"),
            ("Max daily gain",     f"+{daily_returns.max()*100:.1f}%"),
            ("Max daily loss",     f"{daily_returns.min()*100:.1f}%"),
            ("Positive days",      f"{(daily_returns > 0).mean()*100:.1f}%"),
        ]
        st.markdown(preview_html(rows), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Seasonal Decomposition (last 2Y)</div>',
                    unsafe_allow_html=True)
        try:
            cutoff2y = df["Date"].max() - pd.DateOffset(years=2)
            df2y     = df[df["Date"] >= cutoff2y].set_index("Date")["Price"]
            decomp   = seasonal_decompose(df2y, model="multiplicative", period=365,
                                          extrapolate_trend="freq")
            fig_d = go.Figure()
            fig_d.add_trace(go.Scatter(
                x=decomp.trend.index, y=decomp.trend.values,
                line=dict(color=COLORS["actual"], width=1.5), name="Trend",
            ))
            fig_d.add_trace(go.Scatter(
                x=decomp.seasonal.index, y=decomp.seasonal.values,
                line=dict(color=COLORS["sma20"], width=1), name="Seasonal",
                yaxis="y2",
            ))
            layout_d = base_layout("Trend & Seasonality", height=320)
            layout_d["yaxis2"] = dict(
                overlaying="y", side="right",
                tickfont=dict(size=9), showgrid=False,
                gridcolor=COLORS["grid"], zeroline=False,
            )
            layout_d["legend"] = dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10),
                                      orientation="h", y=-0.15)
            fig_d.update_layout(**layout_d)
            st.plotly_chart(fig_d, use_container_width=True)
        except Exception:
            st.info("Decomposition requires at least 2 years of daily data.")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Returns Heatmap ────────────────────────────────
    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Monthly Returns Heatmap</div>',
                unsafe_allow_html=True)
    from modules.visualizer import plot_returns_heatmap
    st.plotly_chart(plot_returns_heatmap(df), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Forecast button ────────────────────────────────
    st.markdown('<div class="forecast-btn-wrap">', unsafe_allow_html=True)
    if st.button("Run Forecast", key="run_forecast_top_btn"):
        forecast_dialog(df)
    st.markdown('</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════
# PAGE 3 — RESULTS
# ════════════════════════════════════════════════════════
elif st.session_state.page == "results":

    from modules.visualizer import plot_fitted_vs_actual, plot_future_forecast, plot_metrics_comparison

    model_choice = st.session_state.model_choice
    horizon      = st.session_state.horizon
    active       = _active_models(model_choice)

    st.markdown(f"""
    <div class="nav-bar">
        <span class="nav-logo">BTC / Forecast Terminal</span>
        <span class="nav-file">{st.session_state.filename}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-wrap">', unsafe_allow_html=True)

    tab_metrics, tab_fit, tab_forecast, tab_back = st.tabs(
        ["Metrics", "Model Fit", "Forecast", "Back to Analysis"]
    )

    # ── TAB 1: Metrics ─────────────────────────────────
    with tab_metrics:
        st.markdown('<div class="section-label">Backtest Performance Metrics</div>',
                    unsafe_allow_html=True)

        for name in active:
            _, _, mk = _model_keys(name)
            metrics  = st.session_state[mk]
            if metrics is None:
                continue

            color = MODEL_COLORS[name]
            st.markdown(model_tag_html(name), unsafe_allow_html=True)
            cols_m = st.columns(4)
            items  = [
                ("MAE",     f"${metrics['MAE ($)']:,.0f}",  "Mean Absolute Error", color),
                ("RMSE",    f"${metrics['RMSE ($)']:,.0f}", "Root Mean Sq. Error", color),
                ("Model",   name,                           "Algorithm",           "#E2E8F0"),
                ("Horizon", f"{horizon}d",                  "Forecast window",     "#E2E8F0"),
            ]
            for col_ui, (label, val, sub, c) in zip(cols_m, items):
                col_ui.markdown(metric_box_html(label, val, sub, c), unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

        # Comparison bar chart — only when more than 1 model
        if len(active) > 1:
            all_metrics = {}
            for name in active:
                _, _, mk = _model_keys(name)
                if st.session_state[mk]:
                    all_metrics[name] = st.session_state[mk]

            if len(all_metrics) > 1:
                fig_cmp = go.Figure()
                names_list = list(all_metrics.keys())
                mae_vals   = [all_metrics[n]["MAE ($)"]  for n in names_list]
                rmse_vals  = [all_metrics[n]["RMSE ($)"] for n in names_list]
                bar_colors = [MODEL_COLORS[n] for n in names_list]

                fig_cmp.add_trace(go.Bar(
                    name="MAE ($)", x=names_list, y=mae_vals,
                    marker_color=bar_colors, opacity=0.9,
                    text=[f"${v:,.0f}" for v in mae_vals],
                    textposition="outside",
                ))
                fig_cmp.add_trace(go.Bar(
                    name="RMSE ($)", x=names_list, y=rmse_vals,
                    marker_color=bar_colors, opacity=0.5,
                    text=[f"${v:,.0f}" for v in rmse_vals],
                    textposition="outside",
                ))
                layout_cmp = base_layout("Model Comparison — MAE vs RMSE", height=380)
                layout_cmp["xaxis"].update(showgrid=False)
                layout_cmp["yaxis"].update(tickprefix="$")
                fig_cmp.update_layout(**layout_cmp, barmode="group")
                st.plotly_chart(fig_cmp, use_container_width=True)

    # ── TAB 2: Model Fit ───────────────────────────────
    with tab_fit:
        st.markdown('<div class="section-label">Fitted Values vs Actual Price</div>',
                    unsafe_allow_html=True)

        for name in active:
            hk, _, _ = _model_keys(name)
            hist      = st.session_state[hk]
            if hist is None:
                continue
            st.markdown(model_tag_html(name), unsafe_allow_html=True)
            st.plotly_chart(
                plot_fitted_vs_actual(hist, name),
                use_container_width=True,
            )

    # ── TAB 3: Future Forecast ─────────────────────────
    with tab_forecast:
        st.markdown('<div class="section-label">Future Price Forecast</div>',
                    unsafe_allow_html=True)

        # Overlay chart when multiple models selected
        if len(active) > 1:
            fig_ov = go.Figure()

            # Actual last 180 days from first available hist
            for name in active:
                hk, _, _ = _model_keys(name)
                hist = st.session_state[hk]
                if hist is not None:
                    last_date   = pd.to_datetime(hist["Date"]).max()
                    hist_180    = hist[pd.to_datetime(hist["Date"]) >= last_date - pd.Timedelta(days=180)]
                    fig_ov.add_trace(go.Scatter(
                        x=hist_180["Date"], y=hist_180["Actual"],
                        line=dict(color=COLORS["actual"], width=2),
                        name="Actual Price",
                    ))
                    break

            for name in active:
                hk, fk, _ = _model_keys(name)
                future = st.session_state[fk]
                if future is None:
                    continue
                color = MODEL_COLORS[name]
                fig_ov.add_trace(go.Scatter(
                    x=future["Date"], y=future["Predicted"],
                    line=dict(color=color, width=2, dash="dot"),
                    name=f"{name} Forecast",
                    hovertemplate=f"<b>{name}</b>: $%{{y:,.0f}}<extra></extra>",
                ))
                fig_ov.add_trace(go.Scatter(
                    x=pd.concat([pd.Series(future["Date"]), pd.Series(future["Date"])[::-1]]),
                    y=pd.concat([pd.Series(future["Upper"]), pd.Series(future["Lower"])[::-1]]),
                    fill="toself",
                    fillcolor=f"rgba{tuple(list(bytes.fromhex(color.lstrip('#'))) + [25])}",
                    line=dict(width=0),
                    name=f"{name} CI",
                    hoverinfo="skip",
                ))

            layout_ov = base_layout(f"All Models — {horizon}-Day Forecast Overlay", height=500)
            fig_ov.update_layout(**layout_ov)
            st.plotly_chart(fig_ov, use_container_width=True)
            st.markdown("<br>", unsafe_allow_html=True)

        # Individual charts per model
        for name in active:
            hk, fk, _ = _model_keys(name)
            hist   = st.session_state[hk]
            future = st.session_state[fk]
            if hist is None or future is None:
                continue
            st.markdown(model_tag_html(name), unsafe_allow_html=True)
            st.plotly_chart(
                plot_future_forecast(hist, future, name, horizon),
                use_container_width=True,
            )

    # ── TAB 4: Back ────────────────────────────────────
    with tab_back:
        st.markdown('<div class="section-label">Navigation</div>', unsafe_allow_html=True)
        _, center_btn, _ = st.columns([1, 1, 1])
        with center_btn:
            if st.button("Back to Analysis", use_container_width=True):
                st.session_state.page = "analysis"
                st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)