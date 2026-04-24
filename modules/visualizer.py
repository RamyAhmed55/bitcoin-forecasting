import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Color palette ──────────────────────────────────────────────
COLORS = {
    "bg"         : "#0a0e1a",
    "card"       : "#111827",
    "grid"       : "#1e2a3a",
    "actual"     : "#38bdf8",
    "predicted"  : "#f97316",
    "ci_fill"    : "rgba(249,115,22,0.12)",
    "ci_line"    : "rgba(249,115,22,0.35)",
    "marker"     : "#a78bfa",
    "sma_20"     : "#34d399",
    "sma_50"     : "#fbbf24",
    "volume"     : "rgba(56,189,248,0.15)",
    "positive"   : "#10b981",
    "negative"   : "#ef4444",
    "text"       : "#e2e8f0",
    "text_muted" : "#64748b",
}

FONT = "IBM Plex Mono"


def _base_layout(title: str, height: int = 520) -> dict:
    """Shared dark layout applied to every chart."""
    return dict(
        title=dict(text=title, font=dict(family=FONT, size=15, color=COLORS["text"]), x=0.02),
        height=height,
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["card"],
        font=dict(family=FONT, color=COLORS["text_muted"], size=11),
        xaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=False,
                   tickfont=dict(size=10), rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=False,
                   tickprefix="$", tickformat=",.0f", tickfont=dict(size=10)),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=COLORS["grid"],
                    borderwidth=1, font=dict(size=10)),
        margin=dict(l=60, r=30, t=50, b=40),
        hovermode="x unified",
    )


# ── Chart 1: Main Forecast Chart ───────────────────────────────
def plot_forecast(df: pd.DataFrame, forecast_df: pd.DataFrame,
                  model_name: str = "Prophet", horizon: int = 30) -> go.Figure:
    """
    Main chart: historical price + forecast line + confidence band.
    Shows last 365 days of history + full forecast horizon.
    """
    cutoff      = df["Date"].max()
    history_365 = df[df["Date"] >= cutoff - pd.Timedelta(days=365)]
    future_only = forecast_df[forecast_df["Date"] > cutoff]

    fig = go.Figure()

    # Confidence interval band
    fig.add_trace(go.Scatter(
        x=pd.concat([future_only["Date"], future_only["Date"][::-1]]),
        y=pd.concat([future_only["Upper"], future_only["Lower"][::-1]]),
        fill="toself", fillcolor=COLORS["ci_fill"],
        line=dict(color=COLORS["ci_line"], width=0.5),
        name="Confidence Interval", hoverinfo="skip",
    ))

    # Historical price line
    fig.add_trace(go.Scatter(
        x=history_365["Date"], y=history_365["Price"],
        line=dict(color=COLORS["actual"], width=1.8),
        name="Actual BTC Price",
        hovertemplate="<b>Actual</b>: $%{y:,.0f}<extra></extra>",
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=future_only["Date"], y=future_only["Predicted"],
        line=dict(color=COLORS["predicted"], width=2, dash="dot"),
        name=f"{model_name} Forecast",
        hovertemplate="<b>Forecast</b>: $%{y:,.0f}<extra></extra>",
    ))

    # Vertical line at forecast start
    fig.add_shape(
        type="line",
        x0=str(cutoff), x1=str(cutoff),
        y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color=COLORS["marker"], width=1, dash="dash"),
    )
    fig.add_annotation(
        x=str(cutoff), y=1,
        xref="x", yref="paper",
        text="Forecast Start",
        showarrow=False,
        font=dict(color=COLORS["marker"], size=10, family=FONT),
        xanchor="left", yanchor="bottom",
    )

    fig.update_layout(**_base_layout(
        f"BTC/USD — {model_name} {horizon}-Day Forecast", height=520
    ))
    return fig


# ── Chart 2: Candlestick / Moving Averages ─────────────────────
def plot_moving_averages(df: pd.DataFrame,
                         show_sma20: bool = True,
                         show_sma50: bool = True) -> go.Figure:
    """
    Price line with optional SMA-20 and SMA-50 overlays.
    Shows full history with a range selector.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Price"],
        line=dict(color=COLORS["actual"], width=1.2),
        name="BTC Price", opacity=0.8,
        hovertemplate="$%{y:,.0f}<extra>BTC</extra>",
    ))

    if show_sma20:
        sma20 = df["Price"].rolling(20).mean()
        fig.add_trace(go.Scatter(
            x=df["Date"], y=sma20,
            line=dict(color=COLORS["sma_20"], width=1.5),
            name="SMA 20",
            hovertemplate="$%{y:,.0f}<extra>SMA20</extra>",
        ))

    if show_sma50:
        sma50 = df["Price"].rolling(50).mean()
        fig.add_trace(go.Scatter(
            x=df["Date"], y=sma50,
            line=dict(color=COLORS["sma_50"], width=1.5),
            name="SMA 50",
            hovertemplate="$%{y:,.0f}<extra>SMA50</extra>",
        ))

    layout = _base_layout("BTC/USD — Price History & Moving Averages", height=480)
    layout["xaxis"].update(dict(
        rangeselector=dict(
            buttons=[
                dict(count=3,  label="3M",  step="month", stepmode="backward"),
                dict(count=6,  label="6M",  step="month", stepmode="backward"),
                dict(count=1,  label="1Y",  step="year",  stepmode="backward"),
                dict(count=3,  label="3Y",  step="year",  stepmode="backward"),
                dict(step="all", label="All"),
            ],
            bgcolor=COLORS["card"], activecolor=COLORS["predicted"],
            font=dict(family=FONT, size=10, color=COLORS["text"]),
        ),
        rangeslider=dict(visible=True, bgcolor=COLORS["bg"], thickness=0.04),
        type="date",
    ))
    fig.update_layout(**layout)
    return fig


# ── Chart 3: Model Comparison ──────────────────────────────────
def plot_model_comparison(df: pd.DataFrame,
                           prophet_forecast: pd.DataFrame,
                           arima_forecast: pd.DataFrame) -> go.Figure:
    """
    Side-by-side overlay of Prophet vs ARIMA forecasts.
    """
    cutoff      = df["Date"].max()
    history_90  = df[df["Date"] >= cutoff - pd.Timedelta(days=90)]

    fig = go.Figure()

    # Actual last 90 days
    fig.add_trace(go.Scatter(
        x=history_90["Date"], y=history_90["Price"],
        line=dict(color=COLORS["actual"], width=2),
        name="Actual Price",
        hovertemplate="<b>Actual</b>: $%{y:,.0f}<extra></extra>",
    ))

    # Prophet forecast
    p_future = prophet_forecast[prophet_forecast["Date"] > cutoff]
    fig.add_trace(go.Scatter(
        x=p_future["Date"], y=p_future["Predicted"],
        line=dict(color=COLORS["predicted"], width=2, dash="dot"),
        name="Prophet",
        hovertemplate="<b>Prophet</b>: $%{y:,.0f}<extra></extra>",
    ))

    # ARIMA forecast
    fig.add_trace(go.Scatter(
        x=arima_forecast["Date"], y=arima_forecast["Predicted"],
        line=dict(color=COLORS["sma_20"], width=2, dash="dash"),
        name="ARIMA",
        hovertemplate="<b>ARIMA</b>: $%{y:,.0f}<extra></extra>",
    ))

    # CI bands
    fig.add_trace(go.Scatter(
        x=pd.concat([p_future["Date"], p_future["Date"][::-1]]),
        y=pd.concat([p_future["Upper"], p_future["Lower"][::-1]]),
        fill="toself", fillcolor="rgba(249,115,22,0.08)",
        line=dict(width=0), name="Prophet CI", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=pd.concat([arima_forecast["Date"], arima_forecast["Date"][::-1]]),
        y=pd.concat([arima_forecast["Upper"], arima_forecast["Lower"][::-1]]),
        fill="toself", fillcolor="rgba(52,211,153,0.08)",
        line=dict(width=0), name="ARIMA CI", hoverinfo="skip",
    ))

    fig.add_vline(x=cutoff, line_width=1, line_dash="dash",
                  line_color=COLORS["marker"])

    fig.update_layout(**_base_layout("Prophet vs ARIMA — Forecast Comparison", height=480))
    return fig


# ── Chart 4: Metrics Bar Chart ─────────────────────────────────
def plot_metrics_comparison(prophet_metrics: dict, arima_metrics: dict) -> go.Figure:
    """
    Grouped bar chart comparing MAE and RMSE between models.
    """
    models  = ["Prophet", "ARIMA"]
    mae_vals  = [prophet_metrics["MAE ($)"],  arima_metrics["MAE ($)"]]
    rmse_vals = [prophet_metrics["RMSE ($)"], arima_metrics["RMSE ($)"]]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="MAE ($)", x=models, y=mae_vals,
        marker_color=[COLORS["predicted"], COLORS["sma_20"]],
        text=[f"${v:,.0f}" for v in mae_vals],
        textposition="outside", textfont=dict(family=FONT, size=11),
    ))
    fig.add_trace(go.Bar(
        name="RMSE ($)", x=models, y=rmse_vals,
        marker_color=[COLORS["ci_line"], "rgba(52,211,153,0.5)"],
        text=[f"${v:,.0f}" for v in rmse_vals],
        textposition="outside", textfont=dict(family=FONT, size=11),
    ))

    layout = _base_layout("Backtest Error Metrics — MAE vs RMSE", height=400)
    layout["yaxis"].update(tickprefix="$", tickformat=",.0f")
    layout["xaxis"].update(showgrid=False)
    fig.update_layout(**layout, barmode="group")
    return fig


# ── Chart 5: Yearly Returns Heatmap ───────────────────────────
def plot_returns_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Monthly returns heatmap (year x month) showing % gain/loss per month.
    """
    df = df.copy()
    df["Year"]  = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month

    monthly = df.groupby(["Year", "Month"])["Price"].last().unstack()
    returns = monthly.pct_change(axis=1) * 100

    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    z      = returns.values
    years  = returns.index.tolist()
    months = [month_names[m-1] for m in returns.columns.tolist()]

    fig = go.Figure(go.Heatmap(
        z=z, x=months, y=[str(y) for y in years],
        colorscale=[
            [0.0,  "#ef4444"], [0.4, "#7f1d1d"],
            [0.5,  "#1e2a3a"],
            [0.6,  "#064e3b"], [1.0, "#10b981"],
        ],
        zmid=0,
        text=[[f"{v:.1f}%" if not pd.isna(v) else "" for v in row] for row in z],
        texttemplate="%{text}",
        textfont=dict(family=FONT, size=8),
        hovertemplate="<b>%{y} %{x}</b><br>Return: %{z:.1f}%<extra></extra>",
        colorbar=dict(
            title="%", ticksuffix="%",
            tickfont=dict(family=FONT, size=9, color=COLORS["text_muted"]),
            bgcolor=COLORS["bg"],
        ),
    ))

    layout = _base_layout("BTC Monthly Returns Heatmap (%)", height=500)
    layout.pop("yaxis")
    layout["xaxis"].update(showgrid=False)
    fig.update_layout(**layout,
        yaxis=dict(autorange="reversed", tickfont=dict(size=9, family=FONT),
                   gridcolor=COLORS["grid"]))
    return fig

def plot_fitted_vs_actual(hist_df: pd.DataFrame, model_name: str = "Prophet") -> go.Figure:
    """
    Show how well the model fits historical data.
    Actual price vs fitted values over the training period.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hist_df["Date"], y=hist_df["Actual"],
        line=dict(color=COLORS["actual"], width=1.5),
        name="Actual Price",
        hovertemplate="<b>Actual</b>: $%{y:,.0f}<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=hist_df["Date"], y=hist_df["Fitted"],
        line=dict(color=COLORS["predicted"], width=1.5, dash="dot"),
        name=f"{model_name} Fitted",
        hovertemplate="<b>Fitted</b>: $%{y:,.0f}<extra></extra>",
    ))

    if "Lower" in hist_df.columns and "Upper" in hist_df.columns:
        fig.add_trace(go.Scatter(
            x=pd.concat([hist_df["Date"], hist_df["Date"][::-1]]),
            y=pd.concat([hist_df["Upper"], hist_df["Lower"][::-1]]),
            fill="toself", fillcolor=COLORS["ci_fill"],
            line=dict(width=0), name="Confidence Band", hoverinfo="skip",
        ))

    fig.update_layout(**_base_layout(
        f"{model_name} — Fitted vs Actual (Historical)", height=480
    ))
    return fig


def plot_future_forecast(hist_df: pd.DataFrame, future_df: pd.DataFrame,
                          model_name: str = "Prophet", horizon: int = 30) -> go.Figure:
    """
    Show last 180 days of actual data + full future forecast.
    """
    last_date   = hist_df["Date"].max()
    history_180 = hist_df[hist_df["Date"] >= last_date - pd.Timedelta(days=180)]

    fig = go.Figure()

    # Confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([future_df["Date"], future_df["Date"][::-1]]),
        y=pd.concat([future_df["Upper"], future_df["Lower"][::-1]]),
        fill="toself", fillcolor=COLORS["ci_fill"],
        line=dict(width=0), name="Confidence Band", hoverinfo="skip",
    ))

    # Actual last 180 days
    fig.add_trace(go.Scatter(
        x=history_180["Date"], y=history_180["Actual"],
        line=dict(color=COLORS["actual"], width=2),
        name="Actual Price",
        hovertemplate="<b>Actual</b>: $%{y:,.0f}<extra></extra>",
    ))

    # Future forecast line
    fig.add_trace(go.Scatter(
        x=future_df["Date"], y=future_df["Predicted"],
        line=dict(color=COLORS["predicted"], width=2, dash="dot"),
        name=f"{model_name} Forecast",
        hovertemplate="<b>Forecast</b>: $%{y:,.0f}<extra></extra>",
    ))

    # Vertical line at forecast start
    fig.add_shape(
        type="line",
        x0=str(last_date), x1=str(last_date),
        y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color=COLORS["marker"], width=1, dash="dash"),
    )
    fig.add_annotation(
        x=str(last_date), y=1,
        xref="x", yref="paper",
        text="Forecast Start",
        showarrow=False,
        font=dict(color=COLORS["marker"], size=10, family=FONT),
        xanchor="left", yanchor="bottom",
    )

    fig.update_layout(**_base_layout(
        f"{model_name} — {horizon}-Day Future Forecast", height=500
    ))
    return fig