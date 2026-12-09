"""创业板ETF (159915) 专属量化分析看板 — Apple Dark Bento Edition (V1.1)

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import html
import os
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_fetcher import (
    DB_PATH,
    load_config,
    save_config,
    sync_market_data,
)
from signals import evaluate_all_signals

st.set_page_config(
    page_title="159915 · 创业板ETF 量化终端",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Apple Dark / Bento Design System (A-share Red=Up, Green=Down)
# ---------------------------------------------------------------------------
APPLE_CSS = """
<style>
    :root {
        --bg-canvas: #000000;
        --bg-surface: #111113;
        --bg-elevated: #1C1C1E;
        --border-subtle: rgba(255, 255, 255, 0.08);
        --border-hover: rgba(255, 255, 255, 0.16);
        --text-primary: #F5F5F7;
        --text-secondary: #86868B;
        --text-tertiary: #6E6E73;
        --apple-red: #FF453A;
        --apple-green: #30D158;
        --apple-amber: #FF9F0A;
        --apple-blue: #2997FF;
    }

    html, body, [class*="css"], .stApp {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
                     "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif !important;
        background-color: var(--bg-canvas) !important;
        color: var(--text-primary) !important;
        -webkit-font-smoothing: antialiased;
    }

    .stApp {
        background:
            radial-gradient(900px 420px at 18% -10%, rgba(41, 151, 255, 0.08), transparent 60%),
            radial-gradient(760px 380px at 86% -12%, rgba(255, 69, 58, 0.06), transparent 60%),
            #000000 !important;
    }

    /* Hide noisy default Streamlit chrome while keeping sidebar toggle accessible */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: rgba(0, 0, 0, 0.65) !important;
        backdrop-filter: blur(20px);
    }

    section[data-testid="stSidebar"] {
        background-color: #0A0A0C !important;
        border-right: 1px solid var(--border-subtle) !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        border-radius: 999px !important;
        font-weight: 500 !important;
        border: 1px solid var(--border-subtle) !important;
        transition: all 0.2s ease !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: #2997FF !important;
        color: #FFFFFF !important;
        border: none !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background: #0077ED !important;
    }

    .block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 3.5rem !important;
        max-width: 1400px !important;
    }

    .tabular {
        font-variant-numeric: tabular-nums;
        font-feature-settings: "tnum";
    }

    /* Hero Banner */
    .apple-hero {
        background: linear-gradient(180deg, rgba(28, 28, 30, 0.78) 0%, rgba(17, 17, 19, 0.92) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 24px;
        padding: 28px 32px;
        margin-bottom: 18px;
        backdrop-filter: blur(24px);
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 24px;
        flex-wrap: wrap;
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--text-secondary);
        margin-bottom: 8px;
    }
    .hero-tag {
        background: rgba(255, 255, 255, 0.08);
        color: #F5F5F7;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        letter-spacing: 0.04em;
    }
    .hero-price-row {
        display: flex;
        align-items: baseline;
        gap: 14px;
        flex-wrap: wrap;
    }
    .hero-price {
        font-size: 3.35rem;
        font-weight: 700;
        letter-spacing: -0.035em;
        line-height: 1.02;
        color: var(--text-primary);
    }
    .hero-delta {
        display: inline-flex;
        align-items: center;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.96rem;
        font-weight: 600;
        letter-spacing: -0.01em;
    }
    .delta-up { background: rgba(255, 69, 58, 0.14); color: var(--apple-red); }
    .delta-dn { background: rgba(48, 209, 88, 0.14); color: var(--apple-green); }
    .delta-flat { background: rgba(255, 255, 255, 0.08); color: var(--text-secondary); }

    .hero-meta {
        margin-top: 12px;
        font-size: 0.84rem;
        color: var(--text-secondary);
        display: flex;
        gap: 18px;
        flex-wrap: wrap;
    }
    .hero-meta span strong {
        color: #D2D2D7;
        font-weight: 500;
    }

    /* Right Score Ring Card inside Hero */
    .hero-verdict {
        min-width: 260px;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid var(--border-subtle);
        border-radius: 18px;
        padding: 18px 22px;
        text-align: right;
    }
    .verdict-eyebrow {
        font-size: 0.75rem;
        color: var(--text-secondary);
        letter-spacing: 0.04em;
    }
    .verdict-score {
        font-size: 2.35rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        line-height: 1.1;
        margin: 4px 0 6px 0;
    }
    .verdict-label {
        font-size: 0.9rem;
        font-weight: 600;
        color: var(--text-primary);
    }
    .mini-track {
        width: 100%;
        height: 4px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.09);
        overflow: hidden;
        margin-top: 10px;
    }
    .mini-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Bento Stat Cards */
    .bento-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 20px;
        padding: 20px 22px;
        height: 100%;
        transition: border-color 0.25s ease, transform 0.25s ease;
    }
    .bento-card:hover {
        border-color: var(--border-hover);
        transform: translateY(-1px);
    }
    .bento-label {
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--text-secondary);
        margin-bottom: 8px;
        letter-spacing: 0.02em;
    }
    .bento-val {
        font-size: 1.65rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        line-height: 1.2;
        color: var(--text-primary);
    }
    .bento-sub {
        font-size: 0.8rem;
        color: var(--text-secondary);
        margin-top: 8px;
        line-height: 1.45;
    }

    .c-up { color: var(--apple-red) !important; }
    .c-dn { color: var(--apple-green) !important; }
    .c-mid { color: var(--apple-amber) !important; }
    .c-blue { color: var(--apple-blue) !important; }
    .c-muted { color: var(--text-secondary) !important; }

    /* Section Heading - Apple Minimal */
    .sec-head {
        margin: 28px 0 14px 2px;
        display: flex;
        justify-content: space-between;
        align-items: baseline;
    }
    .sec-title {
        font-size: 1.22rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: var(--text-primary);
    }
    .sec-caption {
        font-size: 0.82rem;
        color: var(--text-secondary);
    }

    /* Chart Container */
    .chart-shell {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 22px;
        padding: 16px 18px 10px 18px;
        margin-bottom: 8px;
    }

    /* Signal Cards (Bento 2x3) */
    .sig-bento {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 20px;
        padding: 20px 22px 18px 22px;
        margin-bottom: 14px;
        min-height: 196px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: border-color 0.25s ease, transform 0.25s ease;
    }
    .sig-bento:hover {
        border-color: var(--border-hover);
        transform: translateY(-2px);
    }
    .sig-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
    }
    .sig-name {
        font-size: 0.8rem;
        font-weight: 500;
        color: var(--text-secondary);
        letter-spacing: 0.02em;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
    }
    .sp-bull { background: rgba(255, 69, 58, 0.14); color: var(--apple-red); }
    .sp-neutral { background: rgba(255, 159, 10, 0.14); color: var(--apple-amber); }
    .sp-bear { background: rgba(48, 209, 88, 0.14); color: var(--apple-green); }

    .led-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }
    .dot-bull { background: var(--apple-red); box-shadow: 0 0 8px rgba(255, 69, 58, 0.8); }
    .dot-neutral { background: var(--apple-amber); box-shadow: 0 0 8px rgba(255, 159, 10, 0.8); }
    .dot-bear { background: var(--apple-green); box-shadow: 0 0 8px rgba(48, 209, 88, 0.8); }

    .sig-headline {
        font-size: 1.14rem;
        font-weight: 600;
        letter-spacing: -0.015em;
        color: var(--text-primary);
        margin-bottom: 6px;
    }
    .sig-metric-line {
        font-size: 0.78rem;
        color: #A1A1A6;
        padding-bottom: 10px;
        margin-bottom: 10px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    }
    .sig-desc {
        font-size: 0.83rem;
        color: #C7C7CC;
        line-height: 1.55;
    }

    /* Weight Stock List - Apple Stocks Style */
    .stocks-box {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 20px;
        padding: 8px 20px;
    }
    .stock-row {
        display: grid;
        grid-template-columns: 1.4fr 1fr 1.1fr 0.85fr;
        align-items: center;
        padding: 13px 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        gap: 10px;
    }
    .stock-row:last-child { border-bottom: none; }
    .stk-name {
        font-size: 0.92rem;
        font-weight: 600;
        color: var(--text-primary);
    }
    .stk-code {
        font-size: 0.74rem;
        color: var(--text-secondary);
        margin-top: 2px;
    }
    .stk-price {
        font-size: 0.92rem;
        font-weight: 500;
        color: var(--text-primary);
        text-align: right;
    }
    .stk-amt {
        font-size: 0.74rem;
        color: var(--text-secondary);
        text-align: right;
        margin-top: 2px;
    }
    .bar-wrap {
        height: 6px;
        background: rgba(255, 255, 255, 0.06);
        border-radius: 999px;
        overflow: hidden;
    }
    .stk-pill {
        display: inline-block;
        min-width: 72px;
        text-align: center;
        padding: 5px 10px;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Radio as Apple Segmented Control */
    div[role="radiogroup"] {
        background: #161618;
        border: 1px solid var(--border-subtle);
        border-radius: 999px;
        padding: 3px 6px;
        display: inline-flex !important;
        gap: 4px;
    }
    div[role="radiogroup"] label {
        padding: 4px 12px !important;
        border-radius: 999px !important;
        margin: 0 !important;
    }

    /* Polish DataFrames & Code Block */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        overflow: hidden;
    }
    [data-testid="stCodeBlock"] {
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        overflow: hidden;
    }
</style>
"""
st.markdown(APPLE_CSS, unsafe_allow_html=True)


def _color_cls(val: float) -> str:
    if val > 0:
        return "c-up"
    if val < 0:
        return "c-dn"
    return "c-muted"


def _score_hex(score: float) -> str:
    if score >= 65:
        return "#FF453A"
    if score >= 40:
        return "#FF9F0A"
    return "#30D158"


def build_kline_figure(
    df: pd.DataFrame,
    chart_events: pd.DataFrame,
    sr: dict[str, Any],
    config: dict[str, Any],
    range_key: str,
    show_ma: bool,
    show_sr: bool,
    show_pos: bool,
    show_signals: bool,
) -> go.Figure:
    """Build minimalist Apple-dark 3-panel Plotly chart: K-line + Volume + MACD."""
    range_map = {"60D": 60, "120D": 120, "250D": 250, "ALL": len(df)}
    n_bars = range_map.get(range_key, 120)
    sub = df.tail(n_bars).copy().reset_index(drop=True)
    x_dates = sub["date"].astype(str)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.60, 0.19, 0.21],
    )

    # 1. Candlesticks (Apple Red/Green)
    fig.add_trace(
        go.Candlestick(
            x=x_dates,
            open=sub["open"],
            high=sub["high"],
            low=sub["low"],
            close=sub["close"],
            name="159915",
            increasing_line_color="#FF453A",
            increasing_fillcolor="#FF453A",
            decreasing_line_color="#30D158",
            decreasing_fillcolor="#30D158",
            whiskerwidth=0.5,
        ),
        row=1,
        col=1,
    )

    if show_ma:
        ma_styles = [
            ("MA5", "rgba(245, 245, 247, 0.85)", 1.15),
            ("MA10", "#64D2FF", 1.15),
            ("MA20", "#BF5AF2", 1.45),
            ("MA60", "#FFD60A", 1.55),
        ]
        for col_name, color, width in ma_styles:
            if col_name in sub.columns:
                fig.add_trace(
                    go.Scatter(
                        x=x_dates,
                        y=sub[col_name],
                        mode="lines",
                        name=col_name,
                        line=dict(color=color, width=width),
                        hovertemplate=f"{col_name}: %{{y:.3f}}<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

    if show_sr and sr.get("support", 0) > 0:
        fig.add_hline(
            y=sr["support"],
            line_dash="dot",
            line_color="rgba(48, 209, 88, 0.55)",
            line_width=1.1,
            annotation_text=f"支撑 {sr['support']:.3f}",
            annotation_position="bottom left",
            annotation_font_color="rgba(48, 209, 88, 0.85)",
            annotation_font_size=10,
            row=1,
            col=1,
        )
    if show_sr and sr.get("resistance", 0) > 0:
        fig.add_hline(
            y=sr["resistance"],
            line_dash="dot",
            line_color="rgba(255, 159, 10, 0.55)",
            line_width=1.1,
            annotation_text=f"压力 {sr['resistance']:.3f}",
            annotation_position="top left",
            annotation_font_color="rgba(255, 159, 10, 0.85)",
            annotation_font_size=10,
            row=1,
            col=1,
        )

    if show_pos:
        cost = float(config.get("cost_price", 0))
        target = float(config.get("target_price", 0))
        stop = float(config.get("stop_loss_price", 0))
        if cost > 0:
            fig.add_hline(
                y=cost,
                line_dash="dash",
                line_color="rgba(255, 214, 10, 0.78)",
                line_width=1.25,
                annotation_text=f"成本 {cost:.4f}",
                annotation_position="top right",
                annotation_font_color="#FFD60A",
                annotation_font_size=10,
                row=1,
                col=1,
            )
        if target > 0:
            fig.add_hline(
                y=target,
                line_dash="dash",
                line_color="rgba(255, 69, 58, 0.8)",
                line_width=1.25,
                annotation_text=f"止盈 {target:.3f}",
                annotation_position="top right",
                annotation_font_color="#FF453A",
                annotation_font_size=10,
                row=1,
                col=1,
            )
        if stop > 0:
            fig.add_hline(
                y=stop,
                line_dash="dash",
                line_color="rgba(48, 209, 88, 0.8)",
                line_width=1.25,
                annotation_text=f"止损 {stop:.3f}",
                annotation_position="bottom right",
                annotation_font_color="#30D158",
                annotation_font_size=10,
                row=1,
                col=1,
            )

    if show_signals and not chart_events.empty:
        visible_dates = set(x_dates.tolist())
        ev = chart_events[chart_events["date"].astype(str).isin(visible_dates)]
        palette = {
            "gold_cross": "#FF453A",
            "death_cross": "#30D158",
            "breakout": "#FFD60A",
            "bull_div": "#64D2FF",
        }
        for kind, grp in ev.groupby("kind"):
            sample = grp.iloc[0]
            col_hex = palette.get(str(kind), "#2997FF")
            fig.add_trace(
                go.Scatter(
                    x=grp["date"].astype(str),
                    y=grp["price"],
                    mode="markers+text" if len(grp) <= 5 else "markers",
                    name=str(sample["label"]),
                    text=[str(sample["label"])] * len(grp),
                    textposition="bottom center" if kind != "death_cross" else "top center",
                    textfont=dict(size=10, color=col_hex),
                    marker=dict(
                        symbol=str(sample["symbol"]),
                        size=9,
                        color=col_hex,
                        line=dict(color="#111113", width=1.2),
                    ),
                    hovertemplate=f"{sample['label']}<br>日期: %{{x}}<br>参考价: %{{y:.3f}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    # 2. Volume
    vol_colors = [
        "rgba(255, 69, 58, 0.72)" if c >= o else "rgba(48, 209, 88, 0.72)"
        for c, o in zip(sub["close"].to_numpy(), sub["open"].to_numpy())
    ]
    fig.add_trace(
        go.Bar(
            x=x_dates,
            y=sub["volume"] / 1e4,
            name="成交量(万手)",
            marker_color=vol_colors,
            marker_line_width=0,
            hovertemplate="成交量: %{y:.1f} 万手<extra></extra>",
        ),
        row=2,
        col=1,
    )
    if "VOL_MA5" in sub.columns:
        fig.add_trace(
            go.Scatter(
                x=x_dates,
                y=sub["VOL_MA5"] / 1e4,
                mode="lines",
                name="5日均量",
                line=dict(color="rgba(255, 214, 10, 0.75)", width=1.1),
                hovertemplate="5日均量: %{y:.1f} 万手<extra></extra>",
            ),
            row=2,
            col=1,
        )

    # 3. MACD
    macd_colors = [
        "rgba(255, 69, 58, 0.78)" if v >= 0 else "rgba(48, 209, 88, 0.78)"
        for v in sub["MACD_HIST"].to_numpy()
    ]
    fig.add_trace(
        go.Bar(
            x=x_dates,
            y=sub["MACD_HIST"],
            name="MACD",
            marker_color=macd_colors,
            marker_line_width=0,
            hovertemplate="MACD柱: %{y:.4f}<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=sub["DIF"],
            mode="lines",
            name="DIF",
            line=dict(color="#F5F5F7", width=1.15),
            hovertemplate="DIF: %{y:.4f}<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=sub["DEA"],
            mode="lines",
            name="DEA",
            line=dict(color="#FF9F0A", width=1.15),
            hovertemplate="DEA: %{y:.4f}<extra></extra>",
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=660,
        margin=dict(l=8, r=14, t=14, b=10),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#1C1C1E",
            bordercolor="rgba(255,255,255,0.12)",
            font=dict(color="#F5F5F7", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=11, color="#A1A1A6"),
            bgcolor="rgba(0,0,0,0)",
        ),
    )

    for r in (1, 2, 3):
        fig.update_xaxes(
            type="category",
            nticks=9,
            showgrid=True,
            gridcolor="rgba(255, 255, 255, 0.045)",
            zeroline=False,
            tickfont=dict(size=10, color="#6E6E73"),
            row=r,
            col=1,
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(255, 255, 255, 0.045)",
            zeroline=False,
            tickfont=dict(size=10, color="#86868B"),
            row=r,
            col=1,
        )

    fig.update_yaxes(title_text="", row=1, col=1)
    fig.update_yaxes(title_text="万手", title_font=dict(size=10, color="#6E6E73"), row=2, col=1)
    fig.update_yaxes(title_text="MACD", title_font=dict(size=10, color="#6E6E73"), row=3, col=1)
    return fig


def render_bento_stat(
    label: str,
    value: str,
    sub: str,
    val_cls: str = "",
    bar_pct: float | None = None,
    bar_color: str = "#2997FF",
) -> str:
    bar_html = ""
    if bar_pct is not None:
        clamped = max(0.0, min(100.0, bar_pct))
        bar_html = (
            f'<div class="mini-track">'
            f'<div class="mini-fill" style="width:{clamped:.1f}%;background:{bar_color};"></div>'
            f'</div>'
        )
    return (
        f'<div class="bento-card">'
        f'<div class="bento-label">{html.escape(label)}</div>'
        f'<div class="bento-val tabular {val_cls}">{html.escape(value)}</div>'
        f'<div class="bento-sub tabular">{html.escape(sub)}</div>'
        f'{bar_html}'
        f'</div>'
    )


def render_signal_bento(sig: dict[str, Any]) -> str:
    st_cls = sig["status"]
    st_text = {"bull": "看多", "neutral": "中性", "bear": "警示"}.get(st_cls, "中性")
    score = float(sig["score"])
    bar_color = _score_hex(score)
    clean_title = sig["title"].split(". ", 1)[-1] if ". " in sig["title"] else sig["title"]
    return (
        f'<div class="sig-bento">'
        f'<div>'
        f'<div class="sig-top">'
        f'<span class="sig-name">{html.escape(clean_title)}</span>'
        f'<span class="status-pill sp-{st_cls}">'
        f'<span class="led-dot dot-{st_cls}"></span>'
        f'{st_text} · {score:.0f}'
        f'</span>'
        f'</div>'
        f'<div class="sig-headline">{html.escape(sig["label"])}</div>'
        f'<div class="sig-metric-line tabular">{html.escape(sig["metrics"])}</div>'
        f'<div class="sig-desc">{html.escape(sig["reason"])}</div>'
        f'</div>'
        f'<div class="mini-track" style="margin-top:14px;">'
        f'<div class="mini-fill" style="width:{max(4.0, min(100.0, score)):.1f}%;background:{bar_color};"></div>'
        f'</div>'
        f'</div>'
    )


@st.cache_data(ttl=120, show_spinner=False)
def _cached_sync_market(force_full: bool = False, force_refresh: bool = False) -> dict[str, Any]:
    """Process-level 2-minute shared cache to protect upstream APIs under concurrent visitors."""
    return sync_market_data(force_full=force_full, force_refresh=force_refresh)


def _is_public_mode(base_cfg: dict[str, Any]) -> bool:
    env_flag = os.environ.get("DASHBOARD_PUBLIC_MODE", "").strip().lower()
    if env_flag in ("1", "true", "yes"):
        return True
    return bool(base_cfg.get("public_mode", False))


def main() -> None:
    if "force_refresh" not in st.session_state:
        st.session_state.force_refresh = False
    if "force_full" not in st.session_state:
        st.session_state.force_full = False

    base_config = load_config()
    public_mode = _is_public_mode(base_config)
    if public_mode:
        if "user_config" not in st.session_state:
            st.session_state.user_config = dict(base_config)
        config = st.session_state.user_config
    else:
        config = base_config

    # -----------------------------------------------------------------------
    # Sidebar: Minimal Controls & Position Persistence
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            '<div style="font-size:1.05rem;font-weight:600;color:#F5F5F7;margin-bottom:10px;">控制中心</div>',
            unsafe_allow_html=True,
        )
        c_btn1, c_btn2 = st.columns([3, 2])
        with c_btn1:
            if st.button("刷新行情", type="primary", width="stretch"):
                st.session_state.force_refresh = True
        with c_btn2:
            if st.button("重拉5年", width="stretch", help="重新全量同步近5年前复权K线"):
                st.session_state.force_full = True
                st.session_state.force_refresh = True

        privacy_mode = st.toggle(
            "隐私分享模式",
            value=False,
            help="开启后隐藏具体持仓份数、本金与盈亏金额，方便截屏或分享给他人查看",
        )

        st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.86rem;font-weight:600;color:#A1A1A6;margin-bottom:6px;">持仓与风控参数</div>',
            unsafe_allow_html=True,
        )
        with st.form("position_config_form"):
            cost_price = st.number_input(
                "持仓成本价 (元)",
                min_value=0.0,
                max_value=50.0,
                value=float(config.get("cost_price", 2.5874)),
                step=0.001,
                format="%.4f",
            )
            shares = st.number_input(
                "持仓数量 (份)",
                min_value=0,
                max_value=10_000_000,
                value=int(config.get("shares", 1300)),
                step=100,
            )
            target_price = st.number_input(
                "止盈目标价 (元)",
                min_value=0.0,
                max_value=50.0,
                value=float(config.get("target_price", 2.75)),
                step=0.01,
                format="%.3f",
            )
            stop_loss_price = st.number_input(
                "防守止损价 (元，0=不设)",
                min_value=0.0,
                max_value=50.0,
                value=float(config.get("stop_loss_price", 2.283)),
                step=0.01,
                format="%.3f",
            )
            submit_label = "应用到当前页面" if public_mode else "保存参数"
            saved = st.form_submit_button(submit_label, width="stretch")
            if saved:
                updated_cfg = {
                    **config,
                    "cost_price": round(float(cost_price), 4),
                    "shares": int(shares),
                    "target_price": round(float(target_price), 4),
                    "stop_loss_price": round(float(stop_loss_price), 4),
                }
                if public_mode:
                    st.session_state.user_config = updated_cfg
                    st.success("已应用到你的当前会话（不影响其他访客）")
                else:
                    config = save_config(updated_cfg)
                    st.success("已保存到 config.json")
                st.rerun()
        if public_mode:
            st.caption("🌐 公网分享模式：参数仅保存在你的浏览器会话中，访客互不干扰。")

    # -----------------------------------------------------------------------
    # Sync Data
    # -----------------------------------------------------------------------
    do_refresh = st.session_state.force_refresh
    do_full = st.session_state.force_full
    st.session_state.force_refresh = False
    st.session_state.force_full = False

    with st.spinner("同步行情数据..."):
        if do_refresh or do_full:
            _cached_sync_market.clear()
        market = _cached_sync_market(force_full=do_full, force_refresh=do_refresh)

    kline_df: pd.DataFrame = market["kline_df"]
    etf_quote = market["etf_quote"]
    weight_quotes = market["weight_quotes"]
    warnings = market["warnings"]
    meta = market["meta"]

    with st.sidebar:
        st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.82rem;font-weight:600;color:#86868B;margin-bottom:4px;">本地缓存状态</div>',
            unsafe_allow_html=True,
        )
        if not kline_df.empty:
            st.caption(f"SQLite：{DB_PATH.name}（{len(kline_df)} 根K线）")
            st.caption(f"区间：{kline_df['date'].iloc[0]} → {kline_df['date'].iloc[-1]}")
        st.caption(f"模式：{market['source_mode']}")
        st.caption(f"更新：{meta.get('last_quote_sync', '-')}")

    for w in warnings:
        st.warning(w)

    if kline_df.empty:
        st.error("本地缓存为空且无法连接数据源，请检查网络后点击左侧「刷新行情」。")
        return

    # -----------------------------------------------------------------------
    # Compute Signals
    # -----------------------------------------------------------------------
    result = evaluate_all_signals(kline_df, etf_quote, weight_quotes, config)
    df_ind = result["df"]
    pos = result["position"]
    latest_row = df_ind.iloc[-1]

    price = float(etf_quote["price"]) if (etf_quote and etf_quote.get("price", 0) > 0) else float(latest_row["close"])
    pct_chg = float(etf_quote["pct_chg"]) if etf_quote else float(latest_row["pct_chg"])
    chg_val = (
        float(etf_quote["chg"])
        if etf_quote
        else (round(price - float(df_ind["close"].iloc[-2]), 4) if len(df_ind) >= 2 else 0.0)
    )
    amount_yi = (
        float(etf_quote["amount"]) / 1e8
        if (etf_quote and etf_quote.get("amount", 0) > 0)
        else float(latest_row["amount"]) / 1e8
    )
    turnover = float(etf_quote.get("turnover", 0)) if etf_quote else 0.0
    quote_time = etf_quote["quote_time"] if etf_quote else str(latest_row["date"])
    eff_vr = result["effective_vol_ratio"]
    vr_note = result["vol_ratio_note"]
    sc = result["composite_score"]
    sc_hex = _score_hex(sc)

    # -----------------------------------------------------------------------
    # 1. Apple Hero Banner
    # -----------------------------------------------------------------------
    delta_cls = "delta-up" if pct_chg > 0 else ("delta-dn" if pct_chg < 0 else "delta-flat")
    st.markdown(
        f'<div class="apple-hero">'
        f'<div>'
        f'<div class="hero-eyebrow">'
        f'<span class="hero-tag">SZSE · 159915</span>'
        f'<span>创业板ETF易方达</span>'
        f'</div>'
        f'<div class="hero-price-row">'
        f'<div class="hero-price tabular">{price:.3f}</div>'
        f'<div class="hero-delta tabular {delta_cls}">{chg_val:+.3f} ({pct_chg:+.2f}%)</div>'
        f'</div>'
        f'<div class="hero-meta tabular">'
        f'<span>成交额 <strong>{amount_yi:.2f} 亿</strong></span>'
        f'<span>{html.escape(vr_note)} <strong>{eff_vr:.2f}x</strong></span>'
        f'<span>换手率 <strong>{turnover:.2f}%</strong></span>'
        f'<span>数据时间 <strong>{html.escape(str(quote_time))}</strong></span>'
        f'</div>'
        f'</div>'
        f'<div class="hero-verdict">'
        f'<div class="verdict-eyebrow">综合多空评分 · 确定性量化模型</div>'
        f'<div class="verdict-score tabular" style="color:{sc_hex};">{sc:.1f}<span style="font-size:1rem;color:#6E6E73;font-weight:500;"> / 100</span></div>'
        f'<div class="verdict-label">{html.escape(result["action_label"])}</div>'
        f'<div class="mini-track"><div class="mini-fill" style="width:{sc:.1f}%;background:{sc_hex};"></div></div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # 2. Bento KPI Strip (4 spacious cards)
    # -----------------------------------------------------------------------
    b1, b2, b3, b4 = st.columns(4, gap="medium")
    with b1:
        if privacy_mode:
            pnl_val = f"{pos['pnl_pct']:+.2f}%"
            pnl_sub = f"隐私模式已开启 ｜ 成本参考 {pos['cost_price']:.4f}"
        else:
            pnl_val = f"{pos['pnl_yuan']:+.2f} 元"
            pnl_sub = f"{pos['pnl_pct']:+.2f}% ｜ {pos['shares']} 份 @ {pos['cost_price']:.4f}（保本 {pos['breakeven']:.3f}）"
        st.markdown(
            render_bento_stat("当前持仓浮盈亏", pnl_val, pnl_sub, _color_cls(pos["pnl_pct"])),
            unsafe_allow_html=True,
        )

    with b2:
        if pos["dist_target_pct"] is not None:
            t_pct = pos["dist_target_pct"]
            t_val = f"差 +{t_pct:.2f}%" if t_pct > 0 else f"已超 {abs(t_pct):.2f}%"
            t_cls = "c-mid" if t_pct > 0 else "c-up"
            prog = (price / pos["target_price"] * 100.0) if pos["target_price"] > 0 else 0.0
            t_sub = f"止盈目标 {pos['target_price']:.3f} ｜ 达成度 {min(100.0, prog):.1f}%"
            st.markdown(
                render_bento_stat("距离目标止盈价", t_val, t_sub, t_cls, bar_pct=prog, bar_color="#FF453A"),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                render_bento_stat("距离目标止盈价", "未设置", "可在左侧侧边栏配置止盈目标", "c-muted"),
                unsafe_allow_html=True,
            )

    with b3:
        if pos["dist_stop_pct"] is not None:
            s_pct = pos["dist_stop_pct"]
            s_val = f"+{s_pct:.2f}%" if s_pct >= 0 else f"跌破 {s_pct:.2f}%"
            s_cls = "c-blue" if s_pct >= 3 else ("c-mid" if s_pct >= 0 else "c-dn")
            if privacy_mode:
                s_sub = f"防守止损线 {pos['stop_loss_price']:.3f} ｜ 安全垫比例"
            else:
                s_sub = f"防守止损线 {pos['stop_loss_price']:.3f} ｜ 缓冲 {pos['dist_stop_yuan']:+.1f} 元"
            buf_bar = max(0.0, min(100.0, (s_pct + 5.0) / 15.0 * 100.0))
            st.markdown(
                render_bento_stat("止损安全垫", s_val, s_sub, s_cls, bar_pct=buf_bar, bar_color="#30D158"),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                render_bento_stat("止损安全垫", "未设止损", "当前防守止损价为 0（不触发硬止损）", "c-muted"),
                unsafe_allow_html=True,
            )

    with b4:
        hist = result["history"]
        p3y = hist.get("p3y", 50.0)
        p1y = hist.get("p1y", 50.0)
        p5y = hist.get("p5y", 50.0)
        p_cls = "c-up" if p3y <= 25 else ("c-dn" if p3y >= 75 else "c-blue")
        st.markdown(
            render_bento_stat(
                "历史价格分位 (3Y)",
                f"{p3y:.1f}%",
                f"近1年 {p1y:.1f}% ｜ 近5年 {p5y:.1f}%（越低越具安全垫）",
                p_cls,
                bar_pct=p3y,
                bar_color="#2997FF",
            ),
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # 3. Interactive K-Line Chart
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="sec-head">'
        '<div class="sec-title">价格走势与技术结构</div>'
        '<div class="sec-caption">前复权日线 · 均线 · 自动支撑压力 · 持仓风控线 · 成交量 · MACD</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    c_r, c_t1, c_t2, c_t3, c_t4 = st.columns([2.6, 1.15, 1.15, 1.25, 1.15])
    with c_r:
        range_label = st.radio(
            "周期",
            ["60D", "120D", "250D", "ALL"],
            index=1,
            horizontal=True,
            label_visibility="collapsed",
        )
    with c_t1:
        show_ma = st.checkbox("均线系统", value=True)
    with c_t2:
        show_sr = st.checkbox("支撑 / 压力", value=True)
    with c_t3:
        show_pos = st.checkbox("持仓 / 目标线", value=not privacy_mode)
    with c_t4:
        show_signals = st.checkbox("信号标注", value=True)

    fig = build_kline_figure(
        df=df_ind,
        chart_events=result["chart_events"],
        sr=result["sr"],
        config=config,
        range_key=range_label,
        show_ma=show_ma,
        show_sr=show_sr,
        show_pos=show_pos,
        show_signals=show_signals,
    )
    st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.markdown("</div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # 4. Six-Dimension Signal Bento Grid
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="sec-head">'
        '<div class="sec-title">六维信号拆解</div>'
        '<div class="sec-caption">全确定性本地计算 · 红多 / 琥珀中性 / 绿警</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    sigs = result["signals"]
    g1 = st.columns(3, gap="medium")
    for col, sig in zip(g1, sigs[:3]):
        with col:
            st.markdown(render_signal_bento(sig), unsafe_allow_html=True)
    g2 = st.columns(3, gap="medium")
    for col, sig in zip(g2, sigs[3:6]):
        with col:
            st.markdown(render_signal_bento(sig), unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # 5. Deep Panels: Weight Resonance & Historical Regime Stats
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="sec-head">'
        '<div class="sec-title">权重共振与历史规律</div>'
        '<div class="sec-caption">6 大核心权重实时联动 · 近 5 年真实 K 线统计</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    d_left, d_right = st.columns([1.05, 1.0], gap="medium")

    with d_left:
        rows_html = []
        max_abs = max([abs(float(w.get("pct_chg", 0))) for w in weight_quotes] + [2.0])
        for w in weight_quotes:
            wp = float(w.get("price", 0))
            wpct = float(w.get("pct_chg", 0))
            wamt = float(w.get("amount", 0)) / 1e8
            bar_w = min(100.0, abs(wpct) / max_abs * 100.0)
            if wpct > 0:
                pill_cls, bar_col = "delta-up", "#FF453A"
            elif wpct < 0:
                pill_cls, bar_col = "delta-dn", "#30D158"
            else:
                pill_cls, bar_col = "delta-flat", "#86868B"
            rows_html.append(
                f'<div class="stock-row">'
                f'<div><div class="stk-name">{html.escape(str(w["name"]))}</div>'
                f'<div class="stk-code tabular">{html.escape(str(w["code"]))}</div></div>'
                f'<div class="tabular"><div class="stk-price">{wp:.2f}</div>'
                f'<div class="stk-amt">{wamt:.1f} 亿</div></div>'
                f'<div class="bar-wrap"><div class="mini-fill" style="width:{bar_w:.1f}%;background:{bar_col};"></div></div>'
                f'<div style="text-align:right;"><span class="stk-pill tabular {pill_cls}">{wpct:+.2f}%</span></div>'
                f'</div>'
            )
        st.markdown('<div class="stocks-box">' + "".join(rows_html) + "</div>", unsafe_allow_html=True)

    with d_right:
        hist = result["history"]
        if hist:
            r_st = hist["regime_stats"]
            m_st = hist["seasonal_stats"]
            st.markdown(
                f'<div class="bento-card" style="margin-bottom:12px;">'
                f'<div class="bento-label">当前匹配历史形态</div>'
                f'<div style="font-size:1.02rem;font-weight:600;color:#F5F5F7;margin-bottom:4px;">{html.escape(hist["regime_name"])}</div>'
                f'<div class="bento-sub tabular">历史独立样本 n={hist["regime_samples"]} ｜ 近 5 年 {hist["cur_month"]} 月样本 n={hist["seasonal_samples"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            stat_df = pd.DataFrame(
                [
                    {
                        "观察窗口": f"后 {h} 日",
                        "同类胜率": f"{r_st[h]['win_rate']:.1f}%",
                        "同类均涨": f"{r_st[h]['avg_ret']:+.2f}%",
                        f"近5年{hist['cur_month']}月胜率": f"{m_st[h]['win_rate']:.1f}%",
                        f"近5年{hist['cur_month']}月均涨": f"{m_st[h]['avg_ret']:+.2f}%",
                    }
                    for h in (5, 10, 20)
                ]
            )
            st.dataframe(stat_df, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # 6. Composite Verdict & Copyable Daily Brief
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="sec-head">'
        '<div class="sec-title">综合研判与每日复盘简报</div>'
        '<div class="sec-caption">权重归因 · 右上角一键复制 Markdown</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    v_l, v_r = st.columns([0.95, 1.35], gap="medium")

    with v_l:
        st.markdown(
            f'<div class="bento-card" style="margin-bottom:12px;">'
            f'<div class="bento-label">操作倾向建议</div>'
            f'<div style="font-size:1.2rem;font-weight:600;color:{sc_hex};margin-bottom:8px;">{html.escape(result["action_label"])}</div>'
            f'<div style="font-size:0.86rem;color:#C7C7CC;line-height:1.6;">{html.escape(result["action_desc"])}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        contrib_df = pd.DataFrame(
            [
                {
                    "维度": s["title"].split(". ", 1)[-1],
                    "权重": f"{int(s['weight'] * 100)}%",
                    "得分": f"{s['score']:.0f}",
                    "加权贡献": f"{s['score'] * s['weight']:.1f}",
                }
                for s in sigs
            ]
        )
        st.dataframe(contrib_df, width="stretch", hide_index=True)

    with v_r:
        brief_text = result["brief_md"]
        if privacy_mode:
            # Redact share count and yuan PnL in privacy mode
            brief_lines = [
                ln for ln in brief_text.splitlines() if not ln.startswith("- **持仓盈亏**")
            ]
            brief_text = "\n".join(brief_lines)
        st.code(brief_text, language="markdown")
        st.download_button(
            label="下载今日复盘简报 (.md)",
            data=brief_text.encode("utf-8"),
            file_name=f"159915_brief_{datetime.now().strftime('%Y-%m-%d')}.md",
            mime="text/markdown",
            width="stretch",
        )


if __name__ == "__main__":
    main()
