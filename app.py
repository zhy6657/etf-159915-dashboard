"""Streamlit Community Cloud entry point hosting the TradingView/Linear SPA UI.

Renders `static/index.html` full-bleed inside Streamlit Cloud while reusing
`data_fetcher.py` and `signals.py` with 2-minute shared caching and
per-visitor browser localStorage isolation for position/risk parameters.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from data_fetcher import (
    DB_PATH,
    load_config,
    sync_market_data,
)
from signals import evaluate_all_signals

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"

st.set_page_config(
    page_title="159915 · 创业板ETF 量化终端",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _clean_num(val: Any, digits: int | None = None) -> float | None:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits) if digits is not None else f
    except (TypeError, ValueError):
        return None


def _serialize_history(history: dict[str, Any]) -> dict[str, Any]:
    if not history:
        return {}
    out = dict(history)
    for key in ("regime_stats", "seasonal_stats"):
        raw = history.get(key) or {}
        out[key] = {str(k): v for k, v in raw.items()}
    return out


def _build_dashboard_payload(
    force_full: bool = False,
    force_refresh: bool = False,
) -> dict[str, Any]:
    config = load_config()
    market = sync_market_data(force_full=force_full, force_refresh=force_refresh)

    kline_df = market["kline_df"]
    etf_quote = market["etf_quote"]
    weight_quotes = market["weight_quotes"]
    meta = market["meta"]
    warnings = market["warnings"]

    result = evaluate_all_signals(kline_df, etf_quote, weight_quotes, config)
    df_ind = result["df"]

    if df_ind.empty:
        return {
            "empty": True,
            "warnings": warnings,
            "config": config,
            "cache_info": {
                "db_name": DB_PATH.name,
                "kline_count": 0,
                "date_start": "-",
                "date_end": "-",
                "last_quote_sync": meta.get("last_quote_sync", "-"),
                "last_kline_sync": meta.get("last_kline_sync", "-"),
                "config_updated_at": config.get("updated_at", "-"),
                "source_mode": market["source_mode"],
            },
        }

    latest_row = df_ind.iloc[-1]
    prev_close = (
        float(etf_quote["prev_close"])
        if (etf_quote and etf_quote.get("prev_close", 0) > 0)
        else (float(df_ind["close"].iloc[-2]) if len(df_ind) >= 2 else float(latest_row["open"]))
    )
    price = (
        float(etf_quote["price"])
        if (etf_quote and etf_quote.get("price", 0) > 0)
        else float(latest_row["close"])
    )
    pct_chg = float(etf_quote["pct_chg"]) if etf_quote else float(latest_row["pct_chg"])
    chg_val = float(etf_quote["chg"]) if etf_quote else round(price - prev_close, 4)
    amount_yi = (
        float(etf_quote["amount"]) / 1e8
        if (etf_quote and etf_quote.get("amount", 0) > 0)
        else float(latest_row["amount"]) / 1e8
    )
    turnover = float(etf_quote.get("turnover", 0.0)) if etf_quote else 0.0
    quote_time = str(etf_quote["quote_time"]) if etf_quote else str(latest_row["date"])

    kline_records: list[dict[str, Any]] = []
    for row in df_ind.itertuples(index=False):
        kline_records.append(
            {
                "time": str(row.date),
                "open": _clean_num(row.open, 4),
                "high": _clean_num(row.high, 4),
                "low": _clean_num(row.low, 4),
                "close": _clean_num(row.close, 4),
                "volume": _clean_num(row.volume / 1e4, 2),
                "amount_yi": _clean_num(row.amount / 1e8, 2),
                "pct_chg": _clean_num(row.pct_chg, 2),
                "ma5": _clean_num(row.MA5, 4),
                "ma10": _clean_num(row.MA10, 4),
                "ma20": _clean_num(row.MA20, 4),
                "ma60": _clean_num(row.MA60, 4),
                "vol_ma5": _clean_num(row.VOL_MA5 / 1e4, 2),
                "dif": _clean_num(row.DIF, 4),
                "dea": _clean_num(row.DEA, 4),
                "hist": _clean_num(row.MACD_HIST, 4),
            }
        )

    events_df = result["chart_events"]
    chart_events: list[dict[str, Any]] = []
    if events_df is not None and not events_df.empty:
        for ev in events_df.itertuples(index=False):
            chart_events.append(
                {
                    "time": str(ev.date),
                    "price": _clean_num(ev.price, 4),
                    "kind": str(ev.kind),
                    "label": str(ev.label),
                }
            )

    weights_clean: list[dict[str, Any]] = []
    for w in weight_quotes:
        weights_clean.append(
            {
                "symbol": str(w.get("symbol", "")),
                "code": str(w.get("code", "")),
                "name": str(w.get("name", "")),
                "price": _clean_num(w.get("price", 0.0), 2) or 0.0,
                "pct_chg": _clean_num(w.get("pct_chg", 0.0), 2) or 0.0,
                "chg": _clean_num(w.get("chg", 0.0), 3) or 0.0,
                "amount_yi": _clean_num((w.get("amount", 0.0) or 0.0) / 1e8, 2) or 0.0,
            }
        )

    return {
        "empty": False,
        "header": {
            "code": str(config.get("code", "159915")),
            "name": str(config.get("name", "创业板ETF易方达")),
            "price": _clean_num(price, 3),
            "prev_close": _clean_num(prev_close, 3),
            "open": _clean_num(etf_quote["open"] if etf_quote else latest_row["open"], 3),
            "high": _clean_num(etf_quote["high"] if etf_quote else latest_row["high"], 3),
            "low": _clean_num(etf_quote["low"] if etf_quote else latest_row["low"], 3),
            "chg": _clean_num(chg_val, 3),
            "pct_chg": _clean_num(pct_chg, 2),
            "amount_yi": _clean_num(amount_yi, 2),
            "turnover": _clean_num(turnover, 2),
            "effective_vol_ratio": _clean_num(result["effective_vol_ratio"], 2),
            "vol_ratio_note": str(result.get("vol_ratio_note", "量比")),
            "quote_time": quote_time,
            "source_mode": str(market["source_mode"]),
            "synced_rows": int(market["synced_rows"]),
        },
        "config": config,
        "cache_info": {
            "db_name": DB_PATH.name,
            "kline_count": int(len(df_ind)),
            "date_start": str(df_ind["date"].iloc[0]),
            "date_end": str(df_ind["date"].iloc[-1]),
            "last_quote_sync": str(meta.get("last_quote_sync", "-")),
            "last_kline_sync": str(meta.get("last_kline_sync", "-")),
            "config_updated_at": str(config.get("updated_at", "-")),
            "source_mode": str(market["source_mode"]),
        },
        "warnings": warnings,
        "position": result["position"],
        "composite": {
            "score": _clean_num(result["composite_score"], 1),
            "action_label": str(result["action_label"]),
            "action_desc": str(result["action_desc"]),
        },
        "sr": result["sr"],
        "signals": result["signals"],
        "history": _serialize_history(result["history"]),
        "weights": weights_clean,
        "kline": kline_records,
        "chart_events": chart_events,
        "brief_md": str(result["brief_md"]),
    }


@st.cache_data(ttl=120, show_spinner=False)
def _cached_payload(nonce: str = "") -> dict[str, Any]:
    _ = nonce
    return _build_dashboard_payload(force_full=False, force_refresh=False)


def _inject_cloud_bridge(raw_html: str, payload: dict[str, Any], refresh_toast: str = "") -> str:
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    safe_toast = json.dumps(refresh_toast, ensure_ascii=False).replace("</", "<\\/")
    today_str = datetime.now().strftime("%Y-%m-%d")

    bridge_script = f"""
<script>
(function() {{
  const CLOUD_DATA = {safe_json};
  const REFRESH_TOAST = {safe_toast};
  const LS_KEY = 'etf159915_cloud_user_cfg_v1';

  function roundN(v, n) {{
    const p = Math.pow(10, n);
    return Math.round(v * p) / p;
  }}

  function recomputePosition(baseData, cfg) {{
    const d = JSON.parse(JSON.stringify(baseData));
    if (d.empty || !d.header) return d;
    const price = Number(d.header.price || 0);
    const cost = Number(cfg.cost_price || 0);
    const shares = Math.max(0, parseInt(cfg.shares || 0, 10));
    const target = Number(cfg.target_price || 0);
    const stop = Number(cfg.stop_loss_price || 0);
    const minFee = Number(cfg.min_commission ?? 5.0);
    const rate = Number(cfg.commission_rate ?? 0.00025);

    const principal = cost * shares;
    const marketVal = price * shares;
    const pnlYuan = marketVal - principal;
    const pnlPct = cost > 0 ? ((price / cost - 1) * 100) : 0;
    const sellFee = shares > 0 ? Math.max(minFee, marketVal * rate) : 0;
    const breakeven = shares > 0 ? (principal + sellFee) / shares : cost;
    const distTargetPct = (target > 0 && price > 0) ? roundN((target / price - 1) * 100, 2) : null;
    const distStopPct = (stop > 0 && price > 0) ? roundN((price / stop - 1) * 100, 2) : null;
    const distStopYuan = (stop > 0 && shares > 0) ? roundN((price - stop) * shares, 2) : null;

    d.config = Object.assign({{}}, d.config || {{}}, {{
      cost_price: roundN(cost, 4),
      shares: shares,
      target_price: roundN(target, 4),
      stop_loss_price: roundN(stop, 4),
      updated_at: cfg.updated_at || (d.config && d.config.updated_at) || '-'
    }});
    d.position = {{
      cost_price: roundN(cost, 4),
      shares: shares,
      principal: roundN(principal, 2),
      market_value: roundN(marketVal, 2),
      pnl_yuan: roundN(pnlYuan, 2),
      pnl_pct: roundN(pnlPct, 2),
      breakeven: roundN(breakeven, 4),
      target_price: roundN(target, 4),
      dist_target_pct: distTargetPct,
      stop_loss_price: roundN(stop, 4),
      dist_stop_pct: distStopPct,
      dist_stop_yuan: distStopYuan,
    }};

    if (typeof d.brief_md === 'string') {{
      const sgn = (v) => (v >= 0 ? '+' : '') + v.toFixed(2);
      const tStr = distTargetPct !== null ? `距止盈 \\`${{target.toFixed(3)}}\\` 差 \\`${{sgn(distTargetPct)}}%\\`` : '未设止盈目标';
      const sStr = distStopPct !== null ? `距止损 \\`${{stop.toFixed(3)}}\\` 安全垫 \\`${{sgn(distStopPct)}}%\\`` : '未设硬止损';
      d.brief_md = d.brief_md
        .replace(/^- \\*\\*持仓盈亏\\*\\*.*$/m, `- **持仓盈亏**：\\`${{shares}}\\` 份 @ 成本 \\`${{cost.toFixed(4)}}\\`｜浮盈亏 **\\`${{sgn(pnlYuan)}}\\` 元（\\`${{sgn(pnlPct)}}%\\`）**｜含佣保本 \\`${{breakeven.toFixed(4)}}\\``)
        .replace(/^- \\*\\*风控距离\\*\\*.*$/m, `- **风控距离**：${{tStr}}｜${{sStr}}`);
    }}
    return d;
  }}

  function getActiveData() {{
    try {{
      const saved = localStorage.getItem(LS_KEY);
      if (saved) {{
        return recomputePosition(CLOUD_DATA, JSON.parse(saved));
      }}
    }} catch (_) {{}}
    return CLOUD_DATA;
  }}

  function jsonResp(obj) {{
    return Promise.resolve(new Response(JSON.stringify(obj), {{
      status: 200,
      headers: {{ 'Content-Type': 'application/json' }}
    }}));
  }}

  const origFetch = window.fetch.bind(window);
  window.fetch = function(input, init) {{
    const url = typeof input === 'string' ? input : (input && input.url) || '';
    if (url.startsWith('/api/dashboard')) {{
      return jsonResp(getActiveData());
    }}
    if (url.startsWith('/api/config')) {{
      try {{
        const body = JSON.parse((init && init.body) || '{{}}');
        body.updated_at = new Date().toLocaleString('zh-CN', {{ hour12: false }}) + ' (本机浏览器)';
        localStorage.setItem(LS_KEY, JSON.stringify(body));
        return jsonResp(recomputePosition(CLOUD_DATA, body));
      }} catch (e) {{
        return Promise.reject(e);
      }}
    }}
    if (url.startsWith('/api/refresh') || url.startsWith('/api/refetch-5y')) {{
      const act = url.includes('refetch') ? 'refetch5y' : 'refresh';
      try {{
        const topUrl = new URL(window.top.location.href);
        topUrl.searchParams.set('action', act);
        topUrl.searchParams.set('t', String(Date.now()));
        window.top.location.href = topUrl.toString();
      }} catch (_) {{
        window.location.reload();
      }}
      return jsonResp(getActiveData());
    }}
    return origFetch(input, init);
  }};

  window.addEventListener('DOMContentLoaded', () => {{
    // Intercept Download .md button to download client-side Blob cleanly
    const dlBtn = document.getElementById('btn-download-md');
    if (dlBtn) {{
      dlBtn.addEventListener('click', (e) => {{
        e.preventDefault();
        e.stopImmediatePropagation();
        const cur = getActiveData();
        let brief = cur.brief_md || '暂无数据';
        const isPriv = localStorage.getItem('etf159915_privacy') === '1';
        if (isPriv) {{
          brief = brief.split('\\n').filter((ln) => !ln.startsWith('- **持仓盈亏**')).join('\\n');
        }}
        const blob = new Blob([brief], {{ type: 'text/markdown;charset=utf-8' }});
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = '159915_brief_{today_str}.md';
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      }}, true);
    }}

    if (REFRESH_TOAST) {{
      setTimeout(() => {{
        const t = document.getElementById('toast');
        if (t) {{
          t.textContent = REFRESH_TOAST;
          t.style.borderColor = '#089981';
          t.classList.add('show');
          setTimeout(() => t.classList.remove('show'), 2600);
        }}
      }}, 450);
    }}
  }});
}})();
</script>
"""
    if "</head>" in raw_html:
        return raw_html.replace("</head>", bridge_script + "\n</head>", 1)
    return bridge_script + raw_html


def main() -> None:
    # Full-bleed iframe layout so the SPA occupies 100% of the browser viewport cleanly
    st.markdown(
        """
        <style>
            #MainMenu, footer, header[data-testid="stHeader"],
            div[data-testid="stToolbar"], div[data-testid="stDecoration"],
            section[data-testid="stSidebar"] { display: none !important; }
            .stApp, .main, .block-container {
                margin: 0 !important;
                padding: 0 !important;
                max-width: 100% !important;
                background: #0B0E14 !important;
                overflow: hidden !important;
            }
            iframe[title="streamlit_components_v1.html_v1"],
            iframe {
                position: fixed !important;
                top: 0 !important;
                left: 0 !important;
                width: 100vw !important;
                height: 100vh !important;
                border: none !important;
                z-index: 9999 !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if not STATIC_INDEX.exists():
        st.error("Missing static/index.html")
        return

    qp = st.query_params
    action = str(qp.get("action", "")).strip().lower()
    req_t = str(qp.get("t", "")).strip()
    refresh_toast = ""

    if action in ("refresh", "refetch5y") and req_t and st.session_state.get("_last_t") != req_t:
        st.session_state["_last_t"] = req_t
        _cached_payload.clear()
        payload = _build_dashboard_payload(
            force_full=(action == "refetch5y"),
            force_refresh=True,
        )
        refresh_toast = (
            "已重拉近 5 年 K 线并更新" if action == "refetch5y" else "已同步最新实时快照与增量 K 线"
        )
    else:
        payload = _cached_payload()

    raw_html = STATIC_INDEX.read_text(encoding="utf-8")
    rendered_html = _inject_cloud_bridge(raw_html, payload, refresh_toast=refresh_toast)
    components.html(rendered_html, height=1080, scrolling=True)


if __name__ == "__main__":
    main()
