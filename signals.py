"""Deterministic multi-dimensional signal engine for 159915 Dashboard.

Computes technical indicators (MA, MACD, KDJ, RSI, Volume Ratio),
auto support/resistance & volume profile, chart event markers,
historical percentile & seasonal/regime forward return stats,
weight-stock resonance, composite score (0-100), and Markdown brief.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from data_fetcher import market_elapsed_ratio


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(val)))


def _status_from_score(score: float) -> tuple[str, str]:
    if score >= 65:
        return "bull", "🟢"
    if score >= 40:
        return "neutral", "🟡"
    return "bear", "🔴"


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add MA, Volume MA, MACD(12,26,9), KDJ(9,3,3), RSI(14), and ATR(14) columns."""
    if df.empty:
        return df.copy()

    out = df.copy().sort_values("date").reset_index(drop=True)
    for col in ("open", "close", "high", "low", "volume", "amount"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    out["pct_chg"] = out["close"].pct_change().fillna(0.0) * 100.0
    if "pct_chg" in df.columns and len(df) > 0:
        # Preserve exact snapshot pct_chg on the latest bar when present
        last_orig = pd.to_numeric(df["pct_chg"].iloc[-1], errors="coerce")
        if pd.notna(last_orig) and last_orig != 0:
            out.loc[out.index[-1], "pct_chg"] = float(last_orig)

    # Moving averages
    for n in (5, 10, 20, 60):
        out[f"MA{n}"] = out["close"].rolling(n, min_periods=1).mean()

    # Volume averages (using previous N days for fair ratio)
    out["VOL_MA5"] = out["volume"].rolling(5, min_periods=1).mean()
    out["VOL_MA20"] = out["volume"].rolling(20, min_periods=1).mean()
    prev_vol_ma5 = out["volume"].shift(1).rolling(5, min_periods=1).mean()
    out["VOL_RATIO_HIST"] = np.where(prev_vol_ma5 > 0, out["volume"] / prev_vol_ma5, 1.0)

    # MACD (12, 26, 9)
    ema12 = out["close"].ewm(span=12, adjust=False).mean()
    ema26 = out["close"].ewm(span=26, adjust=False).mean()
    out["DIF"] = ema12 - ema26
    out["DEA"] = out["DIF"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = (out["DIF"] - out["DEA"]) * 2.0

    # KDJ (9, 3, 3) - Chinese standard recursive smoothing
    low_9 = out["low"].rolling(9, min_periods=1).min()
    high_9 = out["high"].rolling(9, min_periods=1).max()
    denom = (high_9 - low_9).replace(0, np.nan)
    rsv = ((out["close"] - low_9) / denom * 100.0).fillna(50.0).clip(0.0, 100.0)

    k_vals = np.empty(len(out), dtype=float)
    d_vals = np.empty(len(out), dtype=float)
    k_prev, d_prev = 50.0, 50.0
    for i, r in enumerate(rsv.to_numpy()):
        k_cur = (2.0 / 3.0) * k_prev + (1.0 / 3.0) * r
        d_cur = (2.0 / 3.0) * d_prev + (1.0 / 3.0) * k_cur
        k_vals[i] = k_cur
        d_vals[i] = d_cur
        k_prev, d_prev = k_cur, d_cur

    out["K"] = k_vals
    out["D"] = d_vals
    out["J"] = 3.0 * out["K"] - 2.0 * out["D"]

    # RSI (14) - Wilder smoothing
    delta = out["close"].diff().fillna(0.0)
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["RSI14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # ATR (14)
    prev_close = out["close"].shift(1).fillna(out["open"])
    tr = pd.concat(
        [
            (out["high"] - out["low"]).abs(),
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = tr.rolling(14, min_periods=1).mean()

    return out


def compute_support_resistance(df: pd.DataFrame) -> dict[str, Any]:
    """Identify nearby support/resistance via 20d/60d extrema + 60d volume profile."""
    if df.empty:
        return {
            "support": 0.0,
            "resistance": 0.0,
            "support_2": 0.0,
            "resistance_2": 0.0,
            "dense_zone": "-",
            "high_20": 0.0,
            "low_20": 0.0,
            "high_60": 0.0,
            "low_60": 0.0,
        }

    price = float(df["close"].iloc[-1])
    w20 = df.tail(20)
    w60 = df.tail(60)

    high_20 = float(w20["high"].max())
    low_20 = float(w20["low"].min())
    high_60 = float(w60["high"].max())
    low_60 = float(w60["low"].min())

    # 60d volume profile (0.05 step)
    step = 0.05
    buckets: dict[float, float] = {}
    for _, row in w60.iterrows():
        mid = (float(row["open"]) + float(row["close"]) + float(row["high"]) + float(row["low"])) / 4.0
        b = round(np.floor(mid / step) * step, 2)
        amt = float(row["amount"]) if float(row["amount"]) > 0 else float(row["volume"]) * 100.0 * mid
        buckets[b] = buckets.get(b, 0.0) + amt

    sorted_buckets = sorted(buckets.items(), key=lambda x: x[1], reverse=True)
    dense_zone = "-"
    overhead_peaks: list[float] = []
    underneath_peaks: list[float] = []
    for low_edge, amt in sorted_buckets[:8]:
        mid_edge = round(low_edge + step / 2.0, 3)
        if dense_zone == "-":
            dense_zone = f"{low_edge:.2f}-{low_edge + step:.2f}"
        if mid_edge > price * 1.005:
            overhead_peaks.append(round(low_edge, 3))
        elif mid_edge < price * 0.995:
            underneath_peaks.append(round(low_edge + step, 3))

    # Recent 5-day pivot low/high as immediate tactical levels
    low_5 = float(df.tail(5)["low"].min())
    high_5 = float(df.tail(5)["high"].max())
    ma20 = float(df["MA20"].iloc[-1])
    ma60 = float(df["MA60"].iloc[-1])

    sup_candidates = sorted(
        {
            round(v, 3)
            for v in [low_5, low_20, low_60, ma20, ma60, *underneath_peaks[:2]]
            if 0 < v < price * 0.998
        },
        reverse=True,
    )
    res_candidates = sorted(
        {
            round(v, 3)
            for v in [high_5, high_20, high_60, ma20, ma60, *overhead_peaks[:2]]
            if v > price * 1.002
        }
    )

    atr = float(df["ATR14"].iloc[-1]) if "ATR14" in df.columns else price * 0.03
    support = sup_candidates[0] if sup_candidates else round(max(0.01, price - atr), 3)
    support_2 = sup_candidates[1] if len(sup_candidates) > 1 else round(max(0.01, low_60), 3)
    resistance = res_candidates[0] if res_candidates else round(price + atr, 3)
    resistance_2 = res_candidates[1] if len(res_candidates) > 1 else round(max(high_20, price + 1.8 * atr), 3)

    # Overhead trapped ratio in 60d
    total_amt = sum(buckets.values()) or 1.0
    overhead_amt = sum(amt for edge, amt in buckets.items() if (edge + step / 2.0) > price)
    overhead_pct = overhead_amt / total_amt * 100.0

    return {
        "support": support,
        "support_2": support_2,
        "resistance": resistance,
        "resistance_2": resistance_2,
        "dense_zone": dense_zone,
        "overhead_trapped_pct": round(overhead_pct, 1),
        "high_20": round(high_20, 3),
        "low_20": round(low_20, 3),
        "high_60": round(high_60, 3),
        "low_60": round(low_60, 3),
    }


def detect_chart_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Detect key K-line events: MA5/MA20 golden/death cross, volume breakout, MACD bullish divergence."""
    events: list[dict[str, Any]] = []
    if len(df) < 30:
        return pd.DataFrame(columns=["date", "price", "kind", "label", "color", "symbol"])

    last_by_kind: dict[str, int] = {}

    def _can_emit(kind: str, idx: int, cooldown: int = 5) -> bool:
        prev_idx = last_by_kind.get(kind, -999)
        if idx - prev_idx >= cooldown:
            last_by_kind[kind] = idx
            return True
        return False

    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    ma5 = df["MA5"].to_numpy()
    ma20 = df["MA20"].to_numpy()
    dif = df["DIF"].to_numpy()
    pct = df["pct_chg"].to_numpy()
    v_ratio = df["VOL_RATIO_HIST"].to_numpy()
    dates = df["date"].to_numpy()

    for i in range(25, len(df)):
        # 1. MA5 / MA20 Golden Cross
        if ma5[i - 1] <= ma20[i - 1] and ma5[i] > ma20[i] and _can_emit("gold_cross", i, 6):
            events.append(
                {
                    "date": dates[i],
                    "price": lows[i] * 0.985,
                    "kind": "gold_cross",
                    "label": "均线金叉",
                    "color": "#FF4B4B",
                    "symbol": "triangle-up",
                }
            )
        # 2. MA5 / MA20 Death Cross
        elif ma5[i - 1] >= ma20[i - 1] and ma5[i] < ma20[i] and _can_emit("death_cross", i, 6):
            events.append(
                {
                    "date": dates[i],
                    "price": highs[i] * 1.015,
                    "kind": "death_cross",
                    "label": "均线死叉",
                    "color": "#00C853",
                    "symbol": "triangle-down",
                }
            )

        # 3. Volume Breakout (strong bullish candle with >=1.5x vol crossing MA20 or 15d high)
        prev_15_high = float(np.max(closes[max(0, i - 15) : i]))
        if (
            pct[i] >= 2.2
            and v_ratio[i] >= 1.5
            and (closes[i] > prev_15_high or (closes[i - 1] <= ma20[i - 1] and closes[i] > ma20[i]))
            and _can_emit("breakout", i, 8)
        ):
            events.append(
                {
                    "date": dates[i],
                    "price": lows[i] * 0.972,
                    "kind": "breakout",
                    "label": "放量突破",
                    "color": "#F59E0B",
                    "symbol": "star",
                }
            )

        # 4. MACD Bullish Divergence (new 15d price low while DIF higher than previous trough and turning up)
        if i >= 30:
            win_low = lows[i - 18 : i - 3]
            if len(win_low) > 0:
                prev_trough_rel = int(np.argmin(win_low))
                prev_trough_idx = i - 18 + prev_trough_rel
                if (
                    lows[i] < lows[prev_trough_idx] * 0.995
                    and dif[i] > dif[prev_trough_idx] + 0.005
                    and dif[i] < 0
                    and closes[i] >= closes[i - 1] * 0.995
                    and _can_emit("bull_div", i, 12)
                ):
                    events.append(
                        {
                            "date": dates[i],
                            "price": lows[i] * 0.968,
                            "kind": "bull_div",
                            "label": "底背离",
                            "color": "#38BDF8",
                            "symbol": "diamond",
                        }
                    )

    return pd.DataFrame(events)


def _forward_return_stats(df: pd.DataFrame, indices: list[int]) -> dict[int, dict[str, float]]:
    """Compute forward 5/10/20 trading day win rate and average return for matched indices."""
    closes = df["close"].to_numpy()
    n = len(closes)
    result: dict[int, dict[str, float]] = {}
    for horizon in (5, 10, 20):
        rets: list[float] = []
        for idx in indices:
            if idx + horizon < n and closes[idx] > 0:
                rets.append((closes[idx + horizon] / closes[idx] - 1.0) * 100.0)
        if rets:
            arr = np.array(rets, dtype=float)
            result[horizon] = {
                "count": int(len(arr)),
                "win_rate": round(float(np.mean(arr > 0) * 100.0), 1),
                "avg_ret": round(float(np.mean(arr)), 2),
                "med_ret": round(float(np.median(arr)), 2),
            }
        else:
            result[horizon] = {"count": 0, "win_rate": 0.0, "avg_ret": 0.0, "med_ret": 0.0}
    return result


def _compute_history_规律(df: pd.DataFrame) -> dict[str, Any]:
    """Compute 1Y/3Y/5Y price percentiles, regime-matched forward stats, and 5Y same-month stats."""
    price = float(df["close"].iloc[-1])

    def _pct_rank(window: int) -> float:
        sub = df["close"].tail(window)
        if sub.empty:
            return 50.0
        return round(float((sub <= price).mean() * 100.0), 1)

    p1y = _pct_rank(250)
    p3y = _pct_rank(750)
    p5y = _pct_rank(1250)

    # Identify current regime and match non-overlapping historical events (min 15 trading days apart)
    latest = df.iloc[-1]
    bias60 = (price / float(latest["MA60"]) - 1.0) * 100.0 if float(latest["MA60"]) > 0 else 0.0
    bias20 = (price / float(latest["MA20"]) - 1.0) * 100.0 if float(latest["MA20"]) > 0 else 0.0
    rsi14 = float(latest["RSI14"])

    hist_end = max(0, len(df) - 21)
    hist_df = df.iloc[:hist_end]

    if bias60 <= -8.0 and rsi14 < 48.0:
        regime_name = "深跌弱势回撤(MA60下方>=8% & RSI<48)"
        mask = ((hist_df["close"] / hist_df["MA60"] - 1.0) * 100.0 <= -8.0) & (hist_df["RSI14"] < 48.0)
    elif bias20 < 0 and bias60 < 0:
        regime_name = "均线下方回撤(价处MA20与MA60下方)"
        mask = (hist_df["close"] < hist_df["MA20"]) & (hist_df["close"] < hist_df["MA60"])
    elif bias20 >= 3.0 and float(latest["VOL_RATIO_HIST"]) >= 1.3:
        regime_name = "放量偏强突破(MA20上方>=3% & 放量)"
        mask = ((hist_df["close"] / hist_df["MA20"] - 1.0) * 100.0 >= 3.0) & (hist_df["VOL_RATIO_HIST"] >= 1.3)
    else:
        regime_name = "均线多头/震荡区间"
        mask = (hist_df["close"] >= hist_df["MA20"] * 0.98) & (hist_df["close"] <= hist_df["MA20"] * 1.05)

    raw_idx = [int(i) for i in hist_df.index[mask].tolist() if i >= 60]
    dedup_idx: list[int] = []
    for idx in raw_idx:
        if not dedup_idx or idx - dedup_idx[-1] >= 15:
            dedup_idx.append(idx)

    # Fallback if too few samples
    if len(dedup_idx) < 5 and len(hist_df) > 60:
        fallback_mask = (hist_df["close"] < hist_df["MA20"]) if bias20 < 0 else (hist_df["close"] >= hist_df["MA20"])
        raw_idx = [int(i) for i in hist_df.index[fallback_mask].tolist() if i >= 60]
        dedup_idx = []
        for idx in raw_idx:
            if not dedup_idx or idx - dedup_idx[-1] >= 15:
                dedup_idx.append(idx)

    regime_stats = _forward_return_stats(df, dedup_idx)

    # Same-month seasonal stats over past ~5 years (excluding current month/year)
    cur_dt = datetime.strptime(str(latest["date"]), "%Y-%m-%d")
    cur_month = cur_dt.month
    cur_year = cur_dt.year
    same_month_idx: list[int] = []
    seen_years: set[int] = set()
    for i in range(max(0, len(df) - 1350), hist_end):
        d_str = str(df["date"].iloc[i])
        y, m = int(d_str[:4]), int(d_str[5:7])
        if m == cur_month and y < cur_year and y >= cur_year - 5:
            # Sample first trading day of each past same month + mid-month point for clean seasonal view
            day = int(d_str[8:10])
            if (y not in seen_years) or (day >= cur_dt.day and (not same_month_idx or i - same_month_idx[-1] >= 10)):
                same_month_idx.append(i)
                seen_years.add(y)

    seasonal_stats = _forward_return_stats(df, same_month_idx)

    return {
        "p1y": p1y,
        "p3y": p3y,
        "p5y": p5y,
        "regime_name": regime_name,
        "regime_samples": len(dedup_idx),
        "regime_stats": regime_stats,
        "cur_month": cur_month,
        "seasonal_samples": len(same_month_idx),
        "seasonal_stats": seasonal_stats,
    }


def compute_position_metrics(
    latest_price: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Calculate floating PnL, breakeven, distance to target, and buffer to stop loss."""
    cost = float(config.get("cost_price", 0.0))
    shares = int(config.get("shares", 0))
    target = float(config.get("target_price", 0.0))
    stop = float(config.get("stop_loss_price", 0.0))
    min_fee = float(config.get("min_commission", 5.0))
    rate = float(config.get("commission_rate", 0.00025))

    principal = cost * shares
    market_val = latest_price * shares
    pnl_yuan = market_val - principal
    pnl_pct = ((latest_price / cost - 1.0) * 100.0) if cost > 0 else 0.0

    sell_fee = max(min_fee, market_val * rate) if shares > 0 else 0.0
    breakeven = (principal + sell_fee) / shares if shares > 0 else cost

    dist_target_pct = ((target / latest_price - 1.0) * 100.0) if (target > 0 and latest_price > 0) else None
    dist_stop_pct = ((latest_price / stop - 1.0) * 100.0) if (stop > 0 and latest_price > 0) else None
    dist_stop_yuan = (latest_price - stop) * shares if (stop > 0 and shares > 0) else None

    return {
        "cost_price": cost,
        "shares": shares,
        "principal": round(principal, 2),
        "market_value": round(market_val, 2),
        "pnl_yuan": round(pnl_yuan, 2),
        "pnl_pct": round(pnl_pct, 2),
        "breakeven": round(breakeven, 4),
        "target_price": target,
        "dist_target_pct": round(dist_target_pct, 2) if dist_target_pct is not None else None,
        "stop_loss_price": stop,
        "dist_stop_pct": round(dist_stop_pct, 2) if dist_stop_pct is not None else None,
        "dist_stop_yuan": round(dist_stop_yuan, 2) if dist_stop_yuan is not None else None,
    }


def evaluate_all_signals(
    kline_df: pd.DataFrame,
    etf_quote: dict[str, Any] | None,
    weight_quotes: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run all 6 analysis dimensions, compute weighted composite score, and build Markdown brief."""
    df = compute_indicators(kline_df)
    if df.empty:
        return {
            "df": df,
            "signals": [],
            "composite_score": 50.0,
            "action_label": "暂无数据",
            "action_desc": "请点击刷新拉取行情数据。",
            "sr": compute_support_resistance(df),
            "chart_events": pd.DataFrame(),
            "position": compute_position_metrics(0.0, config),
            "effective_vol_ratio": 1.0,
            "history": {},
            "brief_md": "暂无数据",
        }

    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else latest

    price = float(etf_quote["price"]) if (etf_quote and etf_quote.get("price", 0) > 0) else float(latest["close"])
    pct_chg = float(etf_quote["pct_chg"]) if etf_quote else float(latest["pct_chg"])
    amount_yi = (
        float(etf_quote["amount"]) / 1e8
        if (etf_quote and etf_quote.get("amount", 0) > 0)
        else float(latest["amount"]) / 1e8
    )

    # Effective volume ratio (prefer Tencent intraday normalized volume_ratio; else project elapsed trading time)
    latest_date_str = str(latest["date"])
    today_str = datetime.now().strftime("%Y-%m-%d")
    elapsed = market_elapsed_ratio() if latest_date_str == today_str else 1.0
    prev_5d_vol = float(df["volume"].iloc[-6:-1].mean()) if len(df) >= 6 else float(latest["VOL_MA5"])
    raw_vol = float(etf_quote["volume"]) if (etf_quote and etf_quote.get("volume", 0) > 0) else float(latest["volume"])
    projected_ratio = (raw_vol / max(0.05, elapsed)) / prev_5d_vol if prev_5d_vol > 0 else 1.0

    if etf_quote and etf_quote.get("volume_ratio") and float(etf_quote["volume_ratio"]) > 0:
        eff_vol_ratio = float(etf_quote["volume_ratio"])
        vol_ratio_note = "实时量比"
    else:
        eff_vol_ratio = round(projected_ratio, 2)
        vol_ratio_note = "盘中折算量比" if elapsed < 0.99 else "5日量比"

    sr = compute_support_resistance(df)
    chart_events = detect_chart_signals(df)
    position = compute_position_metrics(price, config)
    history = _compute_history_规律(df)

    # =========================================================================
    # 1. 趋势与均线结构 (权重 22%)
    # =========================================================================
    ma5, ma10, ma20, ma60 = float(latest["MA5"]), float(latest["MA10"]), float(latest["MA20"]), float(latest["MA60"])
    bias20 = (price / ma20 - 1.0) * 100.0 if ma20 > 0 else 0.0
    bias60 = (price / ma60 - 1.0) * 100.0 if ma60 > 0 else 0.0

    spread_short = (max(ma5, ma10, ma20) - min(ma5, ma10, ma20)) / ma20 * 100.0 if ma20 > 0 else 0.0
    if ma5 > ma10 > ma20 > ma60 and price > ma5:
        ma_pattern = "标准多头排列"
        s1 = 84.0
    elif price > ma20 and ma5 > ma20:
        ma_pattern = "短多修复结构"
        s1 = 68.0
    elif ma5 < ma10 < ma20 < ma60 and price < ma5:
        ma_pattern = "空头排列压制"
        s1 = 22.0
    elif price < ma20 and price < ma60:
        ma_pattern = "均线空头承压"
        s1 = 30.0
    elif spread_short < 1.5:
        ma_pattern = "短期均线粘合"
        s1 = 50.0
    else:
        ma_pattern = "均线交错震荡"
        s1 = 48.0

    # Bias fine-tuning (avoid chasing overheated >+10% above MA20; slight oversold cushion <-12% below MA60)
    if bias20 > 8.0:
        s1 -= 10.0
    elif bias60 < -12.0:
        s1 += 6.0
    s1 = _clamp(s1)
    st1, l1 = _status_from_score(s1)
    reason1 = (
        f"当前呈{ma_pattern}，现价相对MA20乖离 {bias20:+.2f}%、相对MA60乖离 {bias60:+.2f}%，"
        + ("中期趋势向好。" if s1 >= 65 else ("多空处于关键均线争夺期。" if s1 >= 40 else "上方均线层层反压，趋势尚未反转。"))
    )

    # =========================================================================
    # 2. 量价配合 (权重 18%)
    # =========================================================================
    vol_5_now = float(df["volume"].tail(5).mean())
    vol_5_prev = float(df["volume"].iloc[-10:-5].mean()) if len(df) >= 10 else vol_5_now
    vol_5d_chg = ((vol_5_now / vol_5_prev - 1.0) * 100.0) if vol_5_prev > 0 else 0.0

    amp_day = ((float(latest["high"]) - float(latest["low"])) / float(prev["close"]) * 100.0) if float(prev["close"]) > 0 else 0.0
    upper_shadow = (float(latest["high"]) - max(float(latest["open"]), price)) / max(0.001, float(latest["high"]) - float(latest["low"]))

    if pct_chg >= 1.5 and eff_vol_ratio >= 1.3:
        vp_pattern = "放量突破"
        s2 = 82.0
        reason2 = f"{vol_ratio_note} {eff_vol_ratio:.2f}x 伴随涨幅 {pct_chg:+.2f}%，增量资金主动进场承接。"
    elif pct_chg >= 0.0 and eff_vol_ratio >= 1.35 and (pct_chg < 0.8 or upper_shadow > 0.45):
        vp_pattern = "放量滞涨"
        s2 = 34.0
        reason2 = f"{vol_ratio_note}放大至 {eff_vol_ratio:.2f}x 但涨幅仅 {pct_chg:+.2f}%，上方抛压沉重存在派发风险。"
    elif pct_chg > 0.3 and eff_vol_ratio < 0.85:
        vp_pattern = "缩量弱修复"
        s2 = 52.0
        reason2 = f"价格反弹 {pct_chg:+.2f}% 但{vol_ratio_note}仅 {eff_vol_ratio:.2f}x，缺少增量资金确认，持续性存疑。"
    elif pct_chg < -0.5 and eff_vol_ratio < 0.85:
        if bias20 > 0:
            vp_pattern = "缩量回调"
            s2 = 58.0
            reason2 = f"均线上方缩量回踩（{vol_ratio_note} {eff_vol_ratio:.2f}x），筹码锁定尚可，属良性洗盘特征。"
        else:
            vp_pattern = "缩量阴跌"
            s2 = 32.0
            reason2 = f"弱势趋势下缩量下跌 {pct_chg:+.2f}%（{vol_ratio_note} {eff_vol_ratio:.2f}x），承接意愿不足、易阴跌磨底。"
    elif pct_chg <= -1.5 and eff_vol_ratio >= 1.25:
        vp_pattern = "放量下挫"
        s2 = 20.0
        reason2 = f"{vol_ratio_note}放大至 {eff_vol_ratio:.2f}x 且收跌 {pct_chg:+.2f}%，恐慌筹码集中涌出需防惯性下探。"
    else:
        vp_pattern = "量价均衡拉锯"
        s2 = 46.0 if pct_chg < 0 else 56.0
        reason2 = f"当日涨跌 {pct_chg:+.2f}%、{vol_ratio_note} {eff_vol_ratio:.2f}x（近5日量能变化 {vol_5d_chg:+.1f}%），多空暂呈拉锯。"

    st2, l2 = _status_from_score(s2)

    # =========================================================================
    # 3. 动量指标 MACD + KDJ + RSI(14) (权重 16%)
    # =========================================================================
    dif, dea, hist = float(latest["DIF"]), float(latest["DEA"]), float(latest["MACD_HIST"])
    prev_dif, prev_dea, prev_hist = float(prev["DIF"]), float(prev["DEA"]), float(prev["MACD_HIST"])
    k_val, d_val, j_val = float(latest["K"]), float(latest["D"]), float(latest["J"])
    rsi14 = float(latest["RSI14"])

    if prev_dif <= prev_dea and dif > dea:
        macd_state = "MACD金叉"
        s_macd = 78.0
    elif prev_dif >= prev_dea and dif < dea:
        macd_state = "MACD死叉"
        s_macd = 24.0
    elif hist > 0 and hist > prev_hist:
        macd_state = "红柱放大"
        s_macd = 72.0
    elif hist > 0 and hist <= prev_hist:
        macd_state = "红柱收敛"
        s_macd = 48.0
    elif hist <= 0 and hist > prev_hist:
        macd_state = "绿柱缩短"
        s_macd = 46.0
    else:
        macd_state = "绿柱放大"
        s_macd = 24.0

    if j_val < 20 or rsi14 < 32:
        osc_state = "短线超卖"
        s_osc = 62.0  # oversold bounce potential, though trend weak
    elif j_val > 80 or rsi14 > 70:
        osc_state = "短线超买"
        s_osc = 35.0
    elif rsi14 >= 55:
        osc_state = "多头动量区"
        s_osc = 68.0
    elif rsi14 <= 42:
        osc_state = "偏弱空头区"
        s_osc = 36.0
    else:
        osc_state = "中性动量区"
        s_osc = 50.0

    s3 = _clamp(0.55 * s_macd + 0.45 * s_osc)
    st3, l3 = _status_from_score(s3)
    reason3 = (
        f"{macd_state}（柱值 {hist:+.4f} vs 前值 {prev_hist:+.4f}），"
        f"KDJ({k_val:.1f}/{d_val:.1f}/{j_val:.1f}) 与 RSI14({rsi14:.1f}) 处于{osc_state}。"
    )

    # =========================================================================
    # 4. 支撑与压力 (权重 14%)
    # =========================================================================
    sup, res = sr["support"], sr["resistance"]
    to_sup_pct = ((price / sup - 1.0) * 100.0) if sup > 0 else 0.0
    to_res_pct = ((res / price - 1.0) * 100.0) if price > 0 else 0.0
    span = max(0.001, res - sup)
    pos_in_box = _clamp((price - sup) / span * 100.0, 0.0, 100.0)
    overhead_pct = sr.get("overhead_trapped_pct", 50.0)

    if pos_in_box <= 25:
        sr_label = "临近下方支撑"
        s4 = 62.0 if overhead_pct < 75 else 48.0
    elif pos_in_box >= 78:
        sr_label = "逼近上方强压"
        s4 = 34.0
    else:
        sr_label = "箱体中枢运行"
        s4 = 52.0 if overhead_pct < 70 else 42.0

    if overhead_pct >= 80:
        s4 = max(28.0, s4 - 8.0)

    st4, l4 = _status_from_score(s4)
    reason4 = (
        f"最近支撑 {sup:.3f}（距现价 -{to_sup_pct:.2f}%），最近压力 {res:.3f}（距现价 +{to_res_pct:.2f}%）；"
        f"60日密集成交峰在 {sr['dense_zone']}，上方套牢盘占比 {overhead_pct:.1f}%。"
    )

    # =========================================================================
    # 5. 历史分位与规律 (权重 15%)
    # =========================================================================
    p1y, p3y, p5y = history["p1y"], history["p3y"], history["p5y"]
    r20 = history["regime_stats"][20]
    m20 = history["seasonal_stats"][20]

    # Blend valuation/percentile safety cushion with historical forward win rate
    pct_score = 72.0 if p3y <= 25 else (60.0 if p3y <= 45 else (45.0 if p3y <= 75 else 30.0))
    hist_win = r20["win_rate"] if r20["count"] >= 5 else 50.0
    seas_win = m20["win_rate"] if m20["count"] >= 3 else 50.0
    s5 = _clamp(0.40 * pct_score + 0.40 * hist_win + 0.20 * seas_win)
    st5, l5 = _status_from_score(s5)
    reason5 = (
        f"现价处近1/3/5年 {p1y:.0f}%/{p3y:.0f}%/{p5y:.0f}% 分位；历史同类「{history['regime_name']}」"
        f"后20日胜率 {r20['win_rate']:.1f}%（均涨 {r20['avg_ret']:+.2f}%），近5年{history['cur_month']}月后20日胜率 {m20['win_rate']:.1f}%。"
    )

    # =========================================================================
    # 6. 权重股共振监控 (权重 15%)
    # =========================================================================
    valid_w = [w for w in weight_quotes if w.get("price", 0) > 0]
    up_cnt = sum(1 for w in valid_w if float(w.get("pct_chg", 0)) > 0)
    dn_cnt = sum(1 for w in valid_w if float(w.get("pct_chg", 0)) < 0)
    avg_w_pct = float(np.mean([float(w.get("pct_chg", 0)) for w in valid_w])) if valid_w else 0.0

    if not valid_w:
        res_label = "权重数据缺失"
        s6 = 50.0
        reason6 = "暂未获取到6只核心权重股实时快照，等待刷新。"
    elif up_cnt >= 5 and avg_w_pct >= 0.8:
        res_label = "权重共振真涨"
        s6 = 82.0
        reason6 = f"6大权重 {up_cnt} 涨 {dn_cnt} 跌（均涨 {avg_w_pct:+.2f}%），核心资产合力上攻、反弹含金量高。"
    elif up_cnt >= 4 and avg_w_pct > 0:
        res_label = "权重偏强共振"
        s6 = 68.0
        reason6 = f"6大权重 {up_cnt} 涨 {dn_cnt} 跌（均涨 {avg_w_pct:+.2f}%），多数权重企稳带动指数。"
    elif pct_chg > 0 and up_cnt <= 2:
        res_label = "少数个股拉抬"
        s6 = 40.0
        reason6 = f"ETF翻红但6大权重仅 {up_cnt} 只上涨（均 {avg_w_pct:+.2f}%），属于局部拉抬、谨防冲高回落。"
    elif dn_cnt >= 5 and avg_w_pct <= -1.0:
        res_label = "权重共振下挫"
        s6 = 20.0
        reason6 = f"6大权重 {up_cnt} 涨 {dn_cnt} 跌（均跌 {avg_w_pct:+.2f}%），核心权重集体承压拖累指数。"
    elif dn_cnt >= 4:
        res_label = "权重多数走弱"
        s6 = 34.0
        reason6 = f"6大权重 {up_cnt} 涨 {dn_cnt} 跌（均 {avg_w_pct:+.2f}%），权重护盘力度偏弱。"
    else:
        res_label = "权重结构分化"
        s6 = 50.0
        reason6 = f"6大权重 {up_cnt} 涨 {dn_cnt} 跌（均 {avg_w_pct:+.2f}%），资金在新能源与算力/金融权重间轮动。"

    st6, l6 = _status_from_score(s6)

    signals = [
        {
            "id": "trend",
            "title": "1. 趋势与均线结构",
            "status": st1,
            "light": l1,
            "label": ma_pattern,
            "score": round(s1, 1),
            "weight": 0.22,
            "metrics": f"MA20 {ma20:.3f} ({bias20:+.2f}%) | MA60 {ma60:.3f} ({bias60:+.2f}%)",
            "reason": reason1,
        },
        {
            "id": "volume_price",
            "title": "2. 量价配合",
            "status": st2,
            "light": l2,
            "label": vp_pattern,
            "score": round(s2, 1),
            "weight": 0.18,
            "metrics": f"{vol_ratio_note} {eff_vol_ratio:.2f}x | 成交 {amount_yi:.2f}亿 | 5日量变 {vol_5d_chg:+.1f}%",
            "reason": reason2,
        },
        {
            "id": "momentum",
            "title": "3. 动量指标",
            "status": st3,
            "light": l3,
            "label": f"{macd_state} · {osc_state}",
            "score": round(s3, 1),
            "weight": 0.16,
            "metrics": f"MACD柱 {hist:+.4f} | KDJ({k_val:.0f}/{d_val:.0f}/{j_val:.0f}) | RSI14 {rsi14:.1f}",
            "reason": reason3,
        },
        {
            "id": "support_resistance",
            "title": "4. 支撑与压力",
            "status": st4,
            "light": l4,
            "label": sr_label,
            "score": round(s4, 1),
            "weight": 0.14,
            "metrics": f"支撑 {sup:.3f} (-{to_sup_pct:.1f}%) | 压力 {res:.3f} (+{to_res_pct:.1f}%) | 密集区 {sr['dense_zone']}",
            "reason": reason4,
        },
        {
            "id": "history",
            "title": "5. 历史分位与规律",
            "status": st5,
            "light": l5,
            "label": f"3年分位 {p3y:.0f}% · 20日胜率 {r20['win_rate']:.0f}%",
            "score": round(s5, 1),
            "weight": 0.15,
            "metrics": f"1Y/3Y/5Y分位: {p1y:.0f}% / {p3y:.0f}% / {p5y:.0f}% | 同类样本 n={history['regime_samples']}",
            "reason": reason5,
        },
        {
            "id": "weights",
            "title": "6. 权重股共振监控",
            "status": st6,
            "light": l6,
            "label": res_label,
            "score": round(s6, 1),
            "weight": 0.15,
            "metrics": f"6大权重 {up_cnt}涨/{dn_cnt}跌 | 均幅 {avg_w_pct:+.2f}%",
            "reason": reason6,
        },
    ]

    composite_score = round(sum(s["score"] * s["weight"] for s in signals), 1)
    if composite_score >= 72:
        action_label = "强势多头 · 逢高分批止盈/持有"
        action_color = "#FF4B4B"
        action_desc = "趋势、量能与权重形成正向共振，可顺势持有并在触及压力/目标位时分批兑现。"
    elif composite_score >= 58:
        action_label = "偏多修复 · 回踩关注"
        action_color = "#F97316"
        action_desc = "短线多头占优但上方仍有阻力，适合依托支撑位持有观察或回踩低吸，忌追高。"
    elif composite_score >= 42:
        action_label = "震荡拉锯 · 持有观察"
        action_color = "#F59E0B"
        action_desc = "多空信号分化、方向尚未明朗，保持现有仓位观望，等待放量突破压力或明确跌破支撑。"
    elif composite_score >= 30:
        action_label = "偏弱承压 · 谨慎防守"
        action_color = "#10B981"
        action_desc = "均线与上方套牢压制明显、权重偏弱，控制风险为主，严守防守止损位，切忌盲目补仓。"
    else:
        action_label = "空头警示 · 严守风控"
        action_color = "#00C853"
        action_desc = "多维度同步发出弱势警示，优先保护本金安全，等待放量止跌与权重企稳信号再行动。"

    quote_time = etf_quote["quote_time"] if etf_quote else latest_date_str
    brief_md = build_markdown_brief(
        quote_time=quote_time,
        price=price,
        pct_chg=pct_chg,
        amount_yi=amount_yi,
        eff_vol_ratio=eff_vol_ratio,
        vol_ratio_note=vol_ratio_note,
        position=position,
        signals=signals,
        composite_score=composite_score,
        action_label=action_label,
        action_desc=action_desc,
        weight_quotes=valid_w,
        history=history,
    )

    return {
        "df": df,
        "signals": signals,
        "composite_score": composite_score,
        "action_label": action_label,
        "action_color": action_color,
        "action_desc": action_desc,
        "sr": sr,
        "chart_events": chart_events,
        "position": position,
        "effective_vol_ratio": eff_vol_ratio,
        "vol_ratio_note": vol_ratio_note,
        "history": history,
        "brief_md": brief_md,
    }


def build_markdown_brief(
    quote_time: str,
    price: float,
    pct_chg: float,
    amount_yi: float,
    eff_vol_ratio: float,
    vol_ratio_note: str,
    position: dict[str, Any],
    signals: list[dict[str, Any]],
    composite_score: float,
    action_label: str,
    action_desc: str,
    weight_quotes: list[dict[str, Any]],
    history: dict[str, Any],
) -> str:
    """Generate copy-ready daily Markdown review brief."""
    target_str = (
        f"距止盈 `{position['target_price']:.3f}` 差 `{position['dist_target_pct']:+.2f}%`"
        if position["dist_target_pct"] is not None
        else "未设止盈目标"
    )
    stop_str = (
        f"距止损 `{position['stop_loss_price']:.3f}` 安全垫 `{position['dist_stop_pct']:+.2f}%`"
        if position["dist_stop_pct"] is not None
        else "未设硬止损"
    )

    lines = [
        f"## 创业板ETF (159915) 每日量化简报（{quote_time}）",
        "",
        "### 一、核心盘面与持仓状态",
        f"- **行情快照**：最新价 **`{price:.3f}`**（`{pct_chg:+.2f}%`）｜成交额 **`{amount_yi:.2f}` 亿元**｜{vol_ratio_note} **`{eff_vol_ratio:.2f}x`**",
        f"- **持仓盈亏**：`{position['shares']}` 份 @ 成本 `{position['cost_price']:.4f}`｜浮盈亏 **`{position['pnl_yuan']:+.2f}` 元（`{position['pnl_pct']:+.2f}%`）**｜含佣保本 `{position['breakeven']:.4f}`",
        f"- **风控距离**：{target_str}｜{stop_str}",
        f"- **综合研判**：多空评分 **`{composite_score:.1f} / 100`** → **{action_label}**（{action_desc}）",
        "",
        "### 二、六维信号拆解",
    ]
    for s in signals:
        lines.append(
            f"- {s['light']} **{s['title']}**｜`{s['label']}`（得分 `{s['score']:.0f}`）：{s['metrics']} —— {s['reason']}"
        )

    r_stats = history.get("regime_stats", {})
    if r_stats:
        lines.extend(
            [
                "",
                f"### 三、历史同类形态规律（{history.get('regime_name', '')}，n={history.get('regime_samples', 0)}）",
                f"- 后 5 日：胜率 `{r_stats[5]['win_rate']:.1f}%`，均涨 `{r_stats[5]['avg_ret']:+.2f}%`",
                f"- 后 10 日：胜率 `{r_stats[10]['win_rate']:.1f}%`，均涨 `{r_stats[10]['avg_ret']:+.2f}%`",
                f"- 后 20 日：胜率 `{r_stats[20]['win_rate']:.1f}%`，均涨 `{r_stats[20]['avg_ret']:+.2f}%`",
            ]
        )

    if weight_quotes:
        w_parts = [f"{w['name']}({w['code']}) `{float(w.get('pct_chg', 0)):+.2f}%`" for w in weight_quotes]
        lines.extend(["", "### 四、核心权重股快照", "- " + " ｜ ".join(w_parts)])

    return "\n".join(lines)
