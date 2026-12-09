"""Data fetching and SQLite caching layer for 159915 Dashboard.

Primary source: Tencent Finance (qt.gtimg.cn & web.ifzq.gtimg.cn).
Supports incremental updates, retries with timeout, and graceful offline fallback.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "market_159915.db"
CONFIG_PATH = BASE_DIR / "config.json"

ETF_SYMBOL = "sz159915"
WEIGHT_STOCKS: list[tuple[str, str]] = [
    ("sz300750", "宁德时代"),
    ("sz300059", "东方财富"),
    ("sz300760", "迈瑞医疗"),
    ("sz300308", "中际旭创"),
    ("sz300124", "汇川技术"),
    ("sz300274", "阳光电源"),
]

DEFAULT_CONFIG: dict[str, Any] = {
    "code": "159915",
    "name": "创业板ETF易方达",
    "cost_price": 2.5874,
    "shares": 1300,
    "target_price": 2.75,
    "stop_loss_price": 2.283,
    "min_commission": 5.0,
    "commission_rate": 0.00025,
    "updated_at": datetime.now().strftime("%Y-%m-%d"),
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://gu.qq.com/",
}


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load persisted position & risk parameters from config.json."""
    cfg = dict(DEFAULT_CONFIG)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update(raw)
        except Exception:
            pass
    else:
        save_config(cfg, path)
    return cfg


def save_config(cfg: dict[str, Any], path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Atomically persist config.json."""
    clean = dict(DEFAULT_CONFIG)
    clean.update(cfg)
    clean["cost_price"] = round(float(clean.get("cost_price", 0.0)), 4)
    clean["shares"] = max(0, int(clean.get("shares", 0)))
    clean["target_price"] = round(float(clean.get("target_price", 0.0)), 4)
    clean["stop_loss_price"] = round(float(clean.get("stop_loss_price", 0.0)), 4)
    clean["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return clean


def _get_conn(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize SQLite schema if not present."""
    with _get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS kline_daily (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL NOT NULL,
                close REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                volume REAL NOT NULL,
                amount REAL NOT NULL DEFAULT 0.0,
                pct_chg REAL NOT NULL DEFAULT 0.0,
                turnover REAL NOT NULL DEFAULT 0.0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (symbol, date)
            );

            CREATE TABLE IF NOT EXISTS realtime_quotes (
                symbol TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                price REAL NOT NULL,
                prev_close REAL NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                pct_chg REAL NOT NULL,
                chg REAL NOT NULL,
                volume REAL NOT NULL,
                amount REAL NOT NULL,
                volume_ratio REAL,
                turnover REAL NOT NULL DEFAULT 0.0,
                quote_time TEXT NOT NULL,
                fetched_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sync_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )


def _http_get(
    url: str,
    timeout: float = 10.0,
    retries: int = 2,
    encoding: str | None = None,
) -> requests.Response:
    """HTTP GET with timeout and exponential backoff retry."""
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            if encoding:
                resp.encoding = encoding
            return resp
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"请求失败 ({url}): {last_err}") from last_err


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


def is_market_open(now: datetime | None = None) -> bool:
    """Check whether current local time is within A-share trading sessions."""
    dt = now or datetime.now()
    if dt.weekday() >= 5:
        return False
    hm = dt.hour * 100 + dt.minute
    return (925 <= hm <= 1135) or (1255 <= hm <= 1505)


def market_elapsed_ratio(now: datetime | None = None) -> float:
    """Fraction of the 240-minute A-share trading day elapsed (for intraday vol projection)."""
    dt = now or datetime.now()
    if dt.weekday() >= 5:
        return 1.0
    mins = dt.hour * 60 + dt.minute
    morning_start, morning_end = 9 * 60 + 30, 11 * 60 + 30
    afternoon_start, afternoon_end = 13 * 60, 15 * 60
    if mins < morning_start:
        return 1.0
    if mins <= morning_end:
        elapsed = max(5, mins - morning_start)
        return min(1.0, elapsed / 240.0)
    if mins < afternoon_start:
        return 0.5
    if mins <= afternoon_end:
        elapsed = 120 + (mins - afternoon_start)
        return min(1.0, elapsed / 240.0)
    return 1.0


def fetch_tencent_quotes(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch realtime quotes for ETF and weight stocks from qt.gtimg.cn."""
    url = f"https://qt.gtimg.cn/q={','.join(symbols)}"
    resp = _http_get(url, timeout=10.0, retries=2, encoding="gbk")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results: dict[str, dict[str, Any]] = {}

    for line in resp.text.strip().splitlines():
        if "=" not in line or '=""' in line:
            continue
        k, v = line.split("=", 1)
        sym = k.strip()
        if sym.startswith("v_"):
            sym = sym[2:]
        parts = v.strip().strip('";').split("~")
        if len(parts) < 40:
            continue

        price = _safe_float(parts[3])
        prev_close = _safe_float(parts[4])
        open_p = _safe_float(parts[5], price)
        vol_hand = _safe_float(parts[6])
        raw_time = parts[30] if len(parts) > 30 else ""
        if len(raw_time) >= 14:
            quote_time = (
                f"{raw_time[:4]}-{raw_time[4:6]}-{raw_time[6:8]} "
                f"{raw_time[8:10]}:{raw_time[10:12]}:{raw_time[12:14]}"
            )
        elif len(raw_time) >= 8:
            quote_time = f"{raw_time[:4]}-{raw_time[4:6]}-{raw_time[6:8]}"
        else:
            quote_time = now_str

        chg = _safe_float(parts[31], price - prev_close if prev_close > 0 else 0.0)
        pct_chg = _safe_float(
            parts[32], ((price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
        )
        high_p = _safe_float(parts[33], max(open_p, price))
        low_p = _safe_float(parts[34], min(open_p, price))
        amount_yuan = _safe_float(parts[37]) * 10000.0
        turnover = _safe_float(parts[38])
        vol_ratio = _safe_float(parts[49], -1.0) if len(parts) > 49 else -1.0

        results[sym] = {
            "symbol": sym,
            "name": parts[1] or sym,
            "price": price,
            "prev_close": prev_close,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "pct_chg": round(pct_chg, 2),
            "chg": round(chg, 4),
            "volume": vol_hand,
            "amount": amount_yuan,
            "volume_ratio": round(vol_ratio, 2) if vol_ratio > 0 else None,
            "turnover": round(turnover, 2),
            "quote_time": quote_time,
            "fetched_at": now_str,
        }
    if not results:
        raise RuntimeError("腾讯实时行情返回空数据")
    return results


def _fetch_kline_chunk(symbol: str, start_date: str, end_date: str, limit: int = 640) -> list[list[Any]]:
    """Fetch a single paginated chunk of qfq daily klines from Tencent."""
    url = (
        "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        f"?param={symbol},day,{start_date},{end_date},{limit},qfq"
    )
    resp = _http_get(url, timeout=10.0, retries=2)
    payload = resp.json()
    stock_node = payload.get("data", {}).get(symbol, {})
    return stock_node.get("qfqday") or stock_node.get("day") or []


def fetch_kline_history(
    symbol: str = ETF_SYMBOL,
    years: int = 5,
    start_date: str | None = None,
) -> pd.DataFrame:
    """Fetch multi-year qfq daily K-line data via chunked Tencent requests."""
    today = datetime.now().date()
    if start_date:
        cur_start = datetime.strptime(start_date, "%Y-%m-%d").date()
    else:
        cur_start = today - timedelta(days=int(years * 366))

    all_rows: dict[str, dict[str, Any]] = {}
    # Chunk by ~500 calendar days (~340 trading days) so each chunk stays safely < 640 limit
    cursor = cur_start
    while cursor <= today:
        chunk_end = min(today, cursor + timedelta(days=500))
        rows = _fetch_kline_chunk(
            symbol,
            cursor.strftime("%Y-%m-%d"),
            chunk_end.strftime("%Y-%m-%d"),
            limit=640,
        )
        for item in rows:
            if len(item) < 6:
                continue
            d_str = str(item[0])[:10]
            o = _safe_float(item[1])
            c = _safe_float(item[2])
            h = _safe_float(item[3])
            lo = _safe_float(item[4])
            v = _safe_float(item[5])  # 单位：手 (100 份)
            if c <= 0:
                continue
            # Estimate amount in yuan from VWAP approx * shares when kline lacks amount field
            est_amt = ((o + c + h + lo) / 4.0) * v * 100.0
            all_rows[d_str] = {
                "symbol": symbol,
                "date": d_str,
                "open": round(o, 4),
                "close": round(c, 4),
                "high": round(h, 4),
                "low": round(lo, 4),
                "volume": v,
                "amount": round(est_amt, 2),
                "turnover": 0.0,
            }
        cursor = chunk_end + timedelta(days=1)

    if not all_rows:
        raise RuntimeError(f"腾讯 K 线接口未返回 {symbol} 数据")

    df = pd.DataFrame(sorted(all_rows.values(), key=lambda r: r["date"]))
    df["pct_chg"] = (df["close"].pct_change() * 100.0).fillna(0.0).round(2)
    return df


def _merge_quote_into_kline(df: pd.DataFrame, quote: dict[str, Any] | None) -> pd.DataFrame:
    """Overlay exact 3-decimal OHLC, amount, and turnover from realtime snapshot onto latest bar."""
    if not quote or quote.get("price", 0) <= 0:
        return df
    q_date = str(quote.get("quote_time", ""))[:10]
    if len(q_date) != 10:
        return df

    df = df.copy()
    row_data = {
        "symbol": quote["symbol"],
        "date": q_date,
        "open": round(quote["open"], 4),
        "close": round(quote["price"], 4),
        "high": round(quote["high"], 4),
        "low": round(quote["low"], 4),
        "volume": float(quote["volume"]),
        "amount": float(quote["amount"]) if quote["amount"] > 0 else float(quote["volume"] * 100.0 * quote["price"]),
        "pct_chg": round(float(quote["pct_chg"]), 2),
        "turnover": round(float(quote.get("turnover", 0.0)), 2),
    }

    if df.empty:
        return pd.DataFrame([row_data])

    mask = df["date"] == q_date
    if mask.any():
        idx = df.index[mask][-1]
        for col, val in row_data.items():
            df.loc[idx, col] = val
    elif q_date > str(df["date"].iloc[-1]):
        df = pd.concat([df, pd.DataFrame([row_data])], ignore_index=True)
    return df


def upsert_kline(df: pd.DataFrame, db_path: Path = DB_PATH) -> int:
    """Upsert daily K-line records into SQLite."""
    if df.empty:
        return 0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    records = [
        (
            str(r["symbol"]),
            str(r["date"]),
            float(r["open"]),
            float(r["close"]),
            float(r["high"]),
            float(r["low"]),
            float(r["volume"]),
            float(r.get("amount", 0.0)),
            float(r.get("pct_chg", 0.0)),
            float(r.get("turnover", 0.0)),
            now_str,
        )
        for _, r in df.iterrows()
    ]
    with _get_conn(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO kline_daily
                (symbol, date, open, close, high, low, volume, amount, pct_chg, turnover, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, date) DO UPDATE SET
                open=excluded.open,
                close=excluded.close,
                high=excluded.high,
                low=excluded.low,
                volume=excluded.volume,
                amount=CASE WHEN excluded.amount > 0 THEN excluded.amount ELSE kline_daily.amount END,
                pct_chg=excluded.pct_chg,
                turnover=CASE WHEN excluded.turnover > 0 THEN excluded.turnover ELSE kline_daily.turnover END,
                updated_at=excluded.updated_at
            """,
            records,
        )
        conn.execute(
            "INSERT OR REPLACE INTO sync_meta (key, value) VALUES (?, ?)",
            ("last_kline_sync", now_str),
        )
    return len(records)


def upsert_quotes(quotes: dict[str, dict[str, Any]], db_path: Path = DB_PATH) -> int:
    """Upsert realtime quotes into SQLite."""
    if not quotes:
        return 0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    records = [
        (
            q["symbol"],
            q["name"],
            float(q["price"]),
            float(q["prev_close"]),
            float(q["open"]),
            float(q["high"]),
            float(q["low"]),
            float(q["pct_chg"]),
            float(q["chg"]),
            float(q["volume"]),
            float(q["amount"]),
            q["volume_ratio"],
            float(q["turnover"]),
            str(q["quote_time"]),
            str(q["fetched_at"]),
        )
        for q in quotes.values()
    ]
    with _get_conn(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO realtime_quotes
                (symbol, name, price, prev_close, open, high, low, pct_chg, chg,
                 volume, amount, volume_ratio, turnover, quote_time, fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                name=excluded.name,
                price=excluded.price,
                prev_close=excluded.prev_close,
                open=excluded.open,
                high=excluded.high,
                low=excluded.low,
                pct_chg=excluded.pct_chg,
                chg=excluded.chg,
                volume=excluded.volume,
                amount=excluded.amount,
                volume_ratio=excluded.volume_ratio,
                turnover=excluded.turnover,
                quote_time=excluded.quote_time,
                fetched_at=excluded.fetched_at
            """,
            records,
        )
        conn.execute(
            "INSERT OR REPLACE INTO sync_meta (key, value) VALUES (?, ?)",
            ("last_quote_sync", now_str),
        )
    return len(records)


def load_kline_from_db(symbol: str = ETF_SYMBOL, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Read cached daily K-line data from SQLite."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT symbol, date, open, close, high, low, volume, amount, pct_chg, turnover
            FROM kline_daily
            WHERE symbol = ?
            ORDER BY date ASC
            """,
            conn,
            params=(symbol,),
        )
    if not df.empty:
        # Ensure pct_chg continuity if incremental overlap happened
        recalc = (df["close"].pct_change() * 100.0).round(2)
        df["pct_chg"] = df["pct_chg"].where(df["pct_chg"] != 0, recalc).fillna(0.0)
    return df


def load_quotes_from_db(db_path: Path = DB_PATH) -> dict[str, dict[str, Any]]:
    """Read cached realtime quotes from SQLite."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM realtime_quotes").fetchall()
    return {row["symbol"]: dict(row) for row in rows}


def get_sync_meta(db_path: Path = DB_PATH) -> dict[str, str]:
    init_db(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM sync_meta").fetchall()
    return {k: v for k, v in rows}


def sync_market_data(
    force_full: bool = False,
    force_refresh: bool = False,
    years: int = 5,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Load local SQLite cache first, then incrementally fetch Tencent data when needed.

    Never raises network exceptions to UI; falls back to SQLite cache with warning message.
    """
    init_db(db_path)
    cached_df = load_kline_from_db(ETF_SYMBOL, db_path)
    cached_quotes = load_quotes_from_db(db_path)
    meta = get_sync_meta(db_path)

    need_full = force_full or cached_df.empty or len(cached_df) < 250
    last_sync_str = meta.get("last_quote_sync")
    stale = True
    if last_sync_str:
        try:
            age_sec = (datetime.now() - datetime.strptime(last_sync_str, "%Y-%m-%d %H:%M:%S")).total_seconds()
            stale = age_sec > 180  # 3 minutes during trading hours
        except Exception:
            stale = True

    should_fetch = need_full or force_refresh or (is_market_open() and stale) or (not cached_quotes)

    warnings: list[str] = []
    source_mode = "SQLite 本地缓存"
    synced_rows = 0

    if should_fetch:
        symbols = [ETF_SYMBOL] + [s for s, _ in WEIGHT_STOCKS]
        live_quotes: dict[str, dict[str, Any]] = {}
        try:
            live_quotes = fetch_tencent_quotes(symbols)
            upsert_quotes(live_quotes, db_path)
            cached_quotes = live_quotes
            source_mode = "腾讯实时 + 增量入库"
        except Exception as exc:
            warnings.append(f"实时快照拉取失败，已降级使用本地缓存：{exc}")

        try:
            if need_full:
                new_df = fetch_kline_history(ETF_SYMBOL, years=years)
                source_mode = f"腾讯全量({years}年)入库"
            else:
                last_date = str(cached_df["date"].iloc[-1])
                # Overlap 10 calendar days to stay safe against dividend/qfq adjustments
                start_inc = (datetime.strptime(last_date, "%Y-%m-%d") - timedelta(days=10)).strftime("%Y-%m-%d")
                new_df = fetch_kline_history(ETF_SYMBOL, start_date=start_inc)

            new_df = _merge_quote_into_kline(new_df, live_quotes.get(ETF_SYMBOL))
            synced_rows = upsert_kline(new_df, db_path)
            cached_df = load_kline_from_db(ETF_SYMBOL, db_path)
        except Exception as exc:
            # Even if kline endpoint fails, still overlay realtime quote onto cached_df in memory
            warnings.append(f"历史 K 线更新失败，已展示本地缓存：{exc}")
            if live_quotes.get(ETF_SYMBOL) and not cached_df.empty:
                cached_df = _merge_quote_into_kline(cached_df, live_quotes[ETF_SYMBOL])
                upsert_kline(cached_df.tail(2), db_path)
                cached_df = load_kline_from_db(ETF_SYMBOL, db_path)
    else:
        source_mode = "SQLite 本地缓存（点击左侧刷新可拉最新）"

    meta = get_sync_meta(db_path)
    return {
        "kline_df": cached_df,
        "quotes": cached_quotes,
        "etf_quote": cached_quotes.get(ETF_SYMBOL),
        "weight_quotes": [
            {
                "symbol": sym,
                "code": sym[2:],
                "name": cached_quotes.get(sym, {}).get("name", name),
                **(cached_quotes.get(sym, {})),
            }
            for sym, name in WEIGHT_STOCKS
        ],
        "source_mode": source_mode,
        "synced_rows": synced_rows,
        "warnings": warnings,
        "meta": meta,
    }


if __name__ == "__main__":
    res = sync_market_data(force_refresh=True)
    df = res["kline_df"]
    print(f"Source: {res['source_mode']}, rows={len(df)}, synced={res['synced_rows']}")
    if not df.empty:
        print(f"Range: {df['date'].iloc[0]} -> {df['date'].iloc[-1]}, latest close={df['close'].iloc[-1]}")
    if res["etf_quote"]:
        q = res["etf_quote"]
        print(f"ETF Quote: {q['name']} {q['price']} ({q['pct_chg']:+.2f}%) amt={q['amount']/1e8:.2f}亿 time={q['quote_time']}")
    for w in res["weight_quotes"]:
        print(f"  {w['code']} {w['name']}: {w.get('price', '-')} ({w.get('pct_chg', 0):+.2f}%)")
    if res["warnings"]:
        print("Warnings:", res["warnings"])
