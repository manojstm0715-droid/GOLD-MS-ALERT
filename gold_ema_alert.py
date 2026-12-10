"""
Gold EMA 21/55 -> crossover + pullback-to-21EMA alerts -> Telegram
Timeframes: 5M, 15M, 1H, 4H

Logic (per timeframe):
  1. Find the most recent EMA21/EMA55 crossover (bullish or bearish).
  2. After the cross, wait until price has first moved away from EMA21
     (closes on the trend side: below EMA21 for bearish, above for bullish).
  3. Then alert on the first candle that pulls back and TOUCHES EMA21
     (bearish: candle high >= EMA21, bullish: candle low <= EMA21).
  One alert per crossover. A new opposite cross resets everything.
  Only fully closed candles are used.

Usage:
    python gold_ema_alert.py          # normal run
    python gold_ema_alert.py --test   # sends a test message to Telegram
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import yfinance as yf

SYMBOL = "GC=F"  # Gold futures (Yahoo Finance)
FAST, SLOW = 21, 55
MAX_ALERT_AGE_MIN = 240  # ignore pullback touches older than 4 hours (stale)
STATE_FILE = "state.json"

TIMEFRAMES = {
    "5M": {"interval": "5m", "period": "5d", "minutes": 5, "resample": None},
    "15M": {"interval": "15m", "period": "5d", "minutes": 15, "resample": None},
    "1H": {"interval": "1h", "period": "30d", "minutes": 60, "resample": None},
    "4H": {"interval": "1h", "period": "60d", "minutes": 240, "resample": "4h"},
}

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
IST = timezone(timedelta(hours=5, minutes=30))


def send_telegram(text: str) -> None:
    if not TOKEN or not CHAT_ID:
        print("Telegram secrets missing; message not sent:\n", text)
        return
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    r = requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=20)
    if not r.ok:
        print("Telegram error:", r.status_code, r.text)


def load_state() -> dict:
    try:
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)


def get_ohlc(cfg: dict) -> pd.DataFrame:
    df = yf.download(
        SYMBOL,
        interval=cfg["interval"],
        period=cfg["period"],
        progress=False,
        auto_adjust=False,
    )
    if df is None or df.empty:
        raise RuntimeError("no data returned")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    if cfg["resample"]:
        df = (
            df.resample(cfg["resample"])
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
            .dropna()
        )
    # keep only fully closed candles
    now = datetime.now(timezone.utc)
    delta = timedelta(minutes=cfg["minutes"])
    return df[df.index + delta <= now]


def check_timeframe(tf: str, cfg: dict, state: dict) -> None:
    df = get_ohlc(cfg)
    if len(df) < SLOW + 10:
        raise RuntimeError(f"not enough candles ({len(df)})")

    close = df["Close"]
    ema21 = close.ewm(span=FAST, adjust=False).mean()
    ema55 = close.ewm(span=SLOW, adjust=False).mean()
    diff = ema21 - ema55

    # 1) most recent crossover
    cross_pos, direction = None, None
    for pos in range(len(diff) - 1, 0, -1):
        prev, cur = diff.iloc[pos - 1], diff.iloc[pos]
        if prev <= 0 < cur:
            cross_pos, direction = pos, "BULLISH"
            break
        if prev >= 0 > cur:
            cross_pos, direction = pos, "BEARISH"
            break
    if cross_pos is None:
        return

    bull = direction == "BULLISH"
    cross_ts = df.index[cross_pos]
    key = f"touch:{tf}:{direction}"
    if state.get(key) == cross_ts.isoformat():
        print(f"[{tf}] {direction} cross at {cross_ts:%d %b %H:%M} UTC already alerted")
        return

    # 2) has price moved away from EMA21 on the trend side yet?
    c, e = close.iloc[cross_pos], ema21.iloc[cross_pos]
    away = (c > e) if bull else (c < e)

    # 3) first pullback touch of EMA21 after that
    touch_pos = None
    for pos in range(cross_pos + 1, len(df)):
        e = ema21.iloc[pos]
        if away:
            touched = df["Low"].iloc[pos] <= e if bull else df["High"].iloc[pos] >= e
            if touched:
                touch_pos = pos
                break
        c = close.iloc[pos]
        if (c > e) if bull else (c < e):
            away = True

    if touch_pos is None:
        print(f"[{tf}] last cross {direction} at {cross_ts:%d %b %H:%M} UTC, waiting for pullback touch")
        return
    touch_close_utc = df.index[touch_pos] + timedelta(minutes=cfg["minutes"])
    age_min = (datetime.now(timezone.utc) - touch_close_utc).total_seconds() / 60
    if age_min > MAX_ALERT_AGE_MIN:
        print(f"[{tf}] touch found but too old ({age_min:.0f} min), skipped")
        return

    touch_close = (df.index[touch_pos] + timedelta(minutes=cfg["minutes"])).astimezone(IST)
    cross_time = (cross_ts + timedelta(minutes=cfg["minutes"])).astimezone(IST)
    icon = "🟢" if bull else "🔴"
    side = "above" if bull else "below"
    msg = (
        f"{icon} GOLD {tf} {direction} PULLBACK\n"
        f"EMA21 crossed {side} EMA55 at {cross_time:%d %b %H:%M} IST,\n"
        f"price has now touched EMA21.\n"
        f"Touch candle close: {touch_close:%d %b %H:%M} IST\n"
        f"Price: {close.iloc[touch_pos]:.2f} | EMA21: {ema21.iloc[touch_pos]:.2f}"
    )
    send_telegram(msg)
    state[key] = cross_ts.isoformat()
    print("ALERT:", msg.replace("\n", " | "))


def main() -> None:
    if "--test" in sys.argv:
        send_telegram("✅ Test: Gold EMA 21/55 pullback alert bot is working.")
        return

    state = load_state()
    for tf, cfg in TIMEFRAMES.items():
        try:
            check_timeframe(tf, cfg, state)
        except Exception as ex:  # one failing timeframe shouldn't stop the rest
            print(f"[{tf}] error: {ex}")
    save_state(state)


if __name__ == "__main__":
    main()
