"""
ict_entries.py - LAWI bridge: scans today's intraday bars with the ICT 2022 model
(lawi/ict2022.py) and sends any NEW entry setups (Entry / SL / TP) to Telegram.

Run:  python ict_entries.py                       -> print only
      python ict_entries.py --telegram            -> also send to Telegram
      python ict_entries.py --telegram --lookback 15
--lookback = only alert setups confirmed in the last N minutes (match how often you run it,
so the same setup is not sent twice).
"""
import argparse
import os
from datetime import time

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from lawi.ict2022 import Config, prep, find_setups

load_dotenv()

# name: (Yahoo ticker, market type, decimals)
SYMBOLS = {
    "Gold (XAUUSD)": ("GC=F", "forex", 2),
    "GBP/USD":       ("GBPUSD=X", "forex", 5),
    "S&P 500":       ("^GSPC", "index", 2),
    "US30":          ("^DJI", "index", 1),
}


def config_for(market: str) -> Config:
    cfg = Config()
    if market == "forex":
        cfg.windows = ((time(2, 0), time(5, 0)), (time(7, 0), time(10, 0)))   # London open, NY
        cfg.flat_time = time(11, 0)
    return cfg


def get_bars(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="7d", interval="5m", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    return df


def scan(lookback_min: int) -> list[str]:
    msgs = []
    for name, (ticker, market, dp) in SYMBOLS.items():
        try:
            raw = get_bars(ticker)
        except Exception as e:
            print(f"{name}: download failed ({e})"); continue
        if raw.empty:
            print(f"{name}: no data"); continue
        cfg = config_for(market)
        df = prep(raw, cfg)
        now = df.index[-1]
        # fresh = confirmed in the last N minutes, and still tradable (limit not yet cancelled/stopped)
        fresh = [s for s in find_setups(df, cfg)
                 if s["date"] == now.date()
                 and 0 <= (now - s["time"]).total_seconds() < lookback_min * 60
                 and s["outcome"] in ("pending", "open")]
        if not fresh:
            print(f"{name}: no new ICT 2022 setup"); continue
        for s in fresh:
            arrow = "🔴 SHORT" if s["side"] == "short" else "🟢 LONG"
            msgs.append(
                f"⚡ LAWI ICT 2022 Entry\n"
                f"{arrow} {name}\n"
                f"Entry: {s['entry']:.{dp}f} (limit at FVG)\n"
                f"SL: {s['stop']:.{dp}f}\n"
                f"TP: {s['target']:.{dp}f}\n"
                f"RR: 1:{s['rr']:.1f}\n"
                f"Daily bias: {s['bias']} | Window: {s['window']} NY\n"
                f"Confluence: {s['sweep']} sweep + MSS + FVG\n"
                f"Setup time: {s['time']:%H:%M} NY\n"
                f"Manage: 50% to TP -> cut stop risk 25%, 75% -> break-even. Risk 1%."
            )
    return msgs


def send_telegram(text: str):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Missing TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID"); return
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text}, timeout=20)
    print("Telegram:", r.status_code)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("--lookback", type=int, default=15)
    a = ap.parse_args()
    for m in scan(a.lookback):
        print("\n" + m)
        if a.telegram:
            send_telegram(m)
