"""
lawi/ict2022.py - ICT 2022 Mentorship Model: finds Entry / Stop-Loss / Take-Profit setups.

Model (all times are New York time):
  1. Daily bias   : yesterday's daily candle (direction + where it closed in its range).
                    bullish -> only LONGS, bearish -> only SHORTS, neutral -> no trade.
  2. Liquidity    : pools = previous-day high/low (PDH/PDL) and the high/low of the
                    `pool_hours` before the window opens (Asian range before London,
                    London range before NY).
  3. Sweep        : inside a trade window, price takes a pool
                    (high sweep -> look for SHORT, low sweep -> look for LONG).
  4. MSS          : a candle CLOSES through the last swing low (short) / swing high (long)
                    that existed before the sweep  = Market Structure Shift.
  5. FVG entry    : the most recent Fair Value Gap left by the displacement leg.
                    Entry = limit order inside that gap (entry_frac, 0.5 = midpoint).
  6. Stop-loss    : beyond the sweep extreme (+ a small ATR buffer).
  7. Take-profit  : nearest opposite liquidity pool that gives at least `min_rr`.

Public API used by ict_entries.py:
    Config, prep(raw_ohlc_df, cfg), find_setups(prepped_df, cfg)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time, datetime

import numpy as np
import pandas as pd


@dataclass
class Config:
    tz: str = "America/New_York"
    # trade windows (NY time). Default = NY open for index futures / indices.
    windows: tuple = ((time(9, 30), time(11, 0)),)
    flat_time: time = time(15, 45)      # unfilled orders expire / open trades are closed here
    pool_hours: float = 6.0             # hours before a window used to build its liquidity range
    max_bars_to_mss: int = 18           # sweep -> MSS must happen within this many bars (5m -> 90 min)
    min_rr: float = 1.5                 # skip setups whose nearest target is less than this R
    entry_frac: float = 0.5             # 0.5 = middle of the FVG, 1.0 = far edge (deeper retrace)
    stop_buffer_atr: float = 0.1        # stop = sweep extreme +/- this * ATR
    min_fvg_atr: float = 0.1            # ignore tiny gaps
    min_risk_atr: float = 0.3           # ignore setups with a ridiculously tight stop
    swing_k: int = 2                    # fractal width for swing highs/lows
    trade_neutral: bool = False         # True = also trade when daily bias is neutral


# ----------------------------------------------------------------------------- helpers

def _fractals(H: np.ndarray, L: np.ndarray, k: int = 2):
    """Boolean arrays of swing highs / lows (confirmed k bars after they form)."""
    n = len(H)
    sh = np.zeros(n, bool)
    sl = np.zeros(n, bool)
    for i in range(k, n - k):
        if all(H[i] > H[i - m] and H[i] > H[i + m] for m in range(1, k + 1)):
            sh[i] = True
        if all(L[i] < L[i - m] and L[i] < L[i + m] for m in range(1, k + 1)):
            sl[i] = True
    return sh, sl


def prep(raw: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Convert to NY time and add: tday, atr, pdh, pdl, bias."""
    cfg = cfg or Config()
    df = raw[["open", "high", "low", "close"]].astype(float).dropna().copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    df.index = idx.tz_convert(cfg.tz)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # trading day rolls at 17:00 NY (forex/futures convention)
    df["tday"] = (df.index + pd.Timedelta(hours=7)).date

    daily = df.groupby("tday").agg(open=("open", "first"), high=("high", "max"),
                                   low=("low", "min"), close=("close", "last"))
    prev = daily.shift(1)
    rng = (prev["high"] - prev["low"]).replace(0, np.nan)
    pos = (prev["close"] - prev["low"]) / rng
    bias = pd.Series("neutral", index=prev.index, dtype=object)
    bias[(prev["close"] > prev["open"]) & (pos >= 0.5)] = "bullish"
    bias[(prev["close"] < prev["open"]) & (pos < 0.5)] = "bearish"

    df["pdh"] = df["tday"].map(prev["high"])
    df["pdl"] = df["tday"].map(prev["low"])
    df["bias"] = df["tday"].map(bias)

    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14, min_periods=1).mean()
    return df


def _simulate(side, entry, stop, target, start_i, H, L, C, idx, flat_time):
    """Walk forward from the bar after confirmation. Returns (outcome, r_multiple)."""
    risk = abs(stop - entry)
    rr = abs(target - entry) / risk
    n = len(H)
    flat_ts = idx[start_i].normalize() + pd.Timedelta(hours=flat_time.hour, minutes=flat_time.minute)
    filled = False
    for j in range(start_i + 1, n):
        if idx[j] >= flat_ts:
            if not filled:
                return "expired", 0.0
            r = (entry - C[j - 1]) / risk if side == "short" else (C[j - 1] - entry) / risk
            return "timeout", round(float(r), 2)
        if side == "short":
            if not filled:
                if H[j] >= entry:
                    filled = True
                    if H[j] >= stop:                      # filled and stopped same bar (conservative)
                        return "loss", -1.0
                    if L[j] <= target:
                        return "win", round(rr, 2)
                elif L[j] <= target:                      # target reached without us getting in
                    return "cancelled", 0.0
            else:
                if H[j] >= stop:
                    return "loss", -1.0
                if L[j] <= target:
                    return "win", round(rr, 2)
        else:
            if not filled:
                if L[j] <= entry:
                    filled = True
                    if L[j] <= stop:
                        return "loss", -1.0
                    if H[j] >= target:
                        return "win", round(rr, 2)
                elif H[j] >= target:
                    return "cancelled", 0.0
            else:
                if L[j] <= stop:
                    return "loss", -1.0
                if H[j] >= target:
                    return "win", round(rr, 2)
    return ("open", 0.0) if filled else ("pending", 0.0)


def find_setups(df: pd.DataFrame, cfg: Config | None = None) -> list[dict]:
    """
    Scan a prepped dataframe and return every ICT 2022 setup found.
    Each setup: date, time (MSS candle), side, entry, stop, target, rr, bias, window,
                sweep, fvg, outcome, r
    outcome: pending (limit not filled yet) | open | win | loss | cancelled | expired | timeout
    """
    cfg = cfg or Config()
    if len(df) < 30:
        return []

    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    C = df["close"].to_numpy(float)
    ATR = df["atr"].to_numpy(float)
    idx = df.index
    n = len(df)
    sw_hi, sw_lo = _fractals(H, L, cfg.swing_k)

    dates = np.array(idx.date)
    tod = [t for t in idx.time]
    setups: list[dict] = []

    def swing_level(side: str, sweep_i: int) -> float | None:
        """Last confirmed swing low (short) / high (long) before the sweep candle."""
        lo_bound = max(0, sweep_i - 60)
        arr = sw_lo if side == "short" else sw_hi
        for j in range(sweep_i - cfg.swing_k, lo_bound - 1, -1):
            if j >= 0 and arr[j]:
                return float(L[j] if side == "short" else H[j])
        a = max(0, sweep_i - 12)
        if sweep_i - a < 3:
            return None
        return float(L[a:sweep_i].min() if side == "short" else H[a:sweep_i].max())

    for d in sorted(set(dates)):
        for (w_start, w_end) in cfg.windows:
            in_win = np.array([(w_start <= t < w_end) for t in tod]) & (dates == d)
            pos = np.where(in_win)[0]
            if len(pos) < 6:
                continue
            first = int(pos[0])
            bias = df["bias"].iat[first]
            if bias == "neutral" and not cfg.trade_neutral:
                continue

            start_ts = idx[first].normalize() + pd.Timedelta(hours=w_start.hour, minutes=w_start.minute)
            lo_i = int(idx.searchsorted(start_ts - pd.Timedelta(hours=cfg.pool_hours)))
            hi_i = int(idx.searchsorted(start_ts))

            bsl, ssl = {}, {}                     # buy-side / sell-side liquidity pools
            pdh, pdl = df["pdh"].iat[first], df["pdl"].iat[first]
            if np.isfinite(pdh):
                bsl["PDH"] = float(pdh)
            if np.isfinite(pdl):
                ssl["PDL"] = float(pdl)
            if hi_i - lo_i >= 6:
                bsl["PRE-H"] = float(H[lo_i:hi_i].max())
                ssl["PRE-L"] = float(L[lo_i:hi_i].min())
            if not bsl or not ssl:
                continue

            can_short = bias in ("bearish",) or cfg.trade_neutral
            can_long = bias in ("bullish",) or cfg.trade_neutral
            label = f"{w_start:%H:%M}-{w_end:%H:%M}"

            state = None
            used: set[str] = set()
            done = False

            for i in pos:
                i = int(i)
                if done:
                    break
                if state is None:
                    up = [nm for nm, lv in bsl.items() if H[i] > lv and nm not in used]
                    dn = [nm for nm, lv in ssl.items() if L[i] < lv and nm not in used]
                    if up and not dn and can_short:
                        lvl = swing_level("short", i)
                        if lvl is not None:
                            state = dict(side="short", i=i, ext=H[i], name=up[0], lvl=lvl)
                    elif dn and not up and can_long:
                        lvl = swing_level("long", i)
                        if lvl is not None:
                            state = dict(side="long", i=i, ext=L[i], name=dn[0], lvl=lvl)
                    continue

                s = state
                side = s["side"]
                s["ext"] = max(s["ext"], H[i]) if side == "short" else min(s["ext"], L[i])

                if i - s["i"] > cfg.max_bars_to_mss:
                    used.add(s["name"])
                    state = None
                    continue

                mss = (C[i] < s["lvl"]) if side == "short" else (C[i] > s["lvl"])
                if not mss:
                    continue

                # ---- Fair Value Gap left by the displacement leg (sweep..MSS candle)
                atr = ATR[i] if np.isfinite(ATR[i]) and ATR[i] > 0 else (H[i] - L[i])
                fvg = None
                for k in range(i, s["i"], -1):
                    if k - 2 < 0:
                        break
                    if side == "short" and H[k] < L[k - 2] and (L[k - 2] - H[k]) >= cfg.min_fvg_atr * atr:
                        fvg = (H[k], L[k - 2])           # (bottom, top)
                        break
                    if side == "long" and L[k] > H[k - 2] and (L[k] - H[k - 2]) >= cfg.min_fvg_atr * atr:
                        fvg = (H[k - 2], L[k])
                        break
                if fvg is None:
                    used.add(s["name"])
                    state = None
                    continue

                bot, top = fvg
                buf = cfg.stop_buffer_atr * atr
                if side == "short":
                    entry = bot + cfg.entry_frac * (top - bot)
                    stop = s["ext"] + buf
                    risk = stop - entry
                    cands = sorted([lv for lv in ssl.values() if lv < entry], reverse=True)
                else:
                    entry = top - cfg.entry_frac * (top - bot)
                    stop = s["ext"] - buf
                    risk = entry - stop
                    cands = sorted([lv for lv in bsl.values() if lv > entry])

                if risk <= 0 or risk < cfg.min_risk_atr * atr:
                    used.add(s["name"])
                    state = None
                    continue

                target = None
                for lv in cands:
                    if abs(lv - entry) / risk >= cfg.min_rr:
                        target = lv
                        break
                if target is None:
                    used.add(s["name"])
                    state = None
                    continue

                outcome, r = _simulate(side, entry, stop, target, i, H, L, C, idx, cfg.flat_time)
                setups.append(dict(
                    date=d, time=idx[i], side=side,
                    entry=float(entry), stop=float(stop), target=float(target),
                    rr=float(abs(target - entry) / risk), bias=bias.upper(), window=label,
                    sweep=s["name"], fvg=(float(bot), float(top)), outcome=outcome, r=r,
                ))
                done = True                              # max one setup per window per day

    setups.sort(key=lambda x: x["time"])
    return setups
