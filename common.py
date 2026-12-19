"""
common.py - shared pieces for both ADX variants of the mean reversion test.

Design choices that keep the backtest honest:
  * Signals are read on the CLOSE of a 1h bar; entries fill at the NEXT bar's open.
  * 4h ADX is shifted by one 4h bar before being mapped onto 1h bars, so a 1h bar
    only ever sees a 4h ADX from a COMPLETED 4h candle (no lookahead).
  * Stops are checked intrabar. If stop and target are both inside one bar, the
    stop is assumed to hit first (conservative).
  * Two exit modes:
      "mid" : exit when the close returns to the middle Bollinger band
      "rr"  : fixed reward-to-risk target (e.g. 2.5x the stop distance)
    Both also have a time stop. Band/time exits are decided at the close and
    filled at the next open.
  * Optional session filter: only take NEW entries inside a time window in a
    given timezone (DST handled), e.g. US regular hours.
  * One position at a time, costs charged on both sides.
"""
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------


def load_ohlc(path):
    """CSV: datetime in first column, then open/high/low/close. Expects 1h bars (UTC)."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[["open", "high", "low", "close"]].sort_index()
    return df[~df.index.duplicated()].dropna()


def make_synthetic(n=20000, seed=7):
    """Random-walk 1h data with volatility clustering. Smoke-testing only."""
    rng = np.random.default_rng(seed)
    vol = 0.002 * np.exp(np.cumsum(rng.normal(0, 0.02, n)) * 0.3)
    ret = rng.normal(0, 1, n) * vol
    close = 1000 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 1, n)) * vol * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    idx = pd.date_range("2022-01-03", periods=n, freq="1h")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


# ----------------------------------------------------------------------------
# Indicators (Wilder smoothing, no TA-Lib dependency)
# ----------------------------------------------------------------------------


def _wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close, n=14):
    d = close.diff()
    avg_up = _wilder(d.clip(lower=0), n)
    avg_dn = _wilder(-d.clip(upper=0), n)
    return 100 - 100 / (1 + avg_up / avg_dn)


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1
    ).max(axis=1)
    return _wilder(tr, n)


def adx(df, n=14):
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    plus_di = 100 * _wilder(plus_dm, n) / a
    minus_di = 100 * _wilder(minus_dm, n) / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return _wilder(dx, n)


def build_features(df1h, bb_n=20, bb_k=2.0, rsi_n=14, adx_n=14):
    """Adds Bollinger bands, RSI, ATR, 1h ADX and (lag-safe) 4h ADX to the 1h frame."""
    f = df1h.copy()
    mid = f["close"].rolling(bb_n).mean()
    sd = f["close"].rolling(bb_n).std(ddof=0)
    f["mid"], f["upper"], f["lower"] = mid, mid + bb_k * sd, mid - bb_k * sd
    f["rsi"] = rsi(f["close"], rsi_n)
    f["atr"] = atr(f, 14)
    f["adx1h"] = adx(f, adx_n)

    # NOTE: 4h bins start at 00:00 UTC by default. If you want them to match your
    # charting platform's session, pass origin=... to resample.
    h4 = (
        df1h.resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    adx4 = adx(h4, adx_n).shift(1)  # only completed 4h candles are visible
    f["adx4h"] = adx4.reindex(f.index, method="ffill")
    return f


# ----------------------------------------------------------------------------
# Session filter
# ----------------------------------------------------------------------------


def session_mask(index, start="09:00", end="16:00", tz="America/New_York"):
    """
    True for bars whose START time falls in [start, end) in timezone tz.
    The index is assumed to be UTC (as written by download_data.py).
    DST is handled by converting to the local timezone first.
    """
    idx = index.tz_localize("UTC") if index.tz is None else index
    local = idx.tz_convert(tz)
    mins = local.hour * 60 + local.minute
    s = int(start[:2]) * 60 + int(start[3:])
    e = int(end[:2]) * 60 + int(end[3:])
    return np.asarray((mins >= s) & (mins < e))


# ----------------------------------------------------------------------------
# Backtest engine
# ----------------------------------------------------------------------------

COLS = ["entry_time", "exit_time", "side", "entry", "exit", "bars", "reason", "ret"]


def _trade(idx, i_in, i_out, side, px_in, px_out, cost, reason):
    return dict(
        entry_time=idx[i_in],
        exit_time=idx[i_out],
        side=side,
        entry=px_in,
        exit=px_out,
        bars=i_out - i_in,
        reason=reason,
        ret=side * (px_out / px_in - 1) - cost,
    )


def backtest(
    f,
    long_sig,
    short_sig,
    stop_atr=2.0,
    max_hold=48,
    cost_bps=2.0,
    exit_mode="mid",
    rr=2.5,
    session=None,
):
    """
    f          : feature frame from build_features
    long_sig   : boolean Series, True on the bar CLOSE where a long signal fires
    short_sig  : same for shorts
    stop_atr   : stop distance in ATRs (ATR taken at the signal bar)
    max_hold   : time stop in 1h bars
    cost_bps   : cost per SIDE in basis points (spread + slippage + commission)
    exit_mode  : "mid" (back to middle band) or "rr" (fixed reward:risk target)
    rr         : reward-to-risk multiple used when exit_mode == "rr"
    session    : None, or (start, end) like ("09:00", "16:00") in US/Eastern time;
                 new entries are only allowed when the signal bar starts in that window
    """
    if exit_mode not in ("mid", "rr"):
        raise ValueError("exit_mode must be 'mid' or 'rr'")

    idx = f.index
    o, h, l, c = (f[k].to_numpy() for k in ("open", "high", "low", "close"))
    mid, atr_ = f["mid"].to_numpy(), f["atr"].to_numpy()
    ls = long_sig.to_numpy(dtype=bool)
    ss = short_sig.to_numpy(dtype=bool)
    if session is not None:
        ok = session_mask(idx, *session)
        ls, ss = ls & ok, ss & ok
    cost = 2 * cost_bps / 1e4

    trades = []
    pos, entry_px, stop, target, entry_i = 0, 0.0, 0.0, 0.0, 0
    pend_entry, pend_atr, pend_exit, pend_reason = 0, 0.0, False, ""

    for i in range(len(f)):
        # 1) fill pending exit at this open
        if pos != 0 and pend_exit:
            trades.append(_trade(idx, entry_i, i, pos, entry_px, o[i], cost, pend_reason))
            pos, pend_exit = 0, False

        # 2) fill pending entry at this open
        if pos == 0 and pend_entry != 0:
            pos, entry_px, entry_i = pend_entry, o[i], i
            dist = stop_atr * pend_atr
            stop = entry_px - pos * dist
            target = entry_px + pos * rr * dist
        pend_entry = 0

        # 3) manage open position during this bar
        if pos != 0:
            hit_stop = (pos == 1 and l[i] <= stop) or (pos == -1 and h[i] >= stop)
            hit_target = exit_mode == "rr" and (
                (pos == 1 and h[i] >= target) or (pos == -1 and l[i] <= target)
            )
            if hit_stop:  # checked first: conservative if both are in the same bar
                px = min(o[i], stop) if pos == 1 else max(o[i], stop)  # gap-aware
                trades.append(_trade(idx, entry_i, i, pos, entry_px, px, cost, "stop"))
                pos = 0
            elif hit_target:
                px = max(o[i], target) if pos == 1 else min(o[i], target)
                trades.append(_trade(idx, entry_i, i, pos, entry_px, px, cost, "target"))
                pos = 0
            elif exit_mode == "mid" and (
                (pos == 1 and c[i] >= mid[i]) or (pos == -1 and c[i] <= mid[i])
            ):
                pend_exit, pend_reason = True, "target"
            elif i - entry_i >= max_hold:
                pend_exit, pend_reason = True, "time"

        # 4) look for a new signal at this close (only if flat)
        if pos == 0:
            if ls[i]:
                pend_entry, pend_atr = 1, atr_[i]
            elif ss[i]:
                pend_entry, pend_atr = -1, atr_[i]

    if pos != 0:
        trades.append(_trade(idx, entry_i, len(f) - 1, pos, entry_px, c[-1], cost, "end"))
    return pd.DataFrame(trades, columns=COLS)


# ----------------------------------------------------------------------------
# Stats
# ----------------------------------------------------------------------------


def summarize(t):
    if t is None or len(t) == 0:
        return dict(trades=0)
    r = t["ret"]
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    eq = (1 + r).cumprod()
    n = len(r)
    t_stat = r.mean() / (r.std(ddof=1) / np.sqrt(n)) if n > 1 and r.std(ddof=1) > 0 else np.nan
    return dict(
        trades=n,
        win_rate=(r > 0).mean(),
        avg_ret_bps=r.mean() * 1e4,
        profit_factor=gains / losses if losses > 0 else np.inf,
        total_return=eq.iloc[-1] - 1,
        max_drawdown=(eq / eq.cummax() - 1).min(),
        avg_bars=t["bars"].mean(),
        t_stat=t_stat,  # |t| < 2 means the average edge isn't distinguishable from noise
    )


def run_strategy(df1h, signal_fn, feature_kwargs=None, **bt_kwargs):
    f = build_features(df1h, **(feature_kwargs or {}))
    long_sig, short_sig = signal_fn(f)
    trades = backtest(f, long_sig, short_sig, **bt_kwargs)
    return trades, f
