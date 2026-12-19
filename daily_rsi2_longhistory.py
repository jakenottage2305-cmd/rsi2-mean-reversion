"""
daily_rsi2_longhistory.py - tests the FROZEN baseline and the single candidate
variant (V2: exit when RSI(2) > 70) on long Yahoo daily index history.

Usage (Spyder console, from the project folder):
    %pip install yfinance        # first time only
    %run daily_rsi2_longhistory.py

Downloaded data is cached as yahoo_SP500.csv, yahoo_NASDAQ.csv, yahoo_DAX.csv
(columns: date, close). Delete those files to force a fresh download.
Fills are at the NEXT CLOSE after a signal (old Yahoo 'open' prices are unreliable),
which is one day more conservative than the open-fill used on the Dukascopy data.
"""
import os
import sys
import numpy as np
import pandas as pd

TICKERS = {"SP500": "^GSPC", "NASDAQ": "^NDX", "DAX": "^GDAXI"}
DL_START = "1985-01-01"          # warm-up for the 200d MA before the test window

# ---- frozen parameters (identical to the Dukascopy tests) ----
RSI_N, ENTRY, TREND_N, EXIT_N, MAX_HOLD = 2, 10, 200, 5, 10
RSI_EXIT = 70                    # V2 only
COST_BPS = 1.5
# --------------------------------------------------------------
P1 = ("1990-01-01", "2011-12-31", "1990-2011 (UNTOUCHED)")
P2 = ("2012-01-01", "2024-12-31", "2012-2024 (already seen)")
P3 = ("2025-01-01", "2100-01-01", "2025+ (forward)")

print("""RULES, fixed before running (decided on the 1990-2011 window only):
  BASELINE replicates if, on 1990-2011, avg net > 0 with t >= 2 on at least 2 of 3
    indices AND fewer than 10% of random uptrend entries beat it on the S&P.
  V2 replaces the baseline only if, on 1990-2011, it has a higher avg net bps on at
    least 2 of 3 indices AND its max drawdown is no more than 3 points worse than the
    baseline's on at least 2 of 3. Otherwise keep the baseline.
  Do not change parameters and re-run to fix a failure.
""")


def load(name, ticker):
    cache = f"yahoo_{name}.csv"
    if os.path.exists(cache):
        s = pd.read_csv(cache, index_col=0, parse_dates=True)["close"]
    else:
        try:
            import yfinance as yf
        except ImportError:
            sys.exit("yfinance not installed: run  %pip install yfinance  then retry")
        h = yf.Ticker(ticker).history(start=DL_START, auto_adjust=False)
        if h.empty:
            sys.exit(f"No data returned for {ticker}. Save a CSV named {cache} "
                     f"(columns: date, close) and re-run.")
        s = h["Close"].copy()
        idx = pd.DatetimeIndex(s.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        s.index = idx.normalize()
        s.name = "close"
        s.to_frame().to_csv(cache)
    s = s.dropna()
    s = s[s > 0]
    s = s[~s.index.duplicated()].sort_index()
    return s


def rsi(c, n):
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def backtest(c, dates, cost=COST_BPS, exit_rsi=False):
    s = pd.Series(c, index=dates)
    r = rsi(s, RSI_N).values
    ma = s.rolling(TREND_N).mean().values
    ma_x = s.rolling(EXIT_N).mean().values
    sig_in = (r < ENTRY) & (c > ma)
    sig_out = (r > RSI_EXIT) if exit_rsi else (c > ma_x)
    n, i, rows = len(c), 0, []
    while i < n - 2:
        if not sig_in[i]:
            i += 1
            continue
        e = i + 1                                   # enter at next close
        j = e
        while j < n - 1 and not (sig_out[j] or (j - e + 1) >= MAX_HOLD):
            j += 1
        x = min(j + 1, n - 1)                       # exit at next close
        gross = c[x] / c[e] - 1
        rows.append((dates[e], x - e, gross, gross - 2 * cost / 1e4))
        i = x
    return pd.DataFrame(rows, columns=["entry", "days", "gross", "net"])


def sub(t, p):
    return t[(t.entry >= pd.Timestamp(p[0])) & (t.entry <= pd.Timestamp(p[1]))]


def years_in(p, dates):
    lo = max(pd.Timestamp(p[0]), dates[0])
    hi = min(pd.Timestamp(p[1]), dates[-1])
    return max((hi - lo).days / 365.25, 0.1)


def vstats(t, years):
    n = len(t)
    if n < 2:
        return dict(n=n, avg=np.nan, t=np.nan, cagr=np.nan, dd=np.nan,
                    win=np.nan, pf=np.nan)
    r = t["net"]
    eq = np.concatenate([[1.0], (1 + r).cumprod().values])
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    pf = r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() else np.inf
    return dict(n=n, avg=r.mean() * 1e4, t=r.mean() / (r.std() / np.sqrt(n)),
                cagr=eq[-1] ** (1 / years) - 1, dd=dd, win=(r > 0).mean(), pf=pf)


def line(label, st):
    if st["n"] < 2:
        print(f"{label:<26} trades={st['n']}")
        return
    print(f"{label:<26} trades={st['n']:4d} win={st['win']:.2f} avg={st['avg']:6.1f}bps "
          f"PF={st['pf']:.2f} t={st['t']:5.2f} | CAGR on capital {st['cagr']*100:5.1f}% "
          f"maxDD {st['dd']*100:6.1f}%")


def random_share(c, dates, t1, p, n_sims=5000):
    s = pd.Series(c, index=dates)
    above = (c > s.rolling(TREND_N).mean().values)
    inp = (dates >= pd.Timestamp(p[0])) & (dates <= pd.Timestamp(p[1]))
    hold = max(1, int(round(t1["days"].mean())))
    cand = np.where(above & inp)[0]
    cand = cand[cand < len(c) - hold - 2]
    if len(cand) < len(t1) or len(t1) < 5:
        return None
    rng = np.random.default_rng(0)
    sims = np.array([
        (c[e + hold] / c[e] - 1 - 2 * COST_BPS / 1e4).mean()
        for e in (rng.choice(cand, size=len(t1), replace=False) + 1
                  for _ in range(n_sims))])
    return hold, sims.mean() * 1e4, (sims >= t1["net"].mean()).mean()


res = {}
for name, ticker in TICKERS.items():
    s = load(name, ticker)
    c, dates = s.values, s.index
    big = int((s.pct_change().abs() > 0.10).sum())
    print(f"\n{'=' * 78}\n{name} ({ticker}): {len(s)} daily closes, "
          f"{dates[0].date()} -> {dates[-1].date()} | days with |move|>10%: {big}")
    print("=" * 78)

    tb = backtest(c, dates)
    tv = backtest(c, dates, exit_rsi=True)
    res[name] = {}
    for tag, t in (("BASE", tb), ("V2", tv)):
        for p in (P1, P2, P3):
            line(f"{tag} {p[2]}", vstats(sub(t, p), years_in(p, dates)))
        print()
    res[name]["BASE"] = vstats(sub(tb, P1), years_in(P1, dates))
    res[name]["V2"] = vstats(sub(tv, P1), years_in(P1, dates))

    b1 = sub(tb, P1)
    lo, hi = pd.Timestamp(P1[0]), pd.Timestamp(P1[1])
    seg = s[(s.index >= lo) & (s.index <= hi)]
    bh = (seg.iloc[-1] / seg.iloc[0]) ** (1 / years_in(P1, dates)) - 1
    print(f"Buy & hold price CAGR, 1990-2011: {bh*100:.1f}%")

    for cst in (1.5, 5):
        line(f"BASE 1990-2011 cost {cst}bps",
             vstats(sub(backtest(c, dates, cost=cst), P1), years_in(P1, dates)))

    rs = random_share(c, dates, b1, P1)
    if rs:
        hold, ravg, share = rs
        res[name]["rand_share"] = share
        print(f"Random uptrend entries ({hold}-day hold): avg {ravg:.1f} bps | "
              f"BASE avg {b1['net'].mean()*1e4:.1f} bps | "
              f"share of random runs that beat it: {share:.1%}")

    w = b1.nsmallest(3, "net")
    print("3 worst BASE trades 1990-2011:",
          "; ".join(f"{d.date()} {r*1e4:.0f}bps" for d, r in zip(w.entry, w.net)))

    v1 = sub(tv, P1)
    blk = lambda t: t.groupby(t.entry.dt.year // 5 * 5)["net"]
    eras = pd.DataFrame({
        "base_n": blk(b1).count(), "base_bps": blk(b1).mean() * 1e4,
        "v2_n": blk(v1).count(), "v2_bps": blk(v1).mean() * 1e4}).round(1)
    eras.index.name = "5y block"
    print("\nBy 5-year block (1990-2011 entries):")
    print(eras)

# ------------------------------- verdict -------------------------------
print(f"\n{'=' * 78}\nVERDICT (rules as printed at the top)\n{'=' * 78}")
names = list(TICKERS)
t_ok = [n for n in names if res[n]["BASE"]["avg"] > 0 and res[n]["BASE"]["t"] >= 2]
rand = res.get("SP500", {}).get("rand_share")
print(f"Baseline avg>0 and t>=2 on 1990-2011: {len(t_ok)}/3 {t_ok}")
print(f"S&P random-entry share beating baseline: "
      f"{'n/a' if rand is None else f'{rand:.1%}'}")
base_pass = len(t_ok) >= 2 and rand is not None and rand < 0.10
print("BASELINE REPLICATES:", "YES" if base_pass else "NO")

better = [n for n in names if res[n]["V2"]["avg"] > res[n]["BASE"]["avg"]]
dd_ok = [n for n in names if res[n]["V2"]["dd"] >= res[n]["BASE"]["dd"] - 0.03]
print(f"V2 higher avg bps than baseline: {len(better)}/3 {better}")
print(f"V2 max drawdown within 3 pts of baseline: {len(dd_ok)}/3 {dd_ok}")
print("V2 REPLACES BASELINE:", "YES" if len(better) >= 2 and len(dd_ok) >= 2 else "NO")
