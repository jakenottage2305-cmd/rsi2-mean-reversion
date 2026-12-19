"""
daily_rsi2_v2.py - baseline daily RSI(2) dip-buy plus stress tests and three
pre-declared variants. Usage (Spyder console):
    %run daily_rsi2_v2.py sp500_dukas_1h.csv SP500
The second argument is just a label for the printout.
"""
import sys
import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "sp500_dukas_1h.csv"
LABEL = sys.argv[2] if len(sys.argv) > 2 else path

# ---- frozen parameters: do not tune these to the results ----
RSI_N, ENTRY, TREND_N, EXIT_N, MAX_HOLD = 2, 10, 200, 5, 10
RSI_EXIT = 70            # variant 2
IBS_MAX = 0.3            # variant 1
ATR_N, STOP_ATR = 10, 3.0  # variant 3
COST_BPS = 1.5
SPLIT = pd.Timestamp("2021-01-01", tz="UTC")
MIN_BARS_PER_DAY = 6
# --------------------------------------------------------------


def load_daily(path):
    h = pd.read_csv(path).iloc[:, :5]
    h.columns = ["datetime", "open", "high", "low", "close"]
    h["datetime"] = pd.to_datetime(h["datetime"], utc=True)
    h = h.set_index("datetime").sort_index()
    g = h.resample("1D")
    d = g.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    d["n"] = g["close"].count()
    return d[d["n"] >= MIN_BARS_PER_DAY].drop(columns="n").dropna()


def rsi(c, n):
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(d, n):
    pc = d["close"].shift(1)
    tr = pd.concat([d["high"] - d["low"],
                    (d["high"] - pc).abs(),
                    (d["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


d = load_daily(path)
print(f"[{LABEL}] {len(d)} daily bars, {d.index[0].date()} -> {d.index[-1].date()}")

d["rsi"] = rsi(d["close"], RSI_N)
d["ma_trend"] = d["close"].rolling(TREND_N).mean()
d["ma_exit"] = d["close"].rolling(EXIT_N).mean()
d["ibs"] = (d["close"] - d["low"]) / (d["high"] - d["low"]).replace(0, np.nan)
d["atr"] = atr(d, ATR_N)


def backtest(d, cost=COST_BPS, ibs_max=None, exit_rsi=False, stop_atr=None):
    o, lo, atr_ = d["open"].values, d["low"].values, d["atr"].values
    sig = (d["rsi"] < ENTRY) & (d["close"] > d["ma_trend"])
    if ibs_max is not None:
        sig = sig & (d["ibs"] < ibs_max)
    sig_in = sig.values
    sig_out = ((d["rsi"] > RSI_EXIT) if exit_rsi
               else (d["close"] > d["ma_exit"])).values
    n, i, rows = len(d), 0, []
    while i < n - 1:
        if not sig_in[i]:
            i += 1
            continue
        e = i + 1                                  # enter next open
        entry_px = o[e]
        stop = entry_px - stop_atr * atr_[i] if stop_atr else None
        j, stopped = e, False
        while True:
            if stop is not None and lo[j] <= stop:  # stop hit intraday
                x, px, stopped = j, min(o[j], stop), True
                break
            if sig_out[j] or (j - e + 1) >= MAX_HOLD or j >= n - 1:
                x = min(j + 1, n - 1)               # exit at next open
                px = o[x]
                break
            j += 1
        gross = px / entry_px - 1
        days = max(x - e, 1) if stopped else x - e
        rows.append((d.index[e], days, gross, gross - 2 * cost / 1e4))
        i = x
    return pd.DataFrame(rows, columns=["entry", "days", "gross", "net"])


def summarize(t, label):
    if len(t) < 2:
        print(f"{label:<20} trades={len(t)}")
        return
    r = t["net"]
    tstat = r.mean() / (r.std() / np.sqrt(len(r)))
    pf = r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() else np.inf
    print(f"{label:<20} trades={len(t):4d} win={np.mean(r > 0):.2f} "
          f"avg={r.mean()*1e4:6.1f}bps PF={pf:.2f} t={tstat:5.2f} "
          f"avg_days={t['days'].mean():.1f}")


def risk_stats(t):
    eq = np.concatenate([[1.0], (1 + t["net"]).cumprod().values])
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    yrs = (d.index[-1] - d.index[0]).days / 365.25
    return eq[-1] ** (1 / yrs) - 1, dd


def report(name, t):
    summarize(t, f"{name} full")
    summarize(t[t.entry < SPLIT], f"{name} IS")
    summarize(t[t.entry >= SPLIT], f"{name} OOS")
    if len(t) > 1:
        cagr, dd = risk_stats(t)
        print(f"{'':<20} CAGR on capital {cagr*100:.1f}% | maxDD {dd*100:.1f}% | "
              f"worst trade {t['net'].min()*1e4:.0f} bps | "
              f"time in market {t['days'].sum()/len(d):.0%}")


# ------------------------------ baseline ------------------------------
base = backtest(d)
print(f"\nBASELINE: RSI({RSI_N})<{ENTRY}, above {TREND_N}d MA, exit >{EXIT_N}d MA "
      f"or {MAX_HOLD}d, cost {COST_BPS} bps/side")
print("(on the S&P file this should reproduce 104 trades, avg 33.9 bps)\n")
report("BASE", base)

yrs = (d.index[-1] - d.index[0]).days / 365.25
bh = (d["open"].iloc[-1] / d["open"].iloc[0]) ** (1 / yrs) - 1
print(f"Buy & hold CAGR (price only): {bh*100:.1f}%")

# ----------------------------- stress tests ---------------------------
print("\nCost stress (baseline trades, higher costs):")
for c in (1.5, 3, 5, 8):
    tc = backtest(d, cost=c)
    summarize(tc, f"cost {c} bps full")
    summarize(tc[tc.entry >= SPLIT], f"cost {c} bps OOS")

w = base.nsmallest(5, "net")
w = w.assign(net_bps=(w["net"] * 1e4).round(1))[["entry", "days", "net_bps"]]
print("\n5 worst baseline trades:")
print(w.to_string(index=False))

base["year"] = base["entry"].dt.year
print("\nBy year (baseline, net):")
print(base.groupby("year")["net"].agg(
    trades="count",
    avg_bps=lambda r: r.mean() * 1e4,
    total_pct=lambda r: r.sum() * 100).round(1))

r = base["net"].sort_values()
print(f"\nAvg net bps, all trades: {r.mean()*1e4:.1f} | "
      f"without best 5: {r.iloc[:-5].mean()*1e4:.1f}")

# random-entry baseline: uptrend days only, same hold length
op, cl = d["open"].values, d["close"]
above = (cl > d["ma_trend"]).values
hold = max(1, int(round(base["days"].mean())))
cand = np.where(above)[0]
cand = cand[cand < len(d) - hold - 2]
rng = np.random.default_rng(0)
sims = []
for _ in range(5000):
    e = rng.choice(cand, size=len(base), replace=False) + 1
    sims.append((op[e + hold] / op[e] - 1 - 2 * COST_BPS / 1e4).mean())
sims = np.array(sims)
print(f"\nRandom uptrend entries, {hold}-day hold: avg {sims.mean()*1e4:.1f} bps, "
      f"95th pct {np.percentile(sims, 95)*1e4:.1f} bps")
print(f"Strategy avg {base['net'].mean()*1e4:.1f} bps | "
      f"share of random runs that beat it: {(sims >= base['net'].mean()).mean():.1%}")

# ------------------------ pre-declared variants -----------------------
VARIANTS = {
    "V1 +IBS<0.3":    dict(ibs_max=IBS_MAX),
    "V2 exit RSI>70": dict(exit_rsi=True),
    "V3 3xATR stop":  dict(stop_atr=STOP_ATR),
}
print(f"\nPRE-DECLARED VARIANTS ({len(VARIANTS)} + baseline = "
      f"{len(VARIANTS) + 1} configs tested, each run once):")
for name, kw in VARIANTS.items():
    report(name, backtest(d, **kw))

print("""
DECISION RULE (set before looking): a variant is an improvement only if
  1) its out-of-sample avg beats BASE out-of-sample,
  2) its full-sample |t| >= 2.5 (we tested 4 configs), and
  3) it moves the same way on a second market (Nasdaq 100 / DAX).
Otherwise keep BASE. Do not tweak the numbers above and re-run.""")
