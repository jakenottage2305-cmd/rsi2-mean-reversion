import sys
import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "sp500_dukas_1h.csv"

# ---- frozen parameters: do not tune these to the results ----
RSI_N, ENTRY, TREND_N, EXIT_N, MAX_HOLD = 2, 10, 200, 5, 10
COST_BPS = 1.5
SPLIT = pd.Timestamp("2021-01-01", tz="UTC")
MIN_BARS_PER_DAY = 6          # drop partial days (holidays, feed gaps)
# --------------------------------------------------------------

h = pd.read_csv(path).iloc[:, :5]
h.columns = ["datetime", "open", "high", "low", "close"]
h["datetime"] = pd.to_datetime(h["datetime"], utc=True)
h = h.set_index("datetime").sort_index()

g = h.resample("1D")
d = g.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
d["n"] = g["close"].count()
d = d[d["n"] >= MIN_BARS_PER_DAY].drop(columns="n").dropna()
print(f"{len(d)} daily bars, {d.index[0].date()} -> {d.index[-1].date()}")


def rsi(c, n):
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def backtest(d, entry=ENTRY):
    c, o = d["close"], d["open"].values
    sig_in = ((rsi(c, RSI_N) < entry) & (c > c.rolling(TREND_N).mean())).values
    sig_out = (c > c.rolling(EXIT_N).mean()).values
    n, i, rows = len(d), 0, []
    while i < n - 1:
        if not sig_in[i]:
            i += 1
            continue
        e = i + 1                              # enter next open
        j = e
        while j < n - 1 and not (sig_out[j] or (j - e + 1) >= MAX_HOLD):
            j += 1
        x = min(j + 1, n - 1)                  # exit at next open
        gross = o[x] / o[e] - 1
        rows.append((d.index[e], x - e, gross, gross - 2 * COST_BPS / 1e4))
        i = x
    return pd.DataFrame(rows, columns=["entry", "days", "gross", "net"])


def summarize(t, label):
    if len(t) < 2:
        print(f"{label:<14} trades={len(t)}")
        return
    r = t["net"]
    tstat = r.mean() / (r.std() / np.sqrt(len(r)))
    pf = r[r > 0].sum() / -r[r < 0].sum() if (r < 0).any() else np.inf
    print(f"{label:<14} trades={len(t):4d} win={np.mean(r > 0):.2f} "
          f"avg={r.mean()*1e4:6.1f}bps PF={pf:.2f} t={tstat:5.2f} "
          f"avg_days={t['days'].mean():.1f}")


t = backtest(d)
print(f"\nFrozen config: RSI({RSI_N})<{ENTRY}, above {TREND_N}d MA, "
      f"exit >{EXIT_N}d MA or {MAX_HOLD}d, cost {COST_BPS} bps/side\n")
summarize(t, "full")
summarize(t[t.entry < SPLIT], "in-sample")
summarize(t[t.entry >= SPLIT], "out-of-sample")

# Benchmark: is the per-day return better than simply being long?
oo = d["open"].pct_change().shift(-1).dropna()      # open-to-open daily return
strat_per_day = t["gross"].sum() / t["days"].sum()
print(f"\nGross return per day in market: {strat_per_day*1e4:.1f} bps")
print(f"Unconditional avg daily return: {oo.mean()*1e4:.1f} bps")
print(f"Time in market: {t['days'].sum() / len(d):.0%}")

# Plateau check only (not for picking a threshold)
print("\nNeighbour thresholds (plateau check, do not select from this):")
for thr in (5, 10, 15, 20):
    tt = backtest(d, entry=thr)
    summarize(tt, f"RSI<{thr} full")
    summarize(tt[tt.entry >= SPLIT], f"RSI<{thr} OOS")

# ======================= robustness checks =======================
t["year"] = t["entry"].dt.year
print("\nBy year (net):")
print(t.groupby("year")["net"].agg(
    trades="count",
    avg_bps=lambda r: r.mean() * 1e4,
    total_pct=lambda r: r.sum() * 100).round(1))

r = t["net"].sort_values()
print(f"\nAvg net bps, all trades: {r.mean()*1e4:.1f} | "
      f"without best 5: {r.iloc[:-5].mean()*1e4:.1f}")

# Conditional baseline: random entries on days above the 200d MA, same hold
c, o = d["close"], d["open"].values
above = (c > c.rolling(TREND_N).mean()).values
hold = int(round(t["days"].mean()))
cand = np.where(above)[0]
cand = cand[cand < len(d) - hold - 2]
rng = np.random.default_rng(0)
sims = []
for _ in range(5000):
    e = rng.choice(cand, size=len(t), replace=False) + 1
    sims.append((o[e + hold] / o[e] - 1 - 2 * COST_BPS / 1e4).mean())
sims = np.array(sims)
print(f"\nRandom uptrend entries, {hold}-day hold: avg {sims.mean()*1e4:.1f} bps, "
      f"95th pct {np.percentile(sims, 95)*1e4:.1f} bps")
print(f"Strategy avg {t['net'].mean()*1e4:.1f} bps | "
      f"share of random runs that beat it: {(sims >= t['net'].mean()).mean():.1%}")
