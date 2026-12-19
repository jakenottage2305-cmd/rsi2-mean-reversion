"""
sweep.py - how fragile is the result? Runs a grid of stop distance x reward:risk
for ONE strategy on ONE market and prints the whole grid, not just the best cell.

In the Spyder console:
    %run sweep.py sp500_1h.csv                  # strategy A, cost 1.0 bps per side
    %run sweep.py russell_1h.csv cost=1.5       # tougher cost assumption
    %run sweep.py sp500_1h.csv strat=C          # no-ADX baseline for comparison
    %run sweep.py sp500_1h.csv hold=72 rth      # longer time stop, US regular hours
    %run sweep.py                               # synthetic smoke test

How to read it: look for a broad PLATEAU of positive cells around your chosen
settings (stop 2.0, rr 2.5). One bright cell surrounded by negative ones is a fluke.
Do NOT pick the best cell and trade it - with ~25 cells, the best one is partly luck.
"""
import sys

import numpy as np
import pandas as pd

import strategy_a
import strategy_b
from common import backtest, build_features, load_ohlc, make_synthetic, summarize

RR_GRID = [1.5, 2.0, 2.5, 3.0, 3.5]      # reward:risk multiples (columns)
STOP_GRID = [1.0, 1.5, 2.0, 2.5, 3.0]    # stop distance in ATRs (rows)
SPLIT = 0.70
RTH = ("09:00", "16:00")


def baseline(f):
    lo, hi = strategy_a.PARAMS["rsi_lo"], strategy_a.PARAMS["rsi_hi"]
    return (
        (f["close"] < f["lower"]) & (f["rsi"] < lo),
        (f["close"] > f["upper"]) & (f["rsi"] > hi),
    )


STRATS = {"A": strategy_a.signals, "B": strategy_b.signals, "C": baseline}

# ---- parse arguments ----
args = sys.argv[1:]
kv = dict(a.split("=", 1) for a in args if "=" in a)
flags = [a for a in args if "=" not in a]
path = next((a for a in flags if a not in ("rth",)), None)
strat = kv.get("strat", "A").upper()
cost = float(kv.get("cost", 1.0))
hold = int(kv.get("hold", 48))
session = RTH if "rth" in flags else None

if __name__ == "__main__":
    df = load_ohlc(path) if path else make_synthetic()
    f = build_features(df)
    long_sig, short_sig = STRATS[strat](f)
    cut = df.index[int(len(df) * SPLIT)]

    recs = []
    for stop in STOP_GRID:
        for rr in RR_GRID:
            t = backtest(f, long_sig, short_sig, stop_atr=stop, rr=rr, exit_mode="rr",
                         max_hold=hold, cost_bps=cost, session=session)
            full = summarize(t)
            ins = summarize(t[t["entry_time"] < cut])
            oos = summarize(t[t["entry_time"] >= cut])
            recs.append(dict(
                stop_atr=stop, rr=rr,
                trades=full.get("trades", 0),
                avg_bps=full.get("avg_ret_bps", np.nan),
                t_stat=full.get("t_stat", np.nan),
                pf=full.get("profit_factor", np.nan),
                is_bps=ins.get("avg_ret_bps", np.nan),
                oos_bps=oos.get("avg_ret_bps", np.nan),
            ))
    g = pd.DataFrame(recs)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(f"Source: {path or 'synthetic data'} | strategy {strat} | cost {cost} bps/side | "
          f"max_hold {hold} | session {session or 'all hours'}")
    print("Rows = stop distance (ATRs), columns = reward:risk. Default settings: stop 2.0, rr 2.5\n")

    for col, title, nd in [
        ("avg_bps", "Average return per trade, full sample (bps)", 1),
        ("t_stat", "t-stat, full sample (|t| < 2 = indistinguishable from noise)", 2),
        ("is_bps", "Average return per trade, IN-sample (bps)", 1),
        ("oos_bps", "Average return per trade, OUT-of-sample (bps)", 1),
        ("trades", "Number of trades", 0),
    ]:
        print(title)
        print(g.pivot(index="stop_atr", columns="rr", values=col).round(nd))
        print()

    n = len(g)
    pos_full = (g["avg_bps"] > 0).sum()
    pos_both = ((g["is_bps"] > 0) & (g["oos_bps"] > 0)).sum()
    sig = (g["t_stat"] >= 2).sum()
    print("Stability summary")
    print(f"  Cells with positive full-sample return : {pos_full}/{n}")
    print(f"  Cells positive in BOTH in- and out-of-sample: {pos_both}/{n}")
    print(f"  Cells with t-stat >= 2                 : {sig}/{n}")
    print(f"  Median / worst full-sample avg return  : {g['avg_bps'].median():.1f} / "
          f"{g['avg_bps'].min():.1f} bps")
    print("\nA broad positive plateau is encouraging. A lone bright cell is a fluke, and with "
          f"{n} cells tested, some will look good by chance alone.")

    g.to_csv("sweep_results.csv", index=False)
    print("Saved sweep_results.csv")
