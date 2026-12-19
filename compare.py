"""
compare.py - run A (ADX high), B (ADX low) and a no-ADX baseline side by side.

In the Spyder console:
    %run compare.py                          # synthetic smoke test
    %run compare.py sp500_1h.csv             # exit at the middle band, all hours
    %run compare.py sp500_1h.csv rr          # fixed 2.5 reward:risk exit (matches live)
    %run compare.py sp500_1h.csv rr rth      # ...and only enter during US regular hours
    %run compare.py sp500_1h.csv mid rth     # middle-band exit, US regular hours only

Edit the CONFIG block below to change settings. Change ONE thing at a time.
Rows per strategy: full sample, 70/30 in-sample / out-of-sample, plus long-only
and short-only views of the full sample.
"""
import sys

import pandas as pd

import strategy_a
import strategy_b
from common import backtest, build_features, load_ohlc, make_synthetic, summarize

# ----------------------------------------------------------------------------
# CONFIG - edit here
# ----------------------------------------------------------------------------
FEATURES = dict(bb_n=20, bb_k=2.0, rsi_n=14, adx_n=14)  # try bb_k=2.5 for stricter entries
BT = dict(
    stop_atr=2.0,        # stop distance in ATRs (try 1.5 / 2 / 3)
    max_hold=48,         # time stop in 1h bars (try 12 / 24 / 48)
    cost_bps=1.0,        # per SIDE. ~1 for ES/NQ/YM, ~1.5 for RTY, higher for palladium
    exit_mode="mid",     # "mid" = back to middle band, "rr" = fixed reward:risk
    rr=2.5,              # reward:risk multiple when exit_mode == "rr"
    session=None,        # None = all hours, or ("09:00", "16:00") = US regular hours (ET)
)
SPLIT = 0.70             # chronological in-sample fraction
RTH = ("09:00", "16:00")

# Optional command-line switches (see docstring)
args = sys.argv[1:]
if "rr" in args:
    BT["exit_mode"] = "rr"
if "mid" in args:
    BT["exit_mode"] = "mid"
if "rth" in args:
    BT["session"] = RTH
paths = [a for a in args if a not in ("rr", "mid", "rth")]


def baseline(f):
    """No ADX filter. Uses the same RSI levels as strategy A so the comparison is fair."""
    lo, hi = strategy_a.PARAMS["rsi_lo"], strategy_a.PARAMS["rsi_hi"]
    long_sig = (f["close"] < f["lower"]) & (f["rsi"] < lo)
    short_sig = (f["close"] > f["upper"]) & (f["rsi"] > hi)
    return long_sig, short_sig


VARIANTS = {
    "A: ADX high (trend)": strategy_a.signals,
    "B: ADX low (range)": strategy_b.signals,
    "C: no ADX filter": baseline,
}

if __name__ == "__main__":
    df = load_ohlc(paths[0]) if paths else make_synthetic()
    f = build_features(df, **FEATURES)
    cut = df.index[int(len(df) * SPLIT)]

    rows, all_trades = {}, {}
    for name, fn in VARIANTS.items():
        long_sig, short_sig = fn(f)
        t = backtest(f, long_sig, short_sig, **BT)
        all_trades[name] = t
        rows[(name, "full")] = summarize(t)
        rows[(name, "in-sample")] = summarize(t[t["entry_time"] < cut])
        rows[(name, "out-of-sample")] = summarize(t[t["entry_time"] >= cut])
        rows[(name, "long only")] = summarize(t[t["side"] == 1])
        rows[(name, "short only")] = summarize(t[t["side"] == -1])

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(f"Source: {paths[0] if paths else 'synthetic data'}")
    print(f"Features: {FEATURES}")
    print(f"Backtest: {BT}\n")
    print(pd.DataFrame(rows).T.round(3))
    print(f"\nOut-of-sample starts {cut}. Treat results with < ~100 trades or |t| < 2 as noise.")

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))
        for name, t in all_trades.items():
            if len(t):
                ((1 + t.set_index("exit_time")["ret"]).cumprod()).plot(ax=ax, label=name)
        ax.axvline(cut, color="grey", ls="--", lw=1)
        ax.set_title("Equity (compounded per-trade returns); dashed = OOS start")
        ax.legend()
        plt.tight_layout()
        plt.savefig("equity_compare.png", dpi=120)
        print("Saved equity_compare.png")
    except ImportError:
        pass
