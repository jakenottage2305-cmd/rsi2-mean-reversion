"""
convert_dukascopy.py - turn a Dukascopy historical-data CSV into the format the
backtest expects (datetime,open,high,low,close; 1h bars; UTC).

On Dukascopy's Historical Data Export page choose:
    instrument : USA500.IDX/USD   (S&P 500 index CFD)
    timeframe  : 1 Hour
    price type : Bid
    time zone  : GMT / UTC
    format     : CSV
and download in chunks if the tool limits the date range per file.

USAGE (Spyder console)
    %run convert_dukascopy.py usa500_h1.csv sp500_dukas_1h.csv
    %run convert_dukascopy.py part1.csv part2.csv part3.csv sp500_dukas_1h.csv   # several chunks

The LAST name is the output file; everything before it is an input chunk.
"""
import sys

import pandas as pd


def parse_times(s):
    try:  # Dukascopy style: 31.12.2014 23:00:00.000
        return pd.to_datetime(s, format="%d.%m.%Y %H:%M:%S.%f")
    except (ValueError, TypeError):
        return pd.to_datetime(s, dayfirst=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: %run convert_dukascopy.py input.csv [more.csv ...] output.csv")
    *sources, out = sys.argv[1:]

    frames = []
    for src in sources:
        d = pd.read_csv(src).iloc[:, :5]          # time, open, high, low, close
        d.columns = ["datetime", "open", "high", "low", "close"]
        d["datetime"] = parse_times(d["datetime"])
        frames.append(d)
    df = pd.concat(frames).set_index("datetime").sort_index().astype(float)
    df = df[~df.index.duplicated()].dropna()

    n_before = len(df)
    flat = (df["high"] == df["low"])               # no-trade hours show as flat bars
    df = df[~flat]
    df.index.name = "datetime"
    df.to_csv(out)

    print(f"Saved {len(df)} bars -> {out}  (dropped {n_before - len(df)} flat/no-trade bars)")
    print(f"From {df.index[0]} to {df.index[-1]}")
    print(f"Median close {df['close'].median():.2f} - sanity-check this against the real index level.")
    print("A different scale is fine for backtesting (only returns matter), but confirm it is consistent.")
