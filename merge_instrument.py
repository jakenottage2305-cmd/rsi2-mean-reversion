"""
merge_instrument.py - merge dukascopy-node yearly CSVs into one hourly file.
Usage (Spyder console, from the project folder):
    %run merge_instrument.py usatech nasdaq_1h.csv
where 'usatech' is the file prefix used in the download (download/usatech_2012.csv ...).
The output has columns datetime,open,high,low,close and feeds daily_rsi2_v2.py directly.
"""
import glob
import sys
import pandas as pd

prefix, out = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f"download/{prefix}_*.csv"))
if not files:
    sys.exit(f"No files matching download/{prefix}_*.csv")
print(f"{len(files)} files found")

frames = []
for f in files:
    try:
        x = pd.read_csv(f)
    except pd.errors.EmptyDataError:
        print(f"SKIPPED (empty file): {f}")
        continue
    if x.empty:
        print(f"SKIPPED (header only): {f}")
        continue
    frames.append(x)
if not frames:
    sys.exit("All files were empty")
print(f"{len(frames)} usable files")
df = pd.concat(frames, ignore_index=True)
df["t"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
df = df.sort_values("t").drop_duplicates("t").reset_index(drop=True)

flat = (df.open == df.high) & (df.high == df.low) & (df.low == df.close)
print(f"dropping {flat.sum()} flat bars")
df = df[~flat].reset_index(drop=True)

gaps = df["t"].diff()
for i in gaps[gaps > pd.Timedelta(days=5)].index:
    print(f"GAP: {df.t[i-1]} -> {df.t[i]}  ({df.close[i-1]:.2f} -> {df.open[i]:.2f})")

print("bars:", len(df), "| first:", df.t.iloc[0], "| last:", df.t.iloc[-1])
print("median close:", round(df.close.median(), 2))

pd.DataFrame({
    "datetime": df["t"].dt.strftime("%Y-%m-%d %H:%M:%S"),
    "open": df.open, "high": df.high, "low": df.low, "close": df.close,
}).to_csv(out, index=False)
print("saved", out)
