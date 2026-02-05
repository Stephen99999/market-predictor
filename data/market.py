import requests
import pandas as pd
import time
from config import SYMBOL, INTERVAL, START_DATE, END_DATE

BINANCE_URL = "https://api.binance.com/api/v3/klines"


def fetch_ohlcv():
    start_ts = int(pd.Timestamp(START_DATE).timestamp() * 1000)
    end_ts = int(pd.Timestamp(END_DATE).timestamp() * 1000)

    all_rows = []

    while start_ts < end_ts:
        params = {
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "startTime": start_ts,
            "limit": 1000
        }

        data = requests.get(BINANCE_URL, params=params).json()
        if not data:
            break

        all_rows.extend(data)
        start_ts = data[-1][0] + 1
        time.sleep(0.1)  # rate-limit safety

    df = pd.DataFrame(all_rows, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "_", "_", "_", "_", "_", "_"
    ])

    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

    # --- FIX START ---
    # 1. Set the index FIRST so 'timestamp' is moved out of the data columns
    df.set_index("timestamp", inplace=True)

    # 2. NOW convert the remaining columns (Open/High/Low/Close/Vol) to float
    df = df.astype(float)
    # --- FIX END ---

    return df.loc[START_DATE:END_DATE]