import numpy as np


def technical_features(df):
    df = df.copy()

    df["return"] = np.log(df["close"] / df["close"].shift(1))
    df["volatility"] = df["return"].rolling(14).std()

    df["sma_14"] = df["close"].rolling(14).mean()
    df["ema_14"] = df["close"].ewm(span=14).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.rolling(14).mean() / loss.rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + rs))

    return df.dropna()
