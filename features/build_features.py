from data.market import fetch_ohlcv
from data.macro import fetch_macro
from data.news import build_gdelt_sentiment
from features.technical import technical_features


def build_feature_matrix():
    print("1. Fetching Price Data...")
    price_df = fetch_ohlcv()
    price_df = technical_features(price_df)

    print("2. Fetching Macro Data...")
    macro_df = fetch_macro()

    print("3. Fetching Sentiment Data...")
    sentiment_df = build_gdelt_sentiment()

    print("4. Merging Data...")
    # Left join ensures we KEEP all price candles (even if news/macro is missing)
    df = price_df.join(sentiment_df, how="left")
    df = df.join(macro_df, how="left")

    # Forward fill missing macro/news (e.g., use Friday's Interest Rate for Sat/Sun)
    df = df.ffill()

    # OPTIONAL: Fill remaining NaNs with 0 (e.g. if sentiment starts later than price)
    # Instead of dropping 2 years of price data just because sentiment started later,
    # we assume "Neutral" (0) sentiment for the old days.
    if "sentiment_mean" in df.columns:
        df["sentiment_mean"] = df["sentiment_mean"].fillna(0)
        df["sentiment_std"] = df["sentiment_std"].fillna(0)

    # Finally drop ONLY rows where we still have critical missing data (usually just the first few rows due to
    # indicators)
    df = df.dropna()

    print(f"✅ Feature Matrix Ready: {len(df)} rows.")
    return df
