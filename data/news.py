import pandas as pd
import requests
import zipfile
import io
import os
import urllib3
from tqdm import tqdm
from newspaper import Article
from transformers import pipeline
from config import START_DATE, END_DATE

# ======================
# 0. SETUP & SILENCE WARNINGS
# ======================

# Silence SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

KEYWORDS = ["bitcoin", "btc", "crypto", "cryptocurrency"]
CACHE_FILE = "data/sentiment_cache.csv"

# FinBERT sentiment model
sentiment_model = pipeline(
    "sentiment-analysis",
    model="ProsusAI/finbert",
    use_safetensors=False
)


# ======================
# 1. HELPER FUNCTIONS
# ======================

def fetch_gdelt_day(date):
    """
    Download one GDELT daily events file (With SSL Bypass)
    """
    url = f"https://data.gdeltproject.org/events/{date}.export.CSV.zip"
    try:
        response = requests.get(url, timeout=30, verify=False)
        if response.status_code != 200:
            return None

        z = zipfile.ZipFile(io.BytesIO(response.content))
        return pd.read_csv(
            z.open(z.namelist()[0]),
            sep="\t",
            header=None,
            low_memory=False
        )
    except Exception:
        return None


def extract_crypto_articles(df):
    """
    Extract URLs that mention crypto keywords
    """
    if df is None: return []

    url_col = 57  # SOURCEURL column in GDELT schema
    urls = []

    # Drop NaNs and iterate
    for url in df[url_col].dropna():
        text = str(url).lower()
        if any(k in text for k in KEYWORDS):
            urls.append(url)

    # Return unique URLs
    return list(set(urls))


def fetch_article_text(url):
    try:
        article = Article(url)
        article.download()
        article.parse()
        return article.text
    except:
        return None


def score_text(text):
    if not text or len(text) < 100:
        return None

    # Truncate to 512 tokens for BERT
    result = sentiment_model(text[:512])[0]
    score = {"positive": 1, "negative": -1, "neutral": 0}[result["label"]]
    return score * result["score"]


# ======================
# 2. MAIN LOGIC (SMART RESUME)
# ======================

def build_gdelt_sentiment(force_update=False):
    # --- A. CHECK FOR EXISTING PROGRESS ---
    processed_dates = set()
    existing_df = pd.DataFrame()

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)

    if os.path.exists(CACHE_FILE) and not force_update:
        try:
            existing_df = pd.read_csv(CACHE_FILE)
            if "date" in existing_df.columns:
                existing_df["date"] = pd.to_datetime(existing_df["date"])
                processed_dates = set(existing_df["date"].dt.strftime("%Y%m%d").values)
                print(f"✅ Found cache with {len(processed_dates)} days already processed.")
        except Exception:
            print("⚠️ Cache file exists but is empty or unreadable. Starting fresh.")

    # --- B. DETERMINE WORK TO DO ---
    print(f"Targeting Date Range: {START_DATE} to {END_DATE}")
    all_dates = pd.date_range(START_DATE, END_DATE, freq="D")

    # Filter out dates we have already done
    dates_to_do = [d for d in all_dates if d.strftime("%Y%m%d") not in processed_dates]

    if not dates_to_do:
        print("🎉 All dates already processed! Loading full dataset...")
        if not existing_df.empty:
            existing_df.set_index("date", inplace=True)
            return existing_df
        return pd.DataFrame()

    # --- C. PROCESS LOOP ---
    print(f"🚀 Starting processing for remaining {len(dates_to_do)} days...")

    for d in tqdm(dates_to_do, desc="Mining GDELT"):
        date_str = d.strftime("%Y%m%d")

        # 1. Download
        df = fetch_gdelt_day(date_str)
        if df is None:
            continue

        # 2. Filter
        urls = extract_crypto_articles(df)
        if not urls:
            continue

        # 3. Scrape & Score (Limit 5 articles/day)
        daily_scores = []
        for url in urls[:5]:
            text = fetch_article_text(url)
            if not text: continue

            score = score_text(text)
            if score is not None:
                daily_scores.append(score)

        # 4. INSTANT SAVE
        if daily_scores:
            row = {
                "date": d,
                "sentiment_mean": sum(daily_scores) / len(daily_scores),
                "sentiment_std": pd.Series(daily_scores).std()
            }

            # Save strictly this row to CSV (append mode)
            daily_df = pd.DataFrame([row])
            write_header = not os.path.exists(CACHE_FILE)
            daily_df.to_csv(CACHE_FILE, mode='a', header=write_header, index=False)

    # --- D. FINAL RELOAD ---
    # Return the full dataset cleanly
    print("\n✅ Processing Complete.")
    if os.path.exists(CACHE_FILE):
        final_df = pd.read_csv(CACHE_FILE)
        final_df["date"] = pd.to_datetime(final_df["date"])
        final_df.set_index("date", inplace=True)
        final_df.sort_index(inplace=True)
        return final_df

    return pd.DataFrame()