import pandas as pd
from fredapi import Fred
from config import START_DATE, END_DATE

fred = Fred(api_key="3e7dcde07b8268506cff4faeb15bb71c")

def fetch_macro():
    series = {
        "interest_rate": "FEDFUNDS",
        "inflation": "CPIAUCSL",
        "unemployment": "UNRATE",
        "dxy": "DTWEXBGS"
    }

    df = pd.DataFrame({
        name: fred.get_series(code)
        for name, code in series.items()
    })

    df.index = pd.to_datetime(df.index)
    df = df.loc[START_DATE:END_DATE]
    return df.ffill()
