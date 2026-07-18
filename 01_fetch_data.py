"""
Fetch Japan demographic + health indicators from the World Bank Open Data API.
No API key required. Docs: https://datahelpdesk.worldbank.org/knowledgebase/articles/898599

Run this locally (Colab or your machine) — Anthropic's sandbox network can't
reach worldbank.org, so this file is meant for YOU to execute and verify.
"""

import requests
import pandas as pd

COUNTRY = "JP"  # Japan
START_YEAR = 1990
END_YEAR = 2024

# World Bank indicator codes we care about for the aging/healthcare story
INDICATORS = {
    "pop_65_plus_pct": "SP.POP.65UP.TO.ZS",       # Population ages 65+ (% of total)
    "life_expectancy": "SP.DYN.LE00.IN",           # Life expectancy at birth
    "health_exp_pct_gdp": "SH.XPD.CHEX.GD.ZS",     # Health expenditure (% of GDP)
    "health_exp_per_capita": "SH.XPD.CHEX.PC.CD",  # Health expenditure per capita (current US$)
    "hospital_beds_per_1000": "SH.MED.BEDS.ZS",    # Hospital beds (per 1,000 people)
    "total_population": "SP.POP.TOTL",             # Total population
}


def fetch_indicator(indicator_code: str) -> pd.DataFrame:
    """Pull one indicator's full time series for Japan as a tidy DataFrame."""
    url = f"https://api.worldbank.org/v2/country/{COUNTRY}/indicator/{indicator_code}"
    params = {"format": "json", "date": f"{START_YEAR}:{END_YEAR}", "per_page": 500}
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    if len(payload) < 2 or payload[1] is None:
        raise ValueError(f"No data returned for indicator {indicator_code}")

    records = [{"year": int(row["date"]), "value": row["value"]} for row in payload[1]]
    df = pd.DataFrame(records).sort_values("year").reset_index(drop=True)
    return df


def build_dataset() -> pd.DataFrame:
    """Merge all indicators into one wide DataFrame keyed by year."""
    merged = None
    for name, code in INDICATORS.items():
        print(f"Fetching {name} ({code})...")
        df = fetch_indicator(code).rename(columns={"value": name})
        merged = df if merged is None else merged.merge(df, on="year", how="outer")
    merged = merged.sort_values("year").reset_index(drop=True)
    return merged


if __name__ == "__main__":
    dataset = build_dataset()
    dataset.to_csv("japan_aging_health_data.csv", index=False)
    print(f"\nSaved {len(dataset)} rows to japan_aging_health_data.csv")
    print(dataset.tail(10))
