"""
Download hourly ERA5 weather for every country in the load data and build population-weighted country series.

Steps:
    1. Read the period and the countries from the OPSD 60-min load file.
    2. For each country, request all its cities from config/weather_cities.yaml
       in one call and save the response untouched to data/raw/weather_data/.
    3. Average the 6 largest cities, weighted by population, into one value
       per country and hour; save to data/raw/weather_data/.
    4. Check that dropping the 6th city barely changes the country temperature
       (report saved to data/reports/), and that the result joins to the load
       data without missing or duplicated hours.

Downloads are resumable: countries already saved in data/raw/weather_data/ are skipped.

Run from the project root:
    python scripts/fetch_weather.py
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

# --- SOURCE ---
API_URL = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = ["temperature_2m", "shortwave_radiation"]
MODEL = "era5"  # one fixed model for all years; the default "best_match" can mix sources

# --- RATE LIMITS ---
# The free tier allows 5,000 weighted calls per hour (and 600 per minute).
# A full-period request costs ~30 calls per city, so a country costs ~180:
# pacing to the hourly budget keeps us under the minute limit too.
HOURLY_CALL_BUDGET = 4_500  # a margin below 5,000
MAX_RETRIES = 5

# --- AVERAGING ---
N_CITIES = 6  # cities in the country value; the sensitivity check drops the smallest of them

# --- PATHS ---
LOAD_FILE = Path("data/raw/grid_data/ts_60min.csv")
LOAD_SUFFIX = "_load_actual_entsoe_transparency"
CITIES_FILE = Path("config/weather_cities.yaml")
RAW_DIR = Path("data/raw/weather_data")
WEATHER_FILE = RAW_DIR / "weather_country_hourly.parquet"
SENSITIVITY_FILE = Path("data/reports/weather_city_count_sensitivity.csv")

KEYS = ["country", "utc_timestamp"]


def read_load_period_and_countries() -> tuple[pd.DatetimeIndex, list[str]]:
    """Return the load timestamps (UTC) and the country codes that have a load column."""
    columns = pd.read_csv(LOAD_FILE, nrows=0).columns
    countries = sorted({col[:2] for col in columns if col.endswith(LOAD_SUFFIX)})

    timestamps = pd.read_csv(LOAD_FILE, usecols=["utc_timestamp"])["utc_timestamp"]
    return pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)), countries


def read_cities(countries: list[str]) -> dict[str, list[dict]]:
    """Read the city config for the given countries, largest city first."""
    config = yaml.safe_load(CITIES_FILE.read_text(encoding="utf-8"))

    missing = [c for c in countries if c not in config]
    if missing:
        raise ValueError(f"No cities configured for: {missing}")

    cities = {}
    for country in countries:
        country_cities = sorted(config[country]["cities"], key=lambda city: city["population"], reverse=True)
        if len(country_cities) < N_CITIES:
            raise ValueError(f"{country}: need {N_CITIES} cities, found {len(country_cities)}")
        cities[country] = country_cities

    return cities


def request_weather(session: requests.Session, cities: list[dict], start: pd.Timestamp, end: pd.Timestamp) -> requests.Response:
    """Request hourly weather for several cities at once, retrying on rate limits and server errors."""
    params = {
        "latitude": ",".join(str(city["lat"]) for city in cities),
        "longitude": ",".join(str(city["lon"]) for city in cities),
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(VARIABLES),
        "models": MODEL,
        "timezone": "UTC",
    }

    for attempt in range(1, MAX_RETRIES + 1):
        response = session.get(API_URL, params=params, timeout=120)

        if response.ok:
            return response

        # 4xx other than 429 means a bad request: retrying will not help
        if response.status_code != 429 and response.status_code < 500:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text}")

        wait = 60 * attempt
        print(f"    HTTP {response.status_code}, retry {attempt}/{MAX_RETRIES} in {wait} s")
        time.sleep(wait)

    raise RuntimeError(f"Gave up after {MAX_RETRIES} attempts: HTTP {response.status_code}: {response.text}")


def download_raw_weather(cities: dict[str, list[dict]], start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Save one untouched API response per country, skipping countries already downloaded."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    to_download = [c for c in cities if not (RAW_DIR / f"{c}.json").exists()]
    print(f"Downloading {len(to_download)} of {len(cities)} countries ({len(cities) - len(to_download)} already saved)")

    pause = 0.0
    with requests.Session() as session:
        for i, country in enumerate(to_download, start=1):
            time.sleep(pause)

            response = request_weather(session, cities[country], start, end)
            (RAW_DIR / f"{country}.json").write_bytes(response.content)

            cost = float(response.headers.get("X-RateLimit-Cost", 0))
            pause = cost / HOURLY_CALL_BUDGET * 3600
            print(f"  [{i}/{len(to_download)}] {country}: saved, cost {cost:.0f} calls, next request in {pause:.0f} s")


def read_raw_weather(country: str, cities: list[dict]) -> pd.DataFrame:
    """Read a country's raw response into a long table with one row per city and hour."""
    responses = json.loads((RAW_DIR / f"{country}.json").read_text(encoding="utf-8"))

    if len(responses) != len(cities):
        raise ValueError(f"{country}: {len(responses)} locations in the raw file, {len(cities)} in the config")

    frames = []
    for rank, (city, response) in enumerate(zip(cities, responses)):
        # The API returns a single ERA5 cell (0.25 deg) per city: the nearest one, or a
        # nearby land cell of similar elevation for coastal cities. A larger offset means
        # the raw file was downloaded for a different city list: delete it and rerun.
        if abs(response["latitude"] - city["lat"]) > 0.25 or abs(response["longitude"] - city["lon"]) > 0.25:
            raise ValueError(f"{country}: raw data does not match {city['name']}; delete {country}.json and rerun")

        frame = pd.DataFrame(response["hourly"])
        frame["city"] = city["name"]
        frame["rank"] = rank  # 0 = largest city
        frame["population"] = city["population"]
        frames.append(frame)

    city_weather = pd.concat(frames, ignore_index=True)
    city_weather["country"] = country
    city_weather["utc_timestamp"] = pd.to_datetime(city_weather.pop("time"), utc=True)

    if city_weather[VARIABLES].isna().any().any():
        raise ValueError(f"{country}: missing values in the raw weather")

    return city_weather


def weighted_country_weather(city_weather: pd.DataFrame, n_cities: int) -> pd.DataFrame:
    """Population-weighted average of the n largest cities, per country and hour."""
    cities = city_weather[city_weather["rank"] < n_cities]

    weighted_sum = cities[VARIABLES].mul(cities["population"], axis=0).groupby([cities[k] for k in KEYS]).sum()
    total_population = cities.groupby(KEYS)["population"].sum()

    return weighted_sum.div(total_population, axis=0).reset_index()


def city_count_sensitivity(city_weather: pd.DataFrame) -> pd.DataFrame:
    """How much the country temperature changes when its smallest city is dropped."""
    used = weighted_country_weather(city_weather, N_CITIES).set_index(KEYS)["temperature_2m"]
    reduced = weighted_country_weather(city_weather, N_CITIES - 1).set_index(KEYS)["temperature_2m"]
    abs_change = (used - reduced).abs()

    dropped_city = city_weather[city_weather["rank"] == N_CITIES - 1].groupby("country")["city"].first()
    return pd.DataFrame(
        {
            "dropped_city": dropped_city,
            "mean_abs_change_C": abs_change.groupby("country").mean(),
            "p99_abs_change_C": abs_change.groupby("country").quantile(0.99),
            "max_abs_change_C": abs_change.groupby("country").max(),
        }
    ).round(3)


def verify_join(weather: pd.DataFrame, timestamps: pd.DatetimeIndex, countries: list[str]) -> None:
    """Check that the weather has exactly one row for every country and load hour."""
    expected = pd.MultiIndex.from_product([countries, timestamps], names=KEYS)
    actual = pd.MultiIndex.from_frame(weather[KEYS])

    n_duplicated = actual.duplicated().sum()
    n_missing = len(expected.difference(actual))
    n_extra = len(actual.difference(expected))
    n_empty = weather[VARIABLES].isna().sum().sum()

    print(f"Join check: {len(expected):,} expected rows | missing {n_missing} | duplicated {n_duplicated} | outside the load period {n_extra} | empty values {n_empty}")

    if n_missing or n_duplicated or n_extra or n_empty:
        raise ValueError("The weather table does not join cleanly to the load data")


def main() -> None:
    timestamps, countries = read_load_period_and_countries()
    print(f"Load data: {len(countries)} countries, {timestamps[0]} -> {timestamps[-1]}")

    cities = read_cities(countries)
    download_raw_weather(cities, timestamps[0], timestamps[-1])

    # The API returns whole days: keep only the hours covered by the load data
    city_weather = pd.concat([read_raw_weather(c, cities[c]) for c in countries], ignore_index=True)
    city_weather = city_weather[city_weather["utc_timestamp"].between(timestamps[0], timestamps[-1])]

    weather = weighted_country_weather(city_weather, N_CITIES)
    verify_join(weather, timestamps, countries)

    sensitivity = city_count_sensitivity(city_weather)
    print(f"\nChange in country temperature when dropping city no. {N_CITIES}:")
    print(sensitivity.to_string())

    SENSITIVITY_FILE.parent.mkdir(parents=True, exist_ok=True)
    weather.to_parquet(WEATHER_FILE, index=False)
    sensitivity.to_csv(SENSITIVITY_FILE)
    print(f"\nSaved {WEATHER_FILE} and {SENSITIVITY_FILE}")


if __name__ == "__main__":
    main()
