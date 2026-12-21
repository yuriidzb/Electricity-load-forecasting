# Electricity load forecasting (portfolio project)

Scenario: a TSO submits day-ahead **quantile** forecasts of hourly load for several European
countries, issued at the **end of day D** for all 24 hours of D+1. Main model: one global
tree model with a quantile objective, chosen by testing (LightGBM, XGBoost, CatBoost, ...) on the
same features and validation; SARIMA for ~3 representative countries for comparison.
README.md holds the business context and the key decisions; it is a draft and will change as
the work shows what is right.

## Data

- Load: OPSD Time series 2020-10-06, `data/raw/grid_data/ts_60min.csv` (UTC, hourly).
- Weather: Open-Meteo archive, ERA5, `temperature_2m` + `shortwave_radiation`, population-weighted
  over the 6 largest cities per country (`config/weather_cities.yaml`). Downloaded by
  `scripts/fetch_weather.py` into `data/raw/weather_data/` (raw JSON per country +
  `weather_country_hourly.parquet`).
- Merged long table (one row per country and UTC hour): `data/processed/0_df_merged.parquet`.
- Columns: `country`, `load_actual` (target), `load_forecast` (TSO benchmark), weather,
  `utc_*` and `local_*` calendar columns, `local_datetime` (naive local time, per-country tz),
  `is_holiday` (notebook 2), `load_imputed` (notebook 3).
- Split (`utils/ts_utils.split`, by UTC year): train 2015–2018, val 2019, test 2020 (to Sep).
  `full_train` = train + val. Never make decisions by looking at test.

## Notebooks (in order)

1. `1_data_preparation.ipynb`: load audit, merge with weather.
2. `2_eda_outliers_pt1.ipynb`: outliers → `1_{train,val,test}_past_outliers_pt1.parquet`.
3. `3_eda_missing_values.ipynb`: missing values → `2_{train,val,test}_past_missing_vals.parquet`.
4. `4_baseline.ipynb`: baselines.
5. `5_multicollinearity.ipynb`: after the baselines and the lag features.

## Decisions so far

- **LU excluded**: load drops to 100–300 MW for weeks in 2018–2019, too broken to clean.
- **Outliers (target only)**: Hampel filter on the same local hour of the week
  (hour_of_week = weekday*24 + hour), window=5 weeks, k=3, `min_relative=0.4` (threshold floor
  as a share of the local median), one setting for all countries. Plus manual rules in
  `MANUAL_GLITCHES` (CH, DK, LT, ME, NL, SI). Flagged values → NaN.
  `load_forecast` is not cleaned (it is the benchmark); ERA5 weather is not cleaned.
- **`load_forecast` is like a test set**: only compared against at the end, never used for
  cleaning or any other decision.
- **2015 drops the Hampel filter misses** (`min_relative=0.4` can't see drops < 40% that last whole
  days): daily `ratio` = daily load / median daily load of the same country, day type
  (weekday/weekend) and 1 °C temperature bin. Days with `ratio < 0.8`, counted per country and year,
  show AT, CH and NL far above their other years, all in 2015.
  - NL: all of 2015 is shifted down (monthly ratio 0.84–0.93, back to ≈1.0 from Jan 2016),
    a reporting change → all NL 2015 → NaN.
  - AT, CH: 2015 days with `ratio < 0.8` that are not public holidays → NaN (all 24 hours).
- **Holidays**: `holidays` package, national lists; CH uses canton ZH (`SUBDIV = {'CH': 'ZH'}`),
  because the national CH list has only 4 days. Nothing else regional.
- **Missing values**: mostly UA (reports from Sep 2017) and CY (from Sep 2016), ≈ 73% of the
  missing target hours; NL 2015 (set to NaN above) another 16%. Missingness is MAR or worse:
  classifier AUC ≈ 0.997 for both columns, shuffled stratified 5-fold CV (the question is
  association, not forecasting; unshuffled folds are time blocks and collapse on one-off gaps).
  Gaps of up to 5 h are filled with a quadratic
  (`interpolate(method="polynomial", order=2)`), chosen by random masking with a 5% worst-country
  error rule; a `load_imputed` flag marks them (never score on them). Longer gaps stay NaN:
  LightGBM drops rows with a NaN target; SARIMA countries are chosen among those without gaps.
- **Forecast setup**: only lags ≥ 1 day (24 h; e.g. 24, 48, 168), so lag 1 on a daily grid is allowed. Observed weather stands in for weather
  forecasts (stated as a limitation).
- **Retraining question**: answered by a rolling-origin backtest (frozen vs monthly-retrained
  model), not by feature-drift (PSI) checks.

## Status / next steps

- [x] Seasonal naive baseline (notebook 4): naive = load 168 h ago + per-country error quantiles
      from 2015–2018, scored on 2019. Quantiles `[0.25, 0.5, 0.75, 0.9, 0.95]` (no cost ratio is
      assumed; the operator picks q = c_under / (c_under + c_over)). Metric: `pinball_pct`
      (pinball / actual load, %); baseline mean 1.87%. Results table at the end of notebook 4.
- [ ] TSO `load_forecast` benchmark (final comparison only).
- [ ] Features: lags ≥ 24 h, calendar, weather (`is_holiday` already done in notebook 2).
- [ ] Multicollinearity *after* the lags: Spearman matrix, drop one of each pair > ~0.95;
      VIF only for SARIMA exogenous variables.
- [ ] Modelling notebook: compare tree models (quantile objective) on the current features,
      pinball loss + calibration on 2019 against the baseline; load scaled by each country's
      training mean.
- [ ] Autocorrelation notebook: residual ACF of the model → which lags (≥ 24 h) to add; rescore.
- [ ] Backtest on 2019, pinball loss + calibration per country; inspect the worst countries.
- [ ] SARIMA for ~3 gap-free countries.
