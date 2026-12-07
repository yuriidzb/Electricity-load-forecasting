## Business context (assumed scenario)

A transmission system operator must submit, every day before noon, a forecast of
each hour of the next day's electricity demand for several countries. Errors are
costly and asymmetric: a shortfall must be covered at short notice, usually at a
higher price, and threatens supply security; a surplus means paying for reserves
that go unused. The forecasting system will run daily for years, maintained by
a small team.

## Goal

Deliver a deployable day-ahead forecasting model that produces, for each hour and
country, a set of quantile forecasts, so the operator can select the quantile
matching their cost ratio of shortfall to surplus. The model is chosen as the
approach with the best trade-off between forecast quality and the cost of running
and maintaining it.

## Success criteria

- **Quality:** lower pinball loss than the seasonal naive baseline for every country.
- **Calibration:** for each forecast quantile q, the actual load falls below it in
  close to q·100% of hours.
- **Maintenance cost:** number of models, retraining time, and accuracy decay
  without retraining, measured experimentally.
- **Operational realism:** every forecast uses only information available at the
  noon cut-off on the day before.
- **Deployment:** a reproducible pipeline and an inference service that returns
  next-day quantile forecasts for a requested country and date.

## Data sources

The project combines two sources into one table, joined on the UTC hour and the country:

| Source | Provides | Indexed by |
|---|---|---|
| OPSD Time series | load (target) and the TSO's own day-ahead forecast (benchmark) | `utc_timestamp`, country |
| Open-Meteo historical weather (ERA5) | hourly temperature and solar radiation, as population-weighted country means | UTC hour, country |

OPSD (Open Power System Data from European countries) actually does publish a matching Weather Data package, but it ends in 2019, while the load data runs to September 2020. Using it would leave the test period (including the 2020 lockdowns) without weather.

ERA5 is a widely used, consistent record of past weather. It covers the whole study period from a single source, so training and test data are directly comparable. It is hourly, which matches the 60-minute resolution of the load data, and it provides the two variables we need: temperature and solar radiation.

Both sources deliver timestamps in UTC, so the join is not affected by daylight-saving
shifts.

### Load: Open Power System Data (OPSD)

**Open Power System Data (OPSD)** is a free, open platform that collects, checks and
documents European power system data from primary sources (mainly the ENTSO-E
Transparency Platform) and publishes it. The latest version is
[the 2020-10-06 Time series package](https://data.open-power-system-data.org/time_series).
It contains electricity data only (load, prices, solar and wind generation, capacities);
from it, only the timestamps and the country-level load columns are kept.

Among the reasons to choose OPSD:
- the data is curated, versioned and documented, with every transformation published
  as a notebook — the risk of undiscovered data-quality problems is lower than with
  raw or scraped sources;
- it is a recognized source in energy-systems research, which makes results
  comparable and verifiable.

### Weather: Open-Meteo historical API (ERA5)

OPSD publishes weather as a separate
[Weather Data package](https://data.open-power-system-data.org/weather_data)
(temperature and radiation, population-weighted per country), but it ends in 2019.
The load data runs into 2020, where the test period and the lockdown stress test sit,
so weather is taken instead from the
[Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api),
based on the ERA5 reanalysis, for all years:
- `temperature_2m`: air temperature at 2 m (°C);
- `shortwave_radiation`: total sunlight reaching the ground, direct and diffuse
  combined (W/m²).

Open-Meteo returns values for given coordinates, so the country-level series are built
in this project as population-weighted means over several locations per country.
Weather is downloaded only for the countries that pass the load-data audit.


## Approach: the key decisions and why

### what quantile to predict?
Predicting a single number (the median/50th percentile) assumes under-predicting and over-predicting cost the exact same amount.

Since running short of electricity is riskier and usually more expensive, an operator needs a safety buffer (e.g., predicting the 80th or 90th percentile instead of the 50th).

Because different operators have different risk tolerances, your model should output quantiles (e.g., the 10th, 50th, and 90th percentiles) so the operator can choose their own safety margin.

It means: 90% of the time, the delivery finishes at or before 52 minutes, and 10% of the time it takes even longer than 52 minutes.

**1. Which countries and which time resolution.**
The recommendation is only useful if it holds for every country the operator covers,
so countries are selected by data completeness, with a threshold fixed before any
modelling. The resolution must be one that all selected countries support: the
finest common resolution is used; if none finer than 60 minutes covers all of them,
everything is aggregated to hourly. Aggregation is valid (load is average power,
so sub-hourly values average into hourly); the reverse is not, since it would
invent data.

**2. A forecasting setup that matches operation.**
An accuracy figure is worthless if it relies on information the operator would not
have. Forecasts are therefore issued at 12:00 on day D for all 24 hours of day D+1.
The last known load is at D 11:00, which makes lags shorter than 36 hours unusable
for some target hours; only lags of at least 36 hours (e.g. 48, 168) are allowed.
Measured weather stands in for weather forecasts. This "oracle" assumption makes
results optimistic, and it is stated as a limitation.

**3. Classical time-series model vs. tabular ML.**
This is the first half of the accuracy–maintenance trade-off. A per-country SARIMA
is simple and well understood, but models only one seasonal period (hourly load has
daily *and* weekly cycles) and handles weather covariates awkwardly. LightGBM on a
table of lag, calendar and weather features handles covariates and multiple
seasonalities naturally, but needs feature engineering and more care against
leakage. Which matters more on this data is an empirical question, so both are
built and compared.

**4. One global model vs. one model per country.**
The second half of the trade-off. One model per country means N models to retrain,
monitor and debug; one global model is a single artefact to maintain and learns the
daily and weekly shape shared across countries from far more data. The risk is that
large countries dominate training, so each country's load is scaled by its
training-period average. Whether the global model loses accuracy on specific
countries is measured, not assumed.

**5. Prediction intervals, not just point forecasts.**
The operator sizes reserves from the forecast's uncertainty, so the chosen approach
must give calibrated intervals. Quantile regression provides them; calibration is
checked against the coverage criterion above.

**6. Evaluation that measures both accuracy and maintenance cost.**
A single train/test split would show one period's accuracy and nothing about how
the model ages. Rolling-origin backtesting retrains and tests on successive
windows, as a daily-retrained system would run. The 2020 lockdowns, a sudden
structural break, test how fast each approach degrades and recovers, which is
the maintenance question in its most direct form.

**7. Final assessment.**
After the approach and its settings are chosen, the final model is refit on
train + validation and evaluated once on a held-out test period that no decision
has touched.

## Limitations

- Weather is used as observed, not as forecast (see decision 2): reported accuracy
  is an upper bound on what is achievable in operation.
- Data ends in 2020; the conclusions concern methods, not current European demand.







