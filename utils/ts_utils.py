import warnings
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def check_time_consistency(df: pd.DataFrame, time_col: str = "utc_timestamp", step: str | None = None) -> pd.Series:
    """
    Check that a time series has one row per expected time step.

    Reports the intervals between consecutive rows, duplicate timestamps and
    missing timestamps, then plots the intervals over time.

    Parameters
    ----------
        `df`: dataset with a timestamp column.
        `time_col`: name of the timestamp column (parsed as UTC).
        `step`: expected interval, e.g. "15min", "30min", "60min".
              If None, the most common interval in the data is used.

    Returns
    -------
        The intervals between consecutive rows, indexed by timestamp.

    """
    timestamps = pd.to_datetime(df[time_col], utc=True).sort_values()
    intervals = timestamps.diff().dropna()
    intervals.index = timestamps.iloc[1:]

    expected_step = pd.Timedelta(step) if step else intervals.mode()[0]
    full_range = pd.date_range(timestamps.iloc[0], timestamps.iloc[-1], freq=expected_step)
    missing = full_range.difference(timestamps)

    print(f"Period: {timestamps.iloc[0]} -> {timestamps.iloc[-1]}")
    print(f"Step ({step}): {expected_step}")
    print(f"Rows satisfying the step: {len(timestamps):,} / {len(full_range):,}")
    print(f"Duplicate timestamps: {timestamps.duplicated().sum():,}")
    print(f"Missing timestamps: {len(missing):,}")

    _, ax = plt.subplots(figsize=(18, 6))
    ax.plot(intervals.index, intervals.dt.total_seconds() / 60)
    ax.axhline(expected_step.total_seconds() / 60, color="grey", linestyle="--", label="expected step")
    ax.set(title="Time gaps", xlabel="Time (UTC)", ylabel="Minutes between rows")
    ax.legend()
    plt.show()

    return intervals


def check_memory_effect_size(
    df: pd.DataFrame,
    max_lag: int = 40,
    threshold: float = 0.10,
    group_column: str | None = None,
) -> pd.DataFrame:
    """
    Checks chronological memory across numerical features using maximum ACF effect size.

    Assumes df is already sorted by time. If the data is panel-shaped (many entities,
    each with its own timeline), pass @group_column so the ACF is computed per entity
    and averaged — otherwise the correlation is measured across entity boundaries and
    reports a grouping effect rather than a temporal lag.
    """
    results = []
    valid_cols = df.select_dtypes(include=[np.number, "bool"]).columns

    for col in valid_cols:
        if col == group_column:
            continue

        if group_column is None:
            series_list = [df[col].dropna().to_numpy()]
        else:
            series_list = [group[col].dropna().to_numpy() for _, group in df.groupby(group_column, observed=True)]

        acf_stack = [acf(s, nlags=max_lag, fft=True)[1:] for s in series_list if len(s) > max_lag]

        if not acf_stack:
            continue

        mean_acf = np.mean(np.vstack(acf_stack), axis=0)
        max_rho = np.max(np.abs(mean_acf))
        worst_lag = int(np.argmax(np.abs(mean_acf)) + 1)

        results.append(
            {
                "Feature": col,
                "Max_Abs_Rho": round(max_rho, 4),
                "Peak_Lag": worst_lag,
                "Series_Used": len(acf_stack),
                "Action_Required": "Add Lag Features" if max_rho >= threshold else "Ignore (Noise)",
            },
        )

    return pd.DataFrame(results).sort_values("Max_Abs_Rho", ascending=False).reset_index(drop=True)


def check_stationarity(
    series: pd.Series,
    regression: Literal["c", "ct"] = "c",
    target_name: str | None = None,
    alpha: float = 0.05,
    window: int | None = None,
    plot: bool = True,
    verbose: bool = True,
):
    """
    Combined ADF + KPSS stationarity check with a 4-quadrant verdict.

    - ADF  H0: series HAS a unit root (non-stationary). Reject (p < alpha) -> stationary.
    - KPSS H0: series IS stationary.                     Reject (p < alpha) -> non-stationary.

    Both are p-value-based tests: on short series they often can't tell the difference,
    on very long ones they flag tiny, meaningless departures. Treat the verdict as a fast
    screen and confirm it on the rolling mean/std plot (plot=True).

    Args:
        series (pd.Series): One series on a regular time grid (one entity, or a panel mean).
        regression ("c" | "ct"): "c" = stationary around a constant level,
            "ct" = stationary around a straight-line trend. Pick by looking at the plot.
        target_name (str): Optional, used only for print/plot labeling.
        alpha (float, default=0.05): Significance level for both tests.
        window (int): Rolling window for the mean/std plot. Defaults to a small fraction
            of series length -- override with something tied to your data's natural cycle
            (e.g. 4 for weekly data with a monthly rhythm).
        plot (bool, default=True): Draw raw series + rolling mean/std.
        verbose (bool, default=True): Print results to console.

    Returns:
        dict: {'adf': {...}, 'kpss': {...}, 'verdict': str, 'agreement': bool},
        or None if the series is constant.
    """
    s = series.dropna().astype(float)
    n = len(s)
    if n < 10:
        raise ValueError("Series too short for stationarity testing (need more observations).")
    if s.max() == s.min():
        if verbose:
            print(f"--- Stationarity check [{target_name}]: constant series, skipped ---")
        return None  # constant series (e.g. radiation at night): nothing to test

    # --- ADF ---
    adf_stat, adf_pvalue, adf_usedlag, adf_nobs, adf_crit = adfuller(s.values, regression=regression, autolag="AIC")[:5]
    adf_is_stationary = adf_pvalue < alpha

    # --- KPSS ---
    with warnings.catch_warnings():
        # statsmodels clips KPSS p-values to its lookup-table range [0.01, 0.10]
        warnings.simplefilter("ignore")
        kpss_stat, kpss_pvalue, kpss_usedlag, kpss_crit = kpss(s.values, regression=regression, nlags="auto")
    kpss_is_stationary = kpss_pvalue >= alpha  # opposite direction from ADF

    # --- Combined verdict ---
    if adf_is_stationary and kpss_is_stationary:
        verdict, agreement = "stationary", True
    elif not adf_is_stationary and not kpss_is_stationary:
        verdict, agreement = "non-stationary", True
    elif adf_is_stationary:
        verdict, agreement = "conflicting", False  # check the plot: wrong `regression`? a break?
    else:
        verdict, agreement = "inconclusive", False  # usually too little data to tell

    if verbose:
        label = f" [{target_name}]" if target_name else ""
        print(f"--- Stationarity check{label} (n={n}) ---")
        print(f"ADF  stat={adf_stat:.4f}  p={adf_pvalue:.4f}  used_lag={adf_usedlag}  -> {'stationary' if adf_is_stationary else 'non-stationary'}")
        print(f"KPSS stat={kpss_stat:.4f}  p={kpss_pvalue:.4f}  used_lag={kpss_usedlag}  -> {'stationary' if kpss_is_stationary else 'non-stationary'}")
        print(f"=> Verdict: {verdict.upper()}" + ("" if agreement else " -- tests disagree, check the plot before deciding."))

    if plot:
        w = window or min(max(n // 10, 2), 30)
        roll_mean, roll_std = s.rolling(w).mean(), s.rolling(w).std()
        _, ax = plt.subplots(figsize=(20, 6))
        ax.plot(s.values, alpha=0.3, label="raw")
        ax.plot(roll_mean.values, label=f"rolling mean (w={w})")
        ax.plot(roll_std.values, label=f"rolling std (w={w})")
        ax.set_title(f"Stationarity{(' — ' + target_name) if target_name else ''} — verdict: {verdict}", fontsize=18, pad=12)
        ax.set_xlabel("time step", fontsize=14)
        ax.set_ylabel(target_name, fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        ax.legend(fontsize=12)
        plt.show()

    return {
        "adf": {"stat": adf_stat, "p_value": adf_pvalue, "used_lag": adf_usedlag, "nobs": adf_nobs, "critical_values": adf_crit, "is_stationary": adf_is_stationary},
        "kpss": {"stat": kpss_stat, "p_value": kpss_pvalue, "used_lag": kpss_usedlag, "critical_values": kpss_crit, "is_stationary": kpss_is_stationary},
        "verdict": verdict,
        "agreement": agreement,
    }


def panel_stationarity(grid, regression="c", alpha=0.05, min_steps=52, max_gap_share=0.10, verbose=True):
    """
    ADF + KPSS on every entity of a grid that has enough history.

    Returns (per_entity table, share of each verdict, Maddala-Wu p-value).
    """
    rows = []
    usable = grid_coverage(grid, min_steps, max_gap_share, verbose).query("usable").index
    for entity in usable:
        s = grid[entity].dropna()
        if s.max() == s.min():
            continue  # constant series (e.g. radiation at night): nothing to test
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # KPSS p-value clipped to [0.01, 0.10]
            adf_p = adfuller(s.to_numpy(), regression=regression, autolag="AIC")[1]
            kpss_p = kpss(s.to_numpy(), regression=regression, nlags="auto")[1]
        rows.append({"entity": entity, "n_steps": len(s), "adf_p": adf_p, "kpss_p": kpss_p, "verdict": _adf_kpss_verdict(adf_p, kpss_p, alpha)})
    per_entity = pd.DataFrame(rows)
    if per_entity.empty:
        raise ValueError("No entity has enough history: lower min_steps or use a coarser grid.")
    shares = per_entity["verdict"].value_counts(normalize=True).round(2)
    # Maddala-Wu: combine the ADF p-values of all entities into one test
    fisher_stat = -2 * np.log(per_entity["adf_p"].clip(lower=1e-300)).sum()
    maddala_wu_p = chi2.sf(fisher_stat, df=2 * len(per_entity))
    return per_entity, shares, maddala_wu_p


def to_grid(df, group, values, time_col, freq):
    """Put every entity on a regular time grid.
    Returns a frame: one row per time step (e.g. week), one column per entity,
    holding the mean of `values` in that step. Missing steps stay NaN, so that
    "1 row down" always means exactly "1 step later"."""
    group = [group] if isinstance(group, str) else list(group)
    step = df[time_col].dt.to_period(freq).rename("_step")
    grid = df.groupby(group + [step], observed=True)[values].mean().unstack(group)
    full_range = pd.period_range(grid.index.min(), grid.index.max(), freq=freq)
    return grid.reindex(full_range).rename_axis("_step")


def grid_coverage(grid, min_steps=52, max_gap_share=0.10, verbose=True):
    """
    How much usable history each entity has on this grid.

    observed_steps    - steps with data.
    gap_share_in_span - share of empty steps between the entity's first and last observation
                        (steps before it started / after it stopped don't count as gaps).
    usable            - enough history and few enough gaps for the tests and the ACF.
    """

    def gap_share(s):
        if s.first_valid_index() is None:
            return 1.0
        return s.loc[s.first_valid_index() : s.last_valid_index()].isna().mean()

    cov = pd.DataFrame({"observed_steps": grid.count(), "gap_share_in_span": grid.apply(gap_share)})
    cov["usable"] = (cov["observed_steps"] >= min_steps) & (cov["gap_share_in_span"] <= max_gap_share)
    n_usable = int(cov["usable"].sum())
    data_share = cov.loc[cov["usable"], "observed_steps"].sum() / cov["observed_steps"].sum()
    if verbose:
        print(f"{grid.shape[0]} steps | usable entities: {n_usable} of {len(cov)} | they hold {data_share:.0%} of the observed entity-steps")
    return cov


def get_noise_band(grid, coverage, basic_min: int = 50):
    usable = grid[coverage.index[coverage["usable"]]]  # usable entities only
    N = usable.shape[1]
    if N == 0:
        return np.nan  # no usable entities: this grouping can't be judged
    if N == 1:
        return 2 / np.sqrt(len(grid))  # one series: the plain Box & Jenkins band

    corr = usable.corr(min_periods=basic_min).to_numpy()  # correlation between every pair (pairs with < BASIC_MIN common steps are skipped)
    r_mean = np.nanmean(corr[~np.eye(len(corr), dtype=bool)])  # average over pairs, excluding each entity with itself
    n = len(grid)  # steps
    N_eff = N / (1 + (N - 1) * r_mean)  # effective number of independent entities
    band = 2 / np.sqrt(N_eff * n)

    return band


def _adf_kpss_verdict(adf_p, kpss_p, alpha):
    adf_stationary, kpss_stationary = adf_p < alpha, kpss_p >= alpha
    if adf_stationary and kpss_stationary:
        return "stationary"
    if not adf_stationary and not kpss_stationary:
        return "non-stationary"
    if adf_stationary:
        return "conflicting"  # ADF: stationary, KPSS: non-stationary
    return "inconclusive"  # ADF: unit root, KPSS: stationary -> usually too little data


def seasonal_strength(series, periods, windows, iterate=2):
    """
    MSTL on one entity.

    Returns ({period: F_s}, seasonal parts: one column per period, original NaNs restored),
    or (None, None) if the series is constant. A period needs more than 2 full cycles in the span, otherwise F_s = NaN.
    """
    s = series.loc[series.first_valid_index() : series.last_valid_index()]  # trim to the span: no edge filling
    if s.max() == s.min():
        return None, None  # constant (radiation at night)
    pairs = sorted(zip(periods, windows))  # MSTL sorts periods: keep windows matched
    fitting = [(p, w) for p, w in pairs if 2 * p < len(s)]  # MSTL would drop the rest (with a warning)
    strength = {p: np.nan for p in periods}
    if not fitting:
        return strength, pd.DataFrame(index=series.index)
    filled = s.interpolate(method="linear", limit_area="inside")  # only inner gaps (≤ max_gap_share by coverage)
    res = MSTL(filled, periods=[p for p, _ in fitting], windows=[w for _, w in fitting], iterate=iterate).fit()
    seas = res.seasonal.to_frame() if res.seasonal.ndim == 1 else res.seasonal
    seas.columns = [p for p, _ in fitting]  # name each column by its period
    for p in seas.columns:
        strength[p] = max(0.0, 1 - res.resid.var() / (seas[p] + res.resid).var())
    return strength, seas.where(s.notna(), axis=0).reindex(series.index)  # filled steps back to NaN


def panel_seasonality(grid, periods, windows, iterate=2, strength_min=0.64, n_shuffles=20, quantile=0.95, min_steps=52, max_gap_share=0.10, random_state=0, verbose=True):
    """
    MSTL on every entity of a grid that has enough history.

    A season counts as real if F_s >= limit = max(strength_min, chance level). The chance level is the
    `quantile` of F_s on `n_shuffles` shuffled copies of up to 3 entities (shuffling destroys any season).
    Returns (per_entity F_s table, share of seasonal entities per period, limit per period,
             seasonally adjusted grid: only the real seasons removed).
    """
    usable = grid_coverage(grid, min_steps, max_gap_share, verbose).query("usable").index
    rng = np.random.default_rng(random_state)

    # ----- chance level: once per grid (every entity of a grid has the same length) -----
    shuffled_fs = {p: [] for p in periods}
    for entity in usable[:3]:
        values = grid[entity].dropna().to_numpy()
        for _ in range(n_shuffles):
            strength, _ = seasonal_strength(pd.Series(rng.permutation(values)), periods, windows, iterate)
            for p in periods:
                shuffled_fs[p].append(np.nan if strength is None else strength[p])
    limits = {}
    for p, values in shuffled_fs.items():
        chance = np.nanquantile(values, quantile) if np.isfinite(values).any() else 0.0  # all NaN: period too long
        limits[p] = max(strength_min, chance)

    # ----- F_s per entity; remove only the seasons that passed -----
    rows, adjusted = [], {}
    for entity in usable:
        strength, seas = seasonal_strength(grid[entity], periods, windows, iterate)
        if strength is None:
            continue  # constant series: nothing to decompose
        rows.append({"entity": entity, **strength})
        real = [p for p in seas.columns if strength[p] >= limits[p]]
        adjusted[entity] = grid[entity] - seas[real].sum(axis=1) if real else grid[entity]
    per_entity = pd.DataFrame(rows)
    shares = pd.Series({p: (per_entity[p] >= limits[p]).mean() for p in periods}).round(2)
    adjusted_grid = pd.DataFrame(adjusted, index=grid.index)
    adjusted_grid.columns = adjusted_grid.columns.set_names(grid.columns.names)
    return per_entity, shares, limits, adjusted_grid


def mean_pacf(grid, max_lag, min_steps):
    """PACF of every entity's series, averaged over entities (lags 1..max_lag). Inner gaps are interpolated first: pacf can't take NaNs."""
    pacfs = []
    for c in grid.columns:
        s = grid[c].interpolate(method="linear", limit_area="inside").dropna()
        if len(s) >= min_steps:
            pacfs.append(pacf(s.to_numpy(), nlags=max_lag, method="ywadjusted")[1:])
    return pd.Series(np.nanmean(pacfs, axis=0), index=range(1, max_lag + 1), name=f"{len(pacfs)} entities")


def mean_acf(grid, max_lag, min_steps=None):
    """ACF of every entity's series, averaged over entities (lags 1..max_lag)."""
    min_steps = min_steps or 2 * max_lag
    acfs = [acf(grid[c], nlags=max_lag, missing="conservative")[1:] for c in grid.columns if grid[c].count() >= min_steps]
    return pd.Series(np.nanmean(acfs, axis=0), index=range(1, max_lag + 1), name=f"{len(acfs)} entities")


def mean_ccf(grid_y, grid_x, lags, min_pairs=None):
    """corr(y[t], x[t-k]) for each k in lags, per entity, averaged over entities.
    Answers: does x from k steps ago move together with y now?"""
    min_pairs = min_pairs or 2 * max(lags)
    common = grid_y.columns.intersection(grid_x.columns)
    out = []
    for c in common:
        y, x = grid_y[c], grid_x[c]
        pairs = pd.concat([y, x], axis=1).dropna()
        if pairs.shape[0] < min_pairs:
            continue
        if (pairs.std() == 0).any():
            continue  # a constant series (e.g. radiation at night): correlation is undefined (0 / 0)
        out.append([y.corr(x.shift(k)) for k in lags])
    return pd.Series(np.nanmean(out, axis=0), index=list(lags), name=f"{len(out)} entities")


def add_time_feature(df, group, values, lag, window=1, time_col="local_datetime", freq="D", name=None):
    """For every row: the mean of `values` over its `group`, taken over the `window`
    steps that END `lag` steps before the row's own step.
    window=1 -> a plain lag. Use lag >= horizon, so the value is known in production."""
    group = [group] if isinstance(group, str) else list(group)
    grid = to_grid(df, group, values, time_col, freq)
    feature = grid.shift(lag).rolling(window, min_periods=1).mean()
    name = name or f"{values}_by_{'_'.join(group)}_lag{lag}_w{window}"
    long = feature.stack(list(range(feature.columns.nlevels)), future_stack=True).rename(name).dropna().reset_index()
    step = df[time_col].dt.to_period(freq).rename("_step")
    out = df.assign(_step=step).merge(long, on=["_step"] + group, how="left")
    out.index = df.index
    return out.drop(columns="_step")


def plot_lags(frame, title, threshold, horizon, ylabel="mean correlation"):
    """One line per column of `frame` (index = lag). Shades the lags you can't use (< horizon)."""
    ax = frame.plot(marker="o", figsize=(18, 7))
    ax.axhline(threshold, color="grey", linestyle="--")
    ax.axhline(-threshold, color="grey", linestyle="--")
    ax.axvspan(frame.index.min() - 0.5, horizon - 0.5, color="grey", alpha=0.2)
    ax.set_title(title, fontsize=18, pad=12)
    ax.set_xlabel("lag (steps)", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.legend(fontsize=12)
    plt.show()


def split(df: pd.DataFrame):
    train_period = (2014, 2018)
    val_period = 2019
    test_period = 2020

    train = df[df.index.year <= train_period[1]]
    val = df[df.index.year == val_period]
    test = df[df.index.year == test_period]

    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"{name:6} {len(part):>7} rows   {part.index.min()} -> {part.index.max()}")

    assert len(train) + len(val) + len(test) == len(df), "rows lost in split (NaT in index?)"
    return train, val, test
