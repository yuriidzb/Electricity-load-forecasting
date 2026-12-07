import inspect
import random
from collections.abc import Callable
from functools import wraps
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance


def seed_everything(seed=42):
    """Fixes seeds to reproduce outcomes. Returns a NumPy random generator."""
    # fmt: off
    random.seed(seed)                                       # seeds Python's built-in "random" module
    np.random.seed(seed)                                    # legacy global stream (some libs use it)

    rng = np.random.default_rng(seed)                       # # isolated Generator to pass around explicitly
    return rng


def get_null_info(data_frame: pd.DataFrame) -> pd.DataFrame:
    """Renders null info for the specified data frame."""
    feature_columns = data_frame.columns
    rows = []  # to gather missing value metrics

    for feat in feature_columns:
        na_count = data_frame[feat].isna().sum()

        # if any nulls, compute the missing percentage and save
        if na_count > 0:
            total_count = data_frame.shape[0]
            na_percent = na_count / total_count * 100
            rows.append((feat, na_count, total_count, na_percent))

    # if no nulls
    if len(rows) == 0:
        # print("No missing values are found in the data_frame")
        return pd.DataFrame()

    # structure ans sort
    df_result = pd.DataFrame(rows, columns=["Feature", "NA Count", "Total Count", "NA Percentage"])
    df_result = df_result.sort_values(by="NA Count", ascending=False, ignore_index=True)

    return df_result


def get_null_info_by_group(
    data_frame: pd.DataFrame,
    group_col: str | list[str],
) -> pd.DataFrame:
    """Render null info for each group (e.g. per country)."""
    cols = [group_col] if isinstance(group_col, str) else group_col
    group_tables = []

    for group_value, group_df in data_frame.groupby(cols, dropna=False, sort=True):
        sub_df = group_df.drop(columns=cols)
        info = get_null_info(sub_df)

        if not info.empty:
            if isinstance(group_col, str):
                info.insert(0, group_col, group_value)
            else:
                for col, val in zip(reversed(cols), reversed(group_value)):
                    info.insert(0, col, val)
            group_tables.append(info)

    if not group_tables:
        return pd.DataFrame()

    return pd.concat(group_tables, ignore_index=True).sort_values(by=["NA Count"], ascending=False, ignore_index=True)


def ensure_target_not_included(func):
    """A Decorator that dynamically drops the target variable from ANY pandas DataFrame passed to the function."""

    @wraps(func)  # to preserve original function's metadata
    def wrapper(*args, **kwargs):  # accept required params and pass all the others
        # Bind the provided arguments to the function's signature
        sig = inspect.signature(func)
        bound_args = sig.bind(*args, **kwargs)
        bound_args.apply_defaults()

        # The function must have a target_name argument for us to know what to drop
        target_name = bound_args.arguments.get("target_name")
        if not target_name:
            msg = f"Function '{func.__name__}' must accept a 'target_name' argument to use this decorator."
            raise ValueError(msg)

        # Scan all arguments. If it's a DataFrame, drop the target.
        for name, value in bound_args.arguments.items():
            if isinstance(value, pd.DataFrame) and target_name in value.columns:
                bound_args.arguments[name] = value.drop(columns=[target_name])

        # Execute the original function with the cleaned arguments
        return func(*bound_args.args, **bound_args.kwargs)

    return wrapper


def target_info(
    data_frame: pd.DataFrame,
    target: str,
    add_label: str,
    transform: Literal["log", "log1p"] | None = None,
    clip_low: float | None = None,
    clip_high: float | None = None,
    kind: Literal["continuous", "discrete"] | None = None,
) -> pd.DataFrame:
    """clip_low / clip_high: drop values below/above these quantiles (in [0, 1]) from the plots only; the table stays on full data."""
    if target not in data_frame.columns:
        print(f"{target} (target) is not in df!")
        return pd.DataFrame()

    target_col = data_frame[target]
    decimals = 3

    target_values = pd.DataFrame(
        {
            "counts": target_col.value_counts().to_numpy(),
            # Added * 100 here to match the NaN logic
            "%": np.round(target_col.value_counts(normalize=True).to_numpy() * 100, decimals),
        },
        index=target_col.value_counts().index,
    )

    if target_col.isna().any():
        target_values.loc["NaN"] = [target_col.isna().sum(), np.round(target_col.isna().sum() / len(data_frame) * 100, decimals)]

    # continuous vs discrete (inferred from dtype when not given)
    if kind is None:
        kind = "continuous" if pd.api.types.is_numeric_dtype(target_col) else "discrete"

    # (optional) clip for readability — plots only; the table above stays on full data.
    if kind == "continuous":
        # quantiles in [0, 1] over the VALUES
        if clip_low is not None or clip_high is not None:
            lo = target_col.quantile(clip_low) if clip_low is not None else target_col.min()
            hi = target_col.quantile(clip_high) if clip_high is not None else target_col.max()
            target_col = target_col[(target_col >= lo) & (target_col <= hi)]
    else:
        # discrete: sort categories by frequency; clip keeps a fraction of them by RANK
        order = target_col.value_counts().index.tolist()  # most -> least common
        if clip_low is not None or clip_high is not None:
            n = len(order)
            lo = int(np.floor((clip_low or 0.0) * n))
            hi = int(np.ceil(clip_high * n)) if clip_high is not None else n
            order = order[lo:hi]
            target_col = target_col[target_col.isin(order)]
        target_col = pd.Categorical(target_col, categories=order, ordered=True)

    # 1. Check transformation and setup layout
    if transform is None:
        ncols = 1
        figsize = (10, 4)
    elif transform in ["log", "log1p"]:
        ncols = 2
        figsize = (20, 4)
    else:
        print("Invalid 3rd param:", transform)
        return target_values

    # 2. Create the subplots dynamically
    _, ax = plt.subplots(ncols=ncols, nrows=1, figsize=figsize)

    # If there is only 1 column, ax is a single object, not a list
    ax_first = ax[0] if ncols == 2 else ax

    # 3. Plot the first graph
    sns.histplot(target_col, kde=(kind == "continuous"), color="lightcoral", ax=ax_first)
    y_label = "Counts"

    ax_first.set_title(f"Distribution of {target} ({add_label})")
    ax_first.set_xlabel("Target Value")
    ax_first.set_ylabel(y_label)

    # 4. Plot the second graph only if needed
    if transform in ["log", "log1p"]:
        if transform == "log":
            transformed_target = np.log(target_col)
            title_label = f"log({target})"
        else:
            transformed_target = np.log1p(target_col)
            title_label = f"log1p({target})"

        sns.histplot(transformed_target, kde=(kind == "continuous"), color="lightcoral", ax=ax[1])

        ax[1].set_title(f"Distribution of {title_label}")
        ax[1].set_xlabel("Target Value")
        ax[1].set_ylabel(y_label)

    plt.show()
    return target_values


@ensure_target_not_included
def calculate_feature_drift(
    x_sample: pd.DataFrame,
    x_evaluation: pd.DataFrame,
    target_name: str | None = None,
    num_bins: int = 10,
) -> pd.DataFrame:
    """
    Distribution drift between two dataframes, one row per column.

    Three metrics, because no single one is trustworthy alone:
      PSI - the industry standard, but sensitive to binning choice.
      JS  - Jensen-Shannon distance, bounded [0, 1], stable when bins are
            degenerate (heavy zero-inflation, many ties, rare categories).
      WD  - Wasserstein distance, needs no bins at all, reported in the
            column's own units. Numeric columns only.

    Numeric columns are binned on quantiles of @x_sample with duplicate edges
    collapsed; if fewer than 3 distinct edges survive, it falls back to
    equal-width. Outer edges are opened to +/- infinity so values beyond
    @x_sample's range are counted rather than silently dropped. Categorical
    columns use one bin per category. Nulls form their own bin in both cases,
    so missingness drift is visible instead of distorting the other bins.

    Args:
        x_sample: baseline data, typically train.
        x_evaluation: the population the model will meet, val or test.
        target_name: column to skip, if the target sits in the frame.
        num_bins: quantile bins for numeric columns.

    Returns:
        DataFrame [PSI, JS, WD, Kind, Bins], sorted by JS descending.
        PSI: < 0.10 stable, 0.10-0.25 moderate, > 0.25 significant.
        JS:  < 0.10 stable, 0.10-0.30 moderate, > 0.30 significant.
        WD:       raw, in the column's own units - for reporting to stakeholders.
        WD_sigma: WD / baseline std - unitless, comparable across columns,
                  and what the decision table branches on (<0.1 negligible,
                  0.1-0.5 noticeable, >0.5 large).
    """
    EPSILON = 1e-6
    rows = {}

    for column in [c for c in x_sample.columns if c in x_evaluation.columns]:
        sample_raw = x_sample[column]
        evaluation_raw = x_evaluation[column]
        sample_values = sample_raw.dropna()
        evaluation_values = evaluation_raw.dropna()

        if len(sample_values) == 0 or len(evaluation_values) == 0:
            rows[column] = (np.nan, np.nan, np.nan, "empty", 0)
            continue

        if pd.api.types.is_numeric_dtype(sample_values):
            edges = np.unique(np.percentile(sample_values, np.linspace(0, 100, num_bins + 1)))

            if len(edges) < 3:
                edges = np.histogram_bin_edges(sample_values, bins=num_bins)

            edges = edges.astype(float)
            edges[0], edges[-1] = -np.inf, np.inf

            expected = np.histogram(sample_values, bins=edges)[0].astype(float)
            actual = np.histogram(evaluation_values, bins=edges)[0].astype(float)
            wd = float(wasserstein_distance(sample_values, evaluation_values))
            sigma = float(sample_values.std())
            wd_sigma = wd / sigma if sigma > 0 else np.nan
            kind = "numeric"
        else:
            expected_counts = sample_values.value_counts()
            actual_counts = evaluation_values.value_counts()

            all_categories = expected_counts.index.union(actual_counts.index)
            expected = expected_counts.reindex(all_categories, fill_value=0).to_numpy().astype(float)
            actual = actual_counts.reindex(all_categories, fill_value=0).to_numpy().astype(float)
            wd = np.nan
            wd_sigma = np.nan
            kind = "categorical"

        expected = np.append(expected, sample_raw.isna().sum())
        actual = np.append(actual, evaluation_raw.isna().sum())

        expected = expected / expected.sum()
        actual = actual / actual.sum()

        safe_expected = np.where(expected == 0, EPSILON, expected)
        safe_actual = np.where(actual == 0, EPSILON, actual)

        psi = float(np.sum((safe_actual - safe_expected) * np.log(safe_actual / safe_expected)))
        js = float(jensenshannon(expected, actual, base=2))

        rows[column] = (psi, js, wd, wd_sigma, kind, len(expected))

    frame = pd.DataFrame(rows, index=["PSI", "JS", "WD", "WD_sigma", "Kind", "Bins"]).T
    for metric in ["PSI", "JS", "WD", "WD_sigma"]:
        frame[metric] = frame[metric].astype(float)

    return frame.sort_values("JS", ascending=False)


# save this to utils !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
def compare_continuous_series_drift(train_series: pd.Series, test_series: pd.Series, num_bins=10):
    """Population stability tool: per-bin train vs test to show the difference between bins, columns sum up to one."""
    values_train = train_series.dropna()
    values_test = test_series.dropna()

    edges = np.unique(np.percentile(values_train, np.linspace(0, 100, num_bins + 1))).astype(float)
    edges[0], edges[-1] = -np.inf, np.inf

    expected = np.histogram(values_train, bins=edges)[0] / len(values_train)
    actual = np.histogram(values_test, bins=edges)[0] / len(values_test)

    labels = [f"({edges[i]:.0f}, {edges[i + 1]:.0f}]" for i in range(len(edges) - 1)]

    return pd.DataFrame({"train": expected, "test": actual}, index=labels).assign(diff=lambda x: x["test"] - x["train"])


# save this to utils !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
def compare_categorical_series_drift(train_series: pd.Series, test_series: pd.Series):
    return (
        pd.concat(
            [
                train_series.value_counts(normalize=True, dropna=False).rename("train"),
                test_series.value_counts(normalize=True, dropna=False).rename("test"),
            ],
            axis=1,
        )
        .fillna(0)
        .assign(diff=lambda x: np.abs(x["test"] - x["train"]))
        .sort_values("diff", ascending=False)
    )


# ─────────────────────────────────────────────────────────────────────────────
# ATOMIC PLOT HELPERS — each draws ONE thing onto a provided ax
# ─────────────────────────────────────────────────────────────────────────────


def plot_hist(series: pd.Series, ax, bins="auto", color="#1f77b4", kde=True, title=None):
    """Histogram (+ optional KDE) of a single series onto ax."""
    sns.histplot(series, kde=kde, ax=ax, bins=bins, color=color)
    if title:
        ax.set_title(title)


def plot_qq(series: pd.Series, ax, title=None):
    """QQ plot against a normal distribution onto ax."""
    stats.probplot(series, plot=ax)
    if title:
        ax.set_title(title)


def plot_box(series, ax, color="#1f77b4", title=None):
    """Vertical boxplot of a single series onto ax."""
    sns.boxplot(y=series, ax=ax, color=color, width=0.4, medianprops={"color": "#e74c3c", "linewidth": 2.5})
    if title:
        ax.set_title(title)


def plot_feature_diagnostics(
    data_frame: pd.DataFrame,
    features: list[str],
    bins: dict | int | None = None,
    transform: Callable | None = None,
    transform_label: str = "Transformed",
    discrete_threshold: int = 15,
    clip_low: float | None = None,
    clip_high: float | None = None,
    target: str | None = None,
):
    """
    Per-feature diagnostics with optional quantile filtering.

    For each feature draws: histogram + QQ + boxplot, plus a scatter against
    the target if given. If `transform` is given, draws a second row with the
    same plots on the transformed feature.

    Args:
        data_frame: the input dataset.
        features: list of column names to inspect.
        bins: optional int (applies to all) or dict {feature: n_bins}. Defaults
          to 'auto'.
        transform: optional callable applied to the feature (e.g. np.log1p,
          np.sqrt).
        transform_label: label shown on the transformed row's titles.
        discrete_threshold: features with fewer unique values disable KDE.
        clip_low: lower quantile threshold (e.g., 0.05 for 5th percentile).
        clip_high: upper quantile threshold (e.g., 0.90 for 90th percentile).
        target: optional target column; adds a 4th plot of the feature vs the
          target (on a random sample of up to 20,000 rows, to keep it fast).
    """
    bins = bins or {}

    for i, feat in enumerate(features):
        series = data_frame[feat].dropna()
        n_cols = 4 if target is not None else 3

        # Calculate quantile boundaries and filter
        lo = series.quantile(clip_low) if clip_low is not None else series.min()
        hi = series.quantile(clip_high) if clip_high is not None else series.max()
        series = series[(series >= lo) & (series <= hi)]

        # Same rows for the scatter, sampled so that large datasets stay fast
        if target is not None:
            scatter_df = pd.DataFrame({feat: series, "__target": data_frame.loc[series.index, target]}).dropna()
            scatter_df = scatter_df.sample(min(20_000, len(scatter_df)), random_state=0)

        series = series.reset_index(drop=True)

        is_discrete = series.nunique() < discrete_threshold

        # Support both int and dict for bin counts
        if isinstance(bins, int):
            bin_number = bins
        elif isinstance(bins, dict):
            bin_number = bins.get(feat, "auto")
        else:
            bin_number = "auto"

        n_rows = 2 if transform is not None else 1
        fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(6 * n_cols, 5 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)

        # Dynamic title indicator if clipped
        clip_str = ""
        if clip_low is not None or clip_high is not None:
            clip_str = f" [{lo:.2f} to {hi:.2f}]"

        # ---- Row 1: raw ----
        plot_hist(
            series,
            axes[0, 0],
            bins=bin_number,
            color="#1f77b4",
            kde=not is_discrete,
            title=f"Raw Distribution{clip_str}",
        )
        plot_qq(series, axes[0, 1], title="Raw QQ Plot")
        plot_box(series, axes[0, 2], color="#1f77b4", title="Raw Boxplot")
        if target is not None:
            plot_scatter(scatter_df, x=feat, y="__target", ax=axes[0, 3], title=f"Raw vs {target}")
            axes[0, 3].set_ylabel(target)

        # ---- Row 2: transformed (optional) ----
        if transform is not None:
            t_series = transform(series)
            plot_hist(
                t_series,
                axes[1, 0],
                bins=bin_number,
                color="#2ca02c",
                kde=not is_discrete,
                title=f"{transform_label} Distribution",
            )
            plot_qq(t_series, axes[1, 1], title=f"{transform_label} QQ Plot")
            plot_box(
                t_series,
                axes[1, 2],
                color="#2ca02c",
                title=f"{transform_label} Boxplot",
            )
            if target is not None:
                plot_scatter(
                    scatter_df.assign(**{feat: transform(scatter_df[feat])}),
                    x=feat,
                    y="__target",
                    ax=axes[1, 3],
                    title=f"{transform_label} vs {target}",
                )
                axes[1, 3].set_ylabel(target)

        fig.suptitle(
            f"{i}. Feature Diagnostics ({feat}; {'discrete' if is_discrete else 'continuous'})",
            fontsize=14,
            fontweight="bold",
            color="#2c3e50",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()


def plot_scatter(data_frame: pd.DataFrame | pd.Series, x: str, y: str, ax, mask: pd.Series | None = None, regline: bool = True, title: str | None = None):
    """Scatter of x vs y onto ax. If mask given (bool Series), masked points are red. regline draws an OLS fit over the UNMASKED points only."""
    if mask is not None:
        plot_df = data_frame[[x, y]].copy()
        plot_df["__mask"] = mask.astype(bool)
        sns.scatterplot(
            data=plot_df,
            x=x,
            y=y,
            hue="__mask",
            palette={False: "#1f77b4", True: "red"},
            ax=ax,
            s=30,
            alpha=0.4,
            legend=False,
            edgecolor="white",
            linewidths=0.5,
        )
        if regline:
            sns.regplot(data=plot_df[~plot_df["__mask"]], x=x, y=y, scatter=False, color="blue", ax=ax)
    else:
        sns.regplot(
            data=data_frame,
            x=x,
            y=y,
            ax=ax,
            scatter=True,
            scatter_kws={"s": 25, "edgecolor": "white", "linewidths": 0.5, "alpha": 0.5},
            line_kws={"color": "blue", "linewidth": 2} if regline else None,
            fit_reg=regline,
        )
    if title:
        ax.set_title(title)

    # Disable scientific notation on numeric axes (dates have no such notation)
    for axis, column in (("x", x), ("y", y)):
        if pd.api.types.is_numeric_dtype(data_frame[column]):
            ax.ticklabel_format(style="plain", useOffset=False, axis=axis)
