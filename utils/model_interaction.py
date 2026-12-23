from collections.abc import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd


def month_folds(df, val_months=("2019-01", "2019-02", "2019-03")):
    """
    Expanding window cross-validation month producer as we cannot use the future to predict today.

    For each validation month, returns:
        - current val date label        (for logging and printing)
        - train months                  (everything before the current validation month to avoid leakage)
        - an early stopping month       (one month before validation month begins, to know when to stop training before it overfits)
        - validation months             (validation months to evaluate)

    """
    for m in val_months:
        # current validation month: when it begins and ends
        start = pd.Timestamp(m, tz="UTC")
        end = start + pd.offsets.MonthBegin(1)

        # cross validation
        es_start = start - pd.offsets.MonthBegin(1)
        tr = df[df.index < es_start]
        es = df[(df.index >= es_start) & (df.index < start)]
        va = df[(df.index >= start) & (df.index < end)]

        yield m, tr, es, va


def run_ablation(
    features: list[str],
    candidates: list[str | tuple[str, ...]],
    refit_func: Callable[[list[str], int], list[float]],
    seeds: tuple[int, ...] = (42, 1, 7),
    loss_postfix: str = "mae",
) -> pd.DataFrame:
    # 1. Normalize candidates: wrap single strings into 1-element tuples
    normalized_candidates: list[tuple[str, ...]] = [(c,) if isinstance(c, str) else tuple(c) for c in candidates]

    # 2. Build configurations
    configurations = [("(none — baseline)", ())] + [(" + ".join(c), c) for c in normalized_candidates]

    month_scores = {}
    for label, dropped in configurations:
        kept = [f for f in features if f not in dropped]
        month_scores[label] = np.mean([refit_func(kept, seed) for seed in seeds], axis=0)

    baseline = month_scores["(none — baseline)"]
    rows = []
    for label, scores in month_scores.items():
        change = scores - baseline
        change_se = change.std(ddof=1) / np.sqrt(len(change))
        rows.append(
            {
                "dropped": label,
                f"val_{loss_postfix}": scores.mean(),
                f"{loss_postfix}_change": change.mean(),
                f"2 × {loss_postfix}_change_se": 2 * change_se,
                f"{loss_postfix}_change_pct": 100 * change.mean() / baseline.mean(),
                "months_worse": int((change > 0).sum()),
                "worst_month_change": change.max(),
            },
        )

    return pd.DataFrame(rows)


def pinball_pct(y, y_hat, q):
    """Pinball loss in percentages."""
    diff = y - y_hat
    loss = np.maximum(q * diff, (q - 1) * diff)
    return np.mean(loss / y) * 100


def score_change_target(df: pd.DataFrame, features: list[str], lgb_params: dict, val_months: tuple, target: str, seed: int = 42):
    """For each validation month: train on `target_change`, score the level (reference + prediction · scale) with pinball_pct at q = 0.5."""
    maes = []
    for m, train_rows, early_stopping_rows, val_rows in month_folds(df=df, val_months=val_months):
        # drop the rows where the target is null
        train_rows = train_rows.dropna(subset=["target_change"])
        early_stopping_rows = early_stopping_rows.dropna(subset=["target_change"])
        val_rows = val_rows.dropna(subset=["target_change"])

        # drop interpolated rows (reliability)
        val_rows = val_rows[~val_rows["load_imputed"]]

        # fit
        model = lgb.LGBMRegressor(**{**lgb_params, "random_state": seed})
        model.fit(
            train_rows[features],
            train_rows["target_change"],
            eval_set=[(early_stopping_rows[features], early_stopping_rows["target_change"])],
            eval_names=["early_stopping"],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        # the model predicts the change in units of the country's training mean → back to MW, then back to the level
        forecast = val_rows["reference"] + model.predict(val_rows[features]) * val_rows["scale"]
        # custom pinball loss at 0.5 percentile
        maes.append(pinball_pct(val_rows[target], forecast, q=0.5))
    return maes


# bins all categorical nulls into a separate "missing" category required by catboost, it doesn't do it on its own
def fill_categorical_nulls(df, columns):
    df = df.copy()
    for column in columns:
        df[column] = df[column].astype(str).fillna("missing").replace("nan", "missing")
    return df
