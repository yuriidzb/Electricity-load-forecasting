from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.linalg import qr as scipy_qr
from scipy.stats import chi2_contingency, entropy
from statsmodels.api import add_constant


def _is_categorical_like(s: pd.Series) -> bool:
    """Strings (object or pandas-3 str), pd.Categorical, booleans and 0/1 numeric flags."""
    return (
        isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or pd.api.types.is_bool_dtype(s)
        or (pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) <= 2)
    )


def detect_perfect_multicollinearity_via_rank_qr_decompose(data_frame: pd.DataFrame, max_cardinality: int = 20) -> int:
    n_orig = len(data_frame)

    # 1. Partition non-numeric columns first to prevent row drops from NaNs in skipped text columns
    non_numeric = [c for c in data_frame.columns if not pd.api.types.is_numeric_dtype(data_frame[c])]
    skipped_high = [c for c in non_numeric if data_frame[c].nunique(dropna=True) > max_cardinality]
    skipped_low = [c for c in non_numeric if data_frame[c].nunique(dropna=True) <= max_cardinality]

    if skipped_high:
        print(f"Skipped high-cardinality non-numeric (cardinality > {max_cardinality}). Might be a numeric encoded wrongly: {skipped_high}")
    if skipped_low:
        print(f"Skipped low-cardinality non-numeric (cardinality <= {max_cardinality}): {skipped_low}. Most likely a categorical")

    # 2. Isolate numeric features
    X = data_frame.select_dtypes("number")
    n_cols = X.shape[1]

    if n_cols == 0:
        print("\nWARNING: No numeric features available for QR rank check.")
        return 0

    # 3. Apply list-wise dropna ONLY to numeric features
    if X.isna().any().any():
        X = X.dropna().copy()
        rows_lost = n_orig - len(X)
        pct_lost = (rows_lost / n_orig) * 100 if n_orig > 0 else 0
        print(
            f"WARNING: Nulls detected in numeric features. QR rank check requires a complete matrix.\n"
            f"List-wise dropna() removed {rows_lost} / {n_orig} rows ({pct_lost:.2f}% lost). {len(X)} rows remaining.\n",
        )
    else:
        X = X.copy()

    n_rows = len(X)

    if n_rows == 0:
        print("\nWARNING: Zero rows available after dropna() on numeric features. Cannot perform QR rank check.")
        return 0

    # 4. Warn if sample size N <= feature count p
    if n_rows <= n_cols:
        print(
            f"\nWARNING: Row count ({n_rows}) <= Feature count ({n_cols}). "
            f"Matrix rank is mathematically capped at min(N, p) = {n_rows}. "
            f"Rank deficiency is guaranteed by sample size and does not reflect feature-level collinearity.",
        )

    # Standardize data to prevent extreme scale variance
    std = X.std()
    std[std == 0] = 1.0
    Z = ((X - X.mean()) / std).to_numpy()

    # QR decomposition with column pivoting
    R, piv = scipy_qr(Z, mode="r", pivoting=True)
    diag = np.abs(np.diag(R))

    # Standard numerical rank tolerance (NumPy/SciPy LAPACK convention)
    tol = diag[0] * max(Z.shape) * np.finfo(float).eps
    rank = int(np.sum(diag > tol))

    print(f"\nMatrix rank: {rank} / {n_cols} features")
    if rank < n_cols:
        print(f"Perfect multicollinearity — dependent columns: {[X.columns[i] for i in piv[rank:]]}")
    return rank


def screen_pearson_pairs(
    data_frame: pd.DataFrame,
    is_to_plot: bool = True,
    threshold: float = 0.65,
) -> pd.DataFrame:
    """
    Screens feature pairs with a Pearson correlation coefficient above @threshold.

    Uses pairwise deletion to preserve sample size, skipping non-numeric
    columns automatically.

    Args:
        data_frame (pd.DataFrame): Input dataframe containing features to analyze.
        is_to_plot (bool): Whether to display a correlation heatmap for flagged
          pairs.
        threshold (float): Absolute correlation threshold (|r| >= threshold).

    Returns:
        pd.DataFrame: Pairwise feature correlations meeting the threshold,
        sorted by absolute correlation descending.

    """
    # 1. Identify non-numeric columns and isolate numeric features
    numeric_df = data_frame.select_dtypes(include="number")
    non_numeric = [c for c in data_frame.columns if c not in numeric_df.columns]

    if non_numeric:
        print(f"Skipped non-numeric columns (cannot compute Pearson): {non_numeric}")

    # 2. Guard against insufficient numeric columns
    if numeric_df.shape[1] < 2:
        print(f"\nWARNING: Pearson correlation requires at least 2 numeric columns. Found {numeric_df.shape[1]}.")
        return pd.DataFrame(columns=["Feature 1", "Feature 2", "Correlation"])

    # 3. Compute Pearson matrix using pairwise deletion (no list-wise dropna needed)
    corr_matrix = numeric_df.corr(method="pearson")

    # 4. Extract upper triangle excluding the main diagonal (k=1)
    upper_mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    upper_tri = corr_matrix.where(upper_mask)

    # 5. Flatten to pairwise table
    flat_pairs = upper_tri.stack().reset_index()  # noqa: PD013
    flat_pairs.columns = ["Feature 1", "Feature 2", "Correlation"]

    # 6. Filter pairs by absolute threshold
    filtered_pairs = flat_pairs[flat_pairs["Correlation"].abs() >= threshold].copy()

    if filtered_pairs.empty:
        print(f"No feature pairs found with |Correlation| >= {threshold}")
        return pd.DataFrame(columns=["Feature 1", "Feature 2", "Correlation"])

    # 7. Plot optional heatmap for filtered features
    if is_to_plot:
        high_corr_features = list(set(filtered_pairs["Feature 1"]).union(set(filtered_pairs["Feature 2"])))
        matrix_to_plot = corr_matrix.loc[high_corr_features, high_corr_features]

        plt.figure(figsize=(12, 10))
        sns.heatmap(
            matrix_to_plot,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            linewidths=0.5,
        )
        plt.title(f"Feature Correlation Matrix (|r| >= {threshold})")
        plt.tight_layout()
        plt.show()

    # 8. Return sorted by absolute strength
    return filtered_pairs.sort_values(
        by="Correlation",
        key=abs,
        ascending=False,
    ).reset_index(drop=True)


def perform_advanced_vif_analysis(data_frame: pd.DataFrame) -> pd.DataFrame:
    """
    Performs VIF analysis and evaluates the condition number (kappa) on numeric features.

    Args:
        data_frame (pd.DataFrame): Input dataframe containing predictor
          features.

    Returns:
        pd.DataFrame: Table with columns ["feature", "VIF", "R2"], sorted by VIF
        descending.

    """
    # 1. Filter to numeric features first and report skipped non-numeric columns
    numeric_df = data_frame.select_dtypes(include="number")
    non_numeric = [c for c in data_frame.columns if c not in numeric_df.columns]
    if non_numeric:
        print(f"Skipped non-numeric columns (cannot compute VIF): {non_numeric}")

    # 2. Guard against fewer than 2 numeric columns
    if numeric_df.shape[1] < 2:
        print(f"\nWARNING: VIF analysis requires at least 2 numeric columns. Found {numeric_df.shape[1]}.")
        return pd.DataFrame(columns=["feature", "VIF", "R2"])

    # 3. Clean nulls strictly on numeric columns
    n_orig = len(numeric_df)
    if numeric_df.isna().any().any():
        numeric_df = numeric_df.dropna().copy()
        rows_lost = n_orig - len(numeric_df)
        print(f"WARNING: Nulls detected in numeric features. Applying list-wise dropna() ({rows_lost} rows removed).\n")
    else:
        numeric_df = numeric_df.copy()

    if len(numeric_df) == 0:
        print("\nWARNING: Zero rows remaining after dropna() on numeric features.")
        return pd.DataFrame(columns=["feature", "VIF", "R2"])

    predictors = numeric_df.columns.to_numpy()

    # 4. Fast VIF Calculation via Correlation Matrix Inverse
    corr_matrix = numeric_df.corr().to_numpy()
    try:
        inv_corr = np.linalg.inv(corr_matrix)
        vif_values = np.abs(np.diag(inv_corr))
        r2_values = 1.0 - (1.0 / vif_values)
    except np.linalg.LinAlgError:
        print("\nWARNING: Exact linear dependency detected (singular correlation matrix) — run rank check first.")
        return pd.DataFrame({"feature": predictors, "VIF": np.inf, "R2": 1.0})

    # 5. Diagnostic: Compute Condition Number (kappa) on Mean-Centered & Scaled Design Matrix
    std = numeric_df.std()
    std[std == 0] = 1.0
    z_scaled = (numeric_df - numeric_df.mean()) / std

    x_design = add_constant(z_scaled, prepend=False).to_numpy()
    singular_values = np.linalg.svd(x_design, compute_uv=False)

    min_sv = np.min(singular_values)
    matrix_kappa = (np.max(singular_values) / min_sv) if min_sv > 1e-10 else np.inf

    print(f"Matrix condition number kappa = {matrix_kappa:.2f}")

    # 6. Construct output DataFrame
    vif_df = pd.DataFrame(
        {
            "feature": predictors,
            "VIF": vif_values,
            "R2": r2_values,
        },
    )

    return vif_df.sort_values(by="VIF", ascending=False).reset_index(drop=True)


def cramers_v_bias_corrected(s1: pd.Series, s2: pd.Series) -> float:
    """
    Computes Bergsma's bias-corrected Cramer's V on a pair of categorical Series.

    Performs pairwise deletion of NaNs upfront and warns if either column
    becomes constant after dropping missing values.

    Args:
        s1 (pd.Series): First categorical feature.
        s2 (pd.Series): Second categorical feature.

    Returns:
        float: Bias-corrected Cramer's V in [0.0, 1.0], or np.nan if undefined.

    """
    # 1. Pairwise deletion of NaNs
    pair_df = pd.concat([s1, s2], axis=1).dropna()
    if pair_df.empty:
        return np.nan

    u1 = pair_df.iloc[:, 0]
    u2 = pair_df.iloc[:, 1]

    # 2. Check for constant series after dropna
    if len(u1.dropna().unique()) <= 1 or len(u2.dropna().unique()) <= 1:
        print(f"Skipped constant pair after pairwise dropna: ({s1.name}, {s2.name})")
        return np.nan

    # 3. Construct contingency table
    confusion_matrix = pd.crosstab(u1, u2)
    n = confusion_matrix.to_numpy().sum()

    if n <= 1:
        return np.nan

    r, k = confusion_matrix.shape
    if r <= 1 or k <= 1:
        return np.nan

    # 4. Uncorrected Chi-Square (correction=False prevents Yates' continuity correction)
    chi2 = chi2_contingency(confusion_matrix, correction=False)[0]

    # 5. Bergsma's bias correction for phi^2 and table dimensions
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))

    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)

    min_dim = min(k_corr - 1.0, r_corr - 1.0)
    if min_dim <= 0:
        return np.nan

    v = np.sqrt(phi2_corr / min_dim)
    return float(np.clip(v, 0.0, 1.0))


def screen_categorical_associations_cramers_v_with_bergsmas_bias(df: pd.DataFrame, threshold: float = 0.65) -> pd.DataFrame:
    """
    Screens all categorical pairs whose bias-corrected Cramer's V exceeds @threshold.

    Delegates pairwise null removal, constant checks, and diagnostic logging
    directly to `cramers_v_bias_corrected`.
    """
    output_cols = ["Feature 1", "Feature 2", "Cramers V"]

    # 1. Filter to categorical-like columns (including binary numeric flags)
    cat_cols = [c for c in df.columns if _is_categorical_like(df[c])]

    skipped_cols = [c for c in df.columns if c not in cat_cols]
    if skipped_cols:
        print(f"Skipped continuous numeric/other non-cat. columns: {skipped_cols}")

    if len(cat_cols) < 2:
        print(f"Insufficient categorical columns for pairwise analysis. Found {len(cat_cols)}.")
        return pd.DataFrame(columns=output_cols)

    # 2. Iterate pairwise directly — cramers_v_bias_corrected handles dropna & constant pair logging
    results = []
    for i, col_a in enumerate(cat_cols):
        for col_b in cat_cols[i + 1 :]:
            v = cramers_v_bias_corrected(df[col_a], df[col_b])

            if pd.notna(v) and v >= threshold:
                results.append(
                    {
                        "Feature 1": col_a,
                        "Feature 2": col_b,
                        "Cramers V": v,
                    },
                )

    if not results:
        print(f"No categorical pairs with Cramer's V >= {threshold}")
        return pd.DataFrame(columns=output_cols)

    return pd.DataFrame(results).sort_values(by="Cramers V", ascending=False).reset_index(drop=True)


def compute_adjusted_eta(cat_series: pd.Series, num_series: pd.Series) -> float:
    """
    Computes Adjusted Eta (Correlation Ratio) penalized for category count (k).

    Uses the unbiased variance ratio estimator (Kelley's epsilon-squared /
    adjusted eta) to eliminate artificial inflation caused by high category
    counts (k).

    Args:
        cat_series (pd.Series): Categorical feature.
        num_series (pd.Series): Numeric target/feature.

    Returns:
        float: Adjusted Eta in range [0.0, 1.0], or np.nan if undefined.

    """
    pair_df = pd.concat([cat_series, num_series], axis=1).dropna()
    N = len(pair_df)
    if N == 0:
        return np.nan

    cat = pair_df.iloc[:, 0]
    num = pair_df.iloc[:, 1]

    k = cat.nunique(dropna=True)
    if k <= 1 or (N - k) <= 0:
        return np.nan

    grand_mean = num.mean()
    ss_total = np.sum((num - grand_mean) ** 2)
    if ss_total == 0:
        print(f"Skipped constant numeric series after dropna for pair: ({cat_series.name}, {num_series.name})")
        return np.nan

    group_stats = num.groupby(cat, observed=True).agg(["count", "mean"])
    ss_between = np.sum(group_stats["count"] * (group_stats["mean"] - grand_mean) ** 2)

    # Unbiased variance decomposition
    ms_within = (ss_total - ss_between) / (N - k)
    eta_adj_sq = max(0.0, (ss_between - (k - 1) * ms_within) / ss_total)

    return float(np.sqrt(eta_adj_sq))


def screen_eta_associations(df: pd.DataFrame, threshold: float = 0.65) -> pd.DataFrame:
    """
    Screens all (Categorical, Numeric) feature pairs where Eta exceeds @threshold.

    Performs pairwise deletion of NaNs per feature pair before calculation.
    """
    # 1. Separate categorical and continuous features
    cat_cols = [c for c in df.columns if _is_categorical_like(df[c])]
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in cat_cols]

    if not cat_cols or not num_cols:
        print("Eta screening requires at least 1 categorical and 1 continuous numeric feature.")
        return pd.DataFrame(
            columns=[
                "Categorical",
                "Numeric",
                "Eta",
                "Eta_Squared",
                "Valid Rows",
            ],
        )

    results = []

    # 2. Iterate Cat x Num pairs
    for cat_c, num_c in product(cat_cols, num_cols):
        eta = compute_adjusted_eta(df[cat_c], df[num_c])

        if pd.notna(eta) and eta >= threshold:
            valid_rows = len(df[[cat_c, num_c]].dropna())
            results.append(
                {
                    "Categorical": cat_c,
                    "Numeric": num_c,
                    "Eta": eta,
                    "Eta_Squared": eta**2,
                    "Valid Rows": valid_rows,
                },
            )

    if not results:
        print(f"No (Categorical, Numeric) pairs with Eta >= {threshold}")
        return pd.DataFrame(
            columns=[
                "Categorical",
                "Numeric",
                "Eta",
                "Eta_Squared",
                "Valid Rows",
            ],
        )

    return pd.DataFrame(results).sort_values("Eta", ascending=False).reset_index(drop=True)


def bin_numeric_for_theil(num_series: pd.Series, n_bins: int = 10) -> pd.Series:
    """Standard binning tactic: Quantile binning for information-theoretic metrics."""
    try:
        return pd.qcut(num_series, q=n_bins, labels=False, duplicates="drop")
    except ValueError:  # Fallback if too many identical values break qcut
        return pd.cut(num_series, bins=n_bins, labels=False)


def theil_u(x: pd.Series, y: pd.Series) -> float:
    """
    Computes Theil's U (Uncertainty Coefficient) U(Y|X).

    Measures the proportion of uncertainty (entropy) in Y that is reduced by
    knowing X. Directional, bounded on [0, 1]. Performs pairwise deletion of
    missing values.

    Args:
        x (pd.Series): Independent predictor feature (X).
        y (pd.Series): Target categorical feature (Y).

    Returns:
        float: Theil's U value in [0.0, 1.0], or np.nan if Y has zero entropy.

    """
    # 1. Pairwise Null Removal
    pair_df = pd.concat([x, y], axis=1).dropna()
    if pair_df.empty:
        return np.nan

    clean_x = pair_df.iloc[:, 0]
    clean_y = pair_df.iloc[:, 1]

    # 2. Total Entropy of Y: H(Y)
    y_probs = clean_y.value_counts(normalize=True)
    hy = entropy(y_probs)

    # Constant target has no uncertainty to reduce
    if hy == 0 or np.isnan(hy):
        print(f"Skipped zero-entropy target '{y.name}' (constant column)")
        return np.nan

    # 3. Conditional Entropy H(Y|X) from the (x, y) combinations that actually occur
    joint = pair_df.groupby([clean_x.name, clean_y.name], observed=True).size()
    p_y_given_x = joint / joint.groupby(level=0).transform("sum")
    cond_entropy = -(joint / len(pair_df) * np.log(p_y_given_x)).sum()

    # 4. Calculate U(Y|X) and clip numerical noise
    u = (hy - cond_entropy) / hy
    return float(np.clip(u, 0.0, 1.0))


def screen_theil_u(
    df: pd.DataFrame,
    pairs: list[tuple[str, str]] | None = None,
    threshold: float = 0.65,
) -> pd.DataFrame:
    """
    Screens categorical column pairs for directional uncertainty U(B|A).

    Args:
        df (pd.DataFrame): Input dataframe.
        pairs (list[tuple[str, str]] | None): Explicit list of (A, B) column pairs to
          evaluate bidirectionally as U(B|A) and U(A|B).
        threshold (float): Minimum U(B|A) score filter (default: 0.65).

    Returns:
        pd.DataFrame: Table with columns ["A", "B", "U(B|A)"], sorted by score
        descending.

    """
    output_cols = ["A", "B", "U(B|A)", "A missing, B present"]

    # 1. Determine evaluation pairs
    if pairs is not None:
        eval_pairs = [(a, b) for p in pairs for a, b in (p, p[::-1]) if a in df.columns and b in df.columns]
    else:
        # Use _is_categorical_like to capture StringDtype (pandas 3.0+), Categoricals, Bools, and 0/1 flags
        cat_cols = [c for c in df.columns if _is_categorical_like(df[c])]
        if len(cat_cols) < 2:
            print(f"WARNING: Theil's U screening requires at least 2 categorical columns. Found {len(cat_cols)}.")
            return pd.DataFrame(columns=output_cols)
        eval_pairs = [(a, b) for a, b in product(cat_cols, repeat=2) if a != b]

    if not eval_pairs:
        print("No valid column pairs available for Theil's U screening.")
        return pd.DataFrame(columns=output_cols)

    # 2. Compute U(B|A) for marked pairs
    rows = []
    for a, b in eval_pairs:
        u_val = theil_u(df[a], df[b])
        if not np.isnan(u_val) and u_val >= threshold:
            rows.append(
                {
                    "A": a,
                    "B": b,
                    "U(B|A)": u_val,
                    "A missing, B present": (df[a].isna() & df[b].notna()).mean(),
                }
            )

    if not rows:
        print(f"No feature pairs found meeting U(B|A) >= {threshold}")
        return pd.DataFrame(columns=output_cols)

    return pd.DataFrame(rows).sort_values(by="U(B|A)", ascending=False).reset_index(drop=True)


def composite_key(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Joins several columns into one categorical key; NaN if any part is missing."""
    key = df.groupby(columns, observed=True, dropna=True).ngroup()
    return key.where(df[columns].notna().all(axis=1)).rename(" + ".join(columns))


def screen_composite_theil_u(
    df: pd.DataFrame,
    columns: list[str],
    max_size: int = 2,
    threshold: float = 0.85,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Screens whether combinations of features jointly determine another feature.

    For every column B and every combination of 2..@max_size other columns A:
    U(B|A combined), its noise floor on a shuffled B, the chance-adjusted score,
    and the gain over the best single member of A.

    Args:
        df (pd.DataFrame): categorical features (bin numeric ones first).
        columns (list[str]): features to screen.
        max_size (int): largest number of columns combined into one key.
        threshold (float): minimum U_adj to report.
        seed (int): seed for the shuffle that measures the noise floor.

    Returns:
        pd.DataFrame: one row per (A combined, B), sorted by U_adj descending.

    """
    output_cols = ["A (combined)", "B", "U(B|A)", "U_noise", "U_adj", "best_single_U", "gain", "A missing, B present"]

    # 1. Keep categorical-like columns only
    cat_cols = [c for c in columns if c in df.columns and _is_categorical_like(df[c])]
    skipped = [c for c in columns if c not in cat_cols]
    if skipped:
        print(f"Skipped non-categorical or missing columns (bin numerics first): {skipped}")

    if len(cat_cols) < 3:
        print(f"Composite screening needs at least 3 categorical columns. Found {len(cat_cols)}.")
        return pd.DataFrame(columns=output_cols)

    rng = np.random.default_rng(seed)

    # 2. Single-feature scores, to measure what a combination adds
    single = {(a, b): theil_u(df[a], df[b]) for a in cat_cols for b in cat_cols if a != b}

    rows = []
    for b in cat_cols:
        # 3. One shuffled copy of B per target: any U left against it is chance
        shuffled_b = pd.Series(rng.permutation(df[b].to_numpy()), index=df.index, name=b)
        others = [c for c in cat_cols if c != b]

        for size in range(2, max_size + 1):
            for parts in combinations(others, size):
                key = composite_key(df, list(parts))

                u = theil_u(key, df[b])
                if np.isnan(u):
                    continue

                u_noise = theil_u(key, shuffled_b)
                u_adj = max(0.0, (u - u_noise) / (1 - u_noise)) if u_noise < 1 else 0.0
                best_single = max(single[(p, b)] for p in parts)

                rows.append(
                    {
                        "A (combined)": key.name,
                        "B": b,
                        "U(B|A)": u,
                        "U_noise": u_noise,
                        "U_adj": u_adj,
                        "best_single_U": best_single,
                        "gain": u - best_single,
                        "A missing, B present": (key.isna() & df[b].notna()).mean(),
                    },
                )

    result = pd.DataFrame(rows, columns=output_cols)
    result = result[(result["U_adj"] >= threshold) & (result["gain"] > result["U_noise"])]

    if result.empty:
        print(f"No combinations with U_adj >= {threshold}")
        return pd.DataFrame(columns=output_cols)

    return result.sort_values("U_adj", ascending=False).reset_index(drop=True)
