from typing import Dict, Sequence
import numpy as np
import pandas as pd


def validate_feature_matrix(
    X: np.ndarray,
    feature_names: Sequence[str],
    *,
    zero_threshold: float = 0.95,
    near_zero_std: float = 1e-8,
):
    X = np.asarray(X)
    names = list(feature_names)

    if X.ndim != 2:
        raise ValueError(f"Feature matrix must be 2D, got ndim={X.ndim}.")
    if X.shape[1] != len(names):
        raise ValueError(
            f"Feature-name mismatch: X has {X.shape[1]} columns, "
            f"but {len(names)} feature names were supplied."
        )

    finite = np.isfinite(X)
    std = X.std(axis=0)
    zero_ratio = np.mean(X == 0, axis=0)

    report = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "nan_count": int(np.isnan(X).sum()),
        "inf_count": int(np.isinf(X).sum()),
        "feature_names_unique": len(set(names)) == len(names),
        "zero_variance_count": int(np.sum(std == 0)),
        "near_zero_variance_count": int(np.sum(std <= near_zero_std)),
        "high_zero_ratio_count": int(np.sum(zero_ratio >= zero_threshold)),
        "max_zero_ratio": float(zero_ratio.max()) if len(zero_ratio) else 0.0,
        "finite": bool(finite.all()),
    }

    stats = pd.DataFrame(
        {
            "feature_name": names,
            "mean": X.mean(axis=0),
            "std": std,
            "min": X.min(axis=0),
            "median": np.median(X, axis=0),
            "max": X.max(axis=0),
            "zero_ratio": zero_ratio,
        }
    )

    report["feature_stats"] = stats
    report["high_zero_ratio_features"] = stats.loc[
        stats["zero_ratio"] >= zero_threshold, "feature_name"
    ].tolist()
    report["zero_variance_features"] = stats.loc[
        stats["std"] == 0, "feature_name"
    ].tolist()

    return report


def compare_feature_distributions(X_train: np.ndarray, X_test: np.ndarray, feature_names: Sequence[str]):
    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Train/test feature dimensions do not match.")
    if X_train.shape[1] != len(feature_names):
        raise ValueError("Feature-name count does not match matrix width.")

    return pd.DataFrame(
        {
            "feature_name": list(feature_names),
            "train_mean": X_train.mean(axis=0),
            "test_mean": X_test.mean(axis=0),
            "train_std": X_train.std(axis=0),
            "test_std": X_test.std(axis=0),
            "train_zero_ratio": np.mean(X_train == 0, axis=0),
            "test_zero_ratio": np.mean(X_test == 0, axis=0),
        }
    )


def assert_no_group_overlap(train_groups, test_groups):
    overlap = set(map(str, train_groups)).intersection(map(str, test_groups))
    if overlap:
        raise AssertionError(
            f"Train/test source leakage detected: {len(overlap)} overlapping groups."
        )
