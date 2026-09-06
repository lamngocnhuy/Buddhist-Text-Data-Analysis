import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_selection import f_classif


def column_stats(X):
    if sparse.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
        var = np.maximum(mean_sq - mean ** 2, 0)
        nonzero = np.asarray((X != 0).sum(axis=0)).ravel() / X.shape[0]
    else:
        mean, var, nonzero = X.mean(axis=0), X.var(axis=0), (X != 0).mean(axis=0)
    return mean, var, nonzero


def check_feature_matrix(X, y):
    _, var, nonzero = column_stats(X)
    data = X.data if sparse.issparse(X) else X
    labels, counts = np.unique(y, return_counts=True)

    return {
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "sparsity": float(1 - nonzero.mean()),
        "samples_per_feature": X.shape[0] / X.shape[1],
        "n_nan": int(np.isnan(data).sum()),
        "n_inf": int(np.isinf(data).sum()),
        "n_constant": int((var == 0).sum()),
        "n_all_zero": int((nonzero == 0).sum()),
        "class_distribution": dict(zip(labels.tolist(), counts.tolist())),
        "imbalance_ratio": float(counts.max() / counts.min()),
    }


def block_stats(X, blocks):
    _, var, nonzero = column_stats(X)
    return pd.DataFrame([{
        "khối": name,
        "số chiều": sl.stop - sl.start,
        "độ thưa": round(1 - nonzero[sl].mean(), 4),
        "phương sai TB": round(float(var[sl].mean()), 4),
    } for name, sl in blocks.items()])


def compare_train_test(X_train, X_test, feature_names, top_k=10):
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Số chiều train/test không khớp, extractor đã bị fit lại trên test.")

    mean_tr, var_tr, nonzero_tr = column_stats(X_train)
    mean_te, _, nonzero_te = column_stats(X_test)
    drift = np.abs(mean_tr - mean_te) / (np.sqrt(var_tr) + 1e-9)
    top_idx = np.argsort(drift)[::-1][:top_k]

    return {
        "drift_mean": float(drift.mean()),
        "n_drift_high": int((drift > 1).sum()),
        "n_unused_in_test": int(((nonzero_tr > 0) & (nonzero_te == 0)).sum()),
        "top_drift": pd.DataFrame({
            "đặc trưng": [feature_names[i] for i in top_idx],
            "độ lệch": drift[top_idx].round(3),
        }),
    }


def check_leakage(df_train, df_test):
    train_folders, test_folders = set(df_train["folder"]), set(df_test["folder"])
    return {
        "n_folders_train": len(train_folders),
        "n_folders_test": len(test_folders),
        "overlap_folders": sorted(train_folders & test_folders),
        "n_duplicate_chunks": len(set(df_train["text_clean"]) & set(df_test["text_clean"])),
    }


def _work_vectors(X, df, sl=None):
    if sl is not None:
        X = X[:, sl]
    folders = np.asarray(df["folder"])
    works = list(dict.fromkeys(folders.tolist()))

    rows, labels = [], []
    for w in works:
        mask = folders == w
        rows.append(np.asarray(X[mask].mean(axis=0)).ravel())
        labels.append(df.loc[mask, "translator"].iloc[0])

    V = np.vstack(rows)
    return works, V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9), labels


def check_content_overlap(X_train, df_train, X_test, df_test, blocks=None, threshold=0.9):
    sl = blocks["char"] if blocks and "char" in blocks else None
    tr_works, V_tr, tr_labels = _work_vectors(X_train, df_train, sl)
    te_works, V_te, te_labels = _work_vectors(X_test, df_test, sl)
    sim = V_te @ V_tr.T

    best = sim.argmax(axis=1)
    table = pd.DataFrame({
        "tác phẩm test": te_works,
        "dịch giả": te_labels,
        "giống nhất ở train": [tr_works[j] for j in best],
        "dịch giả train": [tr_labels[j] for j in best],
        "cosine": sim[np.arange(len(te_works)), best].round(3),
    })
    table["khác dịch giả"] = table["dịch giả"] != table["dịch giả train"]
    table = table.sort_values("cosine", ascending=False)

    return {
        "table": table,
        "risky": table[(table["cosine"] >= threshold) & table["khác dịch giả"]],
        "mean_cosine": float(table["cosine"].mean()),
    }


def summarize_split(df_train, df_test):
    def count(df, prefix):
        return df.groupby("translator").agg(**{
            f"{prefix}_works": ("folder", "nunique"),
            f"{prefix}_chunks": ("folder", "size"),
        })

    table = count(df_train, "train").join(count(df_test, "test"), how="outer")
    table = table.fillna(0).astype(int)
    table["test_work_pct"] = (table["test_works"] / (table["train_works"] + table["test_works"]) * 100).round(1)
    table["test_chunk_pct"] = (table["test_chunks"] / (table["train_chunks"] + table["test_chunks"]) * 100).round(1)
    return table.sort_values("train_chunks", ascending=False)


def top_features_by_anova(X, y, feature_names, top_k=20):
    _, var, _ = column_stats(X)
    valid = np.flatnonzero(var > 0)

    scores = np.zeros(X.shape[1])
    scores[valid], _ = f_classif(X[:, valid], y)
    scores = np.nan_to_num(scores)

    top_idx = np.argsort(scores)[::-1][:top_k]
    return pd.DataFrame({
        "đặc trưng": [feature_names[i] for i in top_idx],
        "điểm F": scores[top_idx].round(2),
    })
