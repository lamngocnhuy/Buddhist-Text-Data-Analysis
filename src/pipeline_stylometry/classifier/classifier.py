import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


def build_model(C=1.0, class_weight="balanced", max_iter=5000, random_state=42):
    return LinearSVC(C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state)


def build_blocks(block_sizes):
    blocks, offset = {}, 0
    for name, size in block_sizes.items():
        blocks[name] = slice(offset, offset + size)
        offset += size
    return blocks


def select_columns(X, blocks, block_names):
    cols = np.concatenate([np.arange(blocks[n].start, blocks[n].stop) for n in block_names])
    return normalize(X[:, cols])


def load_feature_matrix(stylometry_dir):
    d = Path(stylometry_dir)
    df_train = pd.read_csv(d / "meta_train.csv")
    df_test = pd.read_csv(d / "meta_test.csv")

    with open(d / "feature_names.json", encoding="utf-8") as f:
        feature_names = json.load(f)
    with open(d / "config.json", encoding="utf-8") as f:
        config = json.load(f)

    return {
        "X_train": sparse.load_npz(d / "X_train.npz"),
        "X_test": sparse.load_npz(d / "X_test.npz"),
        "y_train": df_train["translator"].to_numpy(),
        "y_test": df_test["translator"].to_numpy(),
        "df_train": df_train,
        "df_test": df_test,
        "feature_names": feature_names,
        "blocks": build_blocks(config["blocks"]),
    }


def cross_validate_model(X, y, groups, seeds=(0, 1, 2), n_splits=5, **model_kwargs):
    fold_scores, seed_means = [], []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        scores = []
        for tr, va in cv.split(X, y, groups):
            model = build_model(**model_kwargs).fit(X[tr], y[tr])
            scores.append(f1_score(y[va], model.predict(X[va]), average="macro"))
        fold_scores.extend(scores)
        seed_means.append(np.mean(scores))
    return np.array(fold_scores), np.array(seed_means)


def tune_C(X, y, groups, C_values=(0.1, 0.3, 1.0, 3.0, 10.0), seeds=(0, 1), n_splits=5, **model_kwargs):
    model_kwargs.pop("C", None)
    rows = []
    for C in C_values:
        folds, seed_means = cross_validate_model(
            X, y, groups, seeds, n_splits, C=C, **model_kwargs)
        rows.append({"C": C, "CV macro-F1": round(folds.mean(), 4), "std fold": round(folds.std(), 4), "std seed": round(seed_means.std(), 4)})

    table = pd.DataFrame(rows)
    best_C = float(table.loc[table["CV macro-F1"].idxmax(), "C"])
    return best_C, table


def train_model(X, y, **model_kwargs):
    return build_model(**model_kwargs).fit(X, y)


def predict_by_work(model, X_test, df_test):
    classes = list(model.classes_)
    dec = model.decision_function(X_test)
    if dec.ndim == 1:
        dec = np.column_stack([-dec, dec])

    scores = pd.DataFrame(dec, columns=classes)
    scores["folder"] = np.asarray(df_test["folder"])
    scores["pred"] = model.predict(X_test)

    rows = []
    for folder, group in scores.groupby("folder"):
        mean_score = group[classes].mean()
        votes = group["pred"].value_counts()
        tied = [c for c in votes.index if votes[c] == votes.iloc[0]]
        best = max(tied, key=lambda c: mean_score[c])
        ranked = mean_score.sort_values(ascending=False)
        rows.append({
            "folder": folder,
            "dự đoán": best,
            "tỉ lệ phiếu": round(votes[best] / len(group), 3),
            "biên": round(float(ranked.iloc[0] - ranked.iloc[1]), 3),
            "hòa phiếu": len(tied) > 1,
        })

    truth = df_test.groupby("folder").agg(**{"thực tế": ("translator", "first"), "số chunk": ("translator", "size")})
    return pd.DataFrame(rows).merge(truth, on="folder")


def bootstrap_macro_f1(y_true, y_pred, n=2000, seed=0):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)

    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(set(y_true[idx])) > 1:
            scores.append(f1_score(y_true[idx], y_pred[idx], average="macro"))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def compare_blocks(X_train, y_train, groups, blocks, combos, seeds=(0, 1), n_splits=5, **model_kwargs):
    rows = []
    for names in combos:
        Xb = select_columns(X_train, blocks, names)
        folds, _ = cross_validate_model(Xb, y_train, groups, seeds, n_splits, **model_kwargs)
        rows.append({"khối": " + ".join(names), "số chiều": Xb.shape[1], "CV macro-F1": round(folds.mean(), 4), "std fold": round(folds.std(), 4)})
    return pd.DataFrame(rows).sort_values("CV macro-F1", ascending=False)


def run_classifier(stylometry_dir, block_names=None, seeds=(0, 1, 2), n_splits=5, **model_kwargs):
    data = load_feature_matrix(stylometry_dir)
    blocks = data["blocks"]
    block_names = tuple(blocks) if block_names is None else block_names

    X_train = select_columns(data["X_train"], blocks, block_names)
    X_test = select_columns(data["X_test"], blocks, block_names)
    y_train, y_test = data["y_train"], data["y_test"]
    groups = data["df_train"]["folder"]

    cv_folds, cv_seeds = cross_validate_model(
        X_train, y_train, groups, seeds, n_splits, **model_kwargs)

    model = train_model(X_train, y_train, **model_kwargs)
    y_pred = model.predict(X_test)
    work = predict_by_work(model, X_test, data["df_test"])
    work_f1 = f1_score(work["thực tế"], work["dự đoán"], average="macro")

    return {
        "model": model,
        "block_names": block_names,
        "cv_folds": cv_folds,
        "cv_seeds": cv_seeds,
        "y_test": y_test,
        "y_pred": y_pred,
        "test_f1_chunk": float(f1_score(y_test, y_pred, average="macro")),
        "work_table": work,
        "test_f1_work": float(work_f1),
        "work_ci95": bootstrap_macro_f1(work["thực tế"], work["dự đoán"]),
        "df_test": data["df_test"],
    }


def load_model(path):
    return joblib.load(path)


def save_result(result, checkpoint_dir, predictions_dir):
    checkpoint_dir, predictions_dir = Path(checkpoint_dir), Path(predictions_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(result["model"], checkpoint_dir / "classifier.joblib")

    metrics = {
        "block_names": list(result["block_names"]),
        "cv_macro_f1": float(result["cv_folds"].mean()),
        "cv_std_fold": float(result["cv_folds"].std()),
        "cv_std_seed": float(result["cv_seeds"].std()),
        "cv_folds": result["cv_folds"].tolist(),
        "test_f1_chunk": result["test_f1_chunk"],
        "test_f1_work": result["test_f1_work"],
        "work_ci95": list(result["work_ci95"]),
    }
    with open(checkpoint_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    pred = result["df_test"][["chunk_id", "folder", "translator"]].copy()
    pred["predicted"] = result["y_pred"]
    pred.to_csv(predictions_dir / "predictions_test.csv", index=False, encoding="utf-8-sig")
    result["work_table"].to_csv(predictions_dir / "predictions_work.csv", index=False, encoding="utf-8-sig")
    return metrics
