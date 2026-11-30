import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, normalize
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

MODEL_NAMES = {"svm": "LinearSVC", "lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}


def build_model(name="svm", C=1.0, class_weight="balanced", max_iter=5000, random_state=42,
                n_estimators=300, max_depth=4, learning_rate=0.2):
    if name == "svm":
        return LinearSVC(C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state)
    if name == "lr":
        return LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state)
    if name == "rf":
        return RandomForestClassifier(n_estimators=n_estimators, class_weight=class_weight, random_state=random_state, n_jobs=-1)
    if name == "xgb":
        return XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                            colsample_bytree=0.3, tree_method="hist", random_state=random_state, n_jobs=-1)
    raise ValueError(f"Không có mô hình {name}")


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
    with open(d / "feature_names.json", encoding="utf-8") as f:
        feature_names = json.load(f)
    with open(d / "config.json", encoding="utf-8") as f:
        config = json.load(f)

    data = {"feature_names": feature_names, "blocks": build_blocks(config["blocks"])}
    for split in ("train", "val", "test", "control"):
        if (d / f"X_{split}.npz").exists():
            df = pd.read_csv(d / f"meta_{split}.csv", encoding="utf-8-sig")
            data[f"X_{split}"] = sparse.load_npz(d / f"X_{split}.npz")
            data[f"y_{split}"] = df["translator"].to_numpy()
            data[f"df_{split}"] = df
    return data


def cross_validate_model(X, y, groups, seeds=(0, 1, 2), n_splits=5, **model_kwargs):
    fold_scores, seed_means = [], []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        scores = []
        for tr, va in cv.split(X, y, groups):
            model = train_model(X[tr], y[tr], **model_kwargs)
            scores.append(f1_score(y[va], predict_labels(model, X[va]), average="macro"))
        fold_scores.extend(scores)
        seed_means.append(np.mean(scores))
    return np.array(fold_scores), np.array(seed_means)


def tune_param(X, y, groups, param, values, seeds=(0, 1), n_splits=5, **model_kwargs):
    model_kwargs.pop(param, None)
    rows = []
    for value in values:
        folds, seed_means = cross_validate_model(X, y, groups, seeds, n_splits, **{param: value}, **model_kwargs)
        rows.append({param: value, "CV macro-F1": round(folds.mean(), 4), "std fold": round(folds.std(), 4), "std seed": round(seed_means.std(), 4)})

    table = pd.DataFrame(rows)
    return table.loc[table["CV macro-F1"].idxmax(), param], table


def tune_C(X, y, groups, C_values=(0.1, 0.3, 1.0, 3.0, 10.0), seeds=(0, 1), n_splits=5, **model_kwargs):
    best_C, table = tune_param(X, y, groups, "C", C_values, seeds, n_splits, **model_kwargs)
    return float(best_C), table


def train_model(X, y, name="svm", **model_kwargs):
    model = build_model(name, **model_kwargs)
    if name == "xgb":
        encoder = LabelEncoder().fit(y)
        model.fit(X, encoder.transform(y), sample_weight=compute_sample_weight("balanced", y))
        model.label_encoder_ = encoder
    else:
        model.fit(X, y)
    return model


def model_classes(model):
    if hasattr(model, "label_encoder_"):
        return list(model.label_encoder_.classes_)
    return list(model.classes_)


def predict_labels(model, X):
    pred = model.predict(X)
    if hasattr(model, "label_encoder_"):
        pred = model.label_encoder_.inverse_transform(pred.astype(int))
    return np.asarray(pred)


def class_scores(model, X):
    if hasattr(model, "decision_function"):
        dec = model.decision_function(X)
        return np.column_stack([-dec, dec]) if dec.ndim == 1 else dec
    return model.predict_proba(X)


def predict_by_work(model, X_test, df_test):
    classes = model_classes(model)
    scores = pd.DataFrame(class_scores(model, X_test), columns=classes)
    scores["folder"] = np.asarray(df_test["folder"])
    scores["pred"] = predict_labels(model, X_test)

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
    labels = np.unique(y_true)
    rng = np.random.default_rng(seed)

    scores = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def compare_blocks(X_train, y_train, groups, blocks, combos, seeds=(0, 1), n_splits=5, **model_kwargs):
    rows = []
    for names in combos:
        Xb = select_columns(X_train, blocks, names)
        folds, _ = cross_validate_model(Xb, y_train, groups, seeds, n_splits, **model_kwargs)
        rows.append({"khối": " + ".join(names), "số chiều": Xb.shape[1], "CV macro-F1": round(folds.mean(), 4), "std fold": round(folds.std(), 4)})
    return pd.DataFrame(rows).sort_values("CV macro-F1", ascending=False)


def evaluate_split(model, X, y, df):
    y_pred = predict_labels(model, X)
    work = predict_by_work(model, X, df)
    return {
        "y_true": np.asarray(y),
        "y_pred": y_pred,
        "f1_chunk": float(f1_score(y, y_pred, average="macro")),
        "work_table": work,
        "f1_work": float(f1_score(work["thực tế"], work["dự đoán"], average="macro")),
        "work_ci95": bootstrap_macro_f1(work.sort_values("folder")["thực tế"], work.sort_values("folder")["dự đoán"]),
        "df": df,
    }


def run_classifier(data, block_names=None, seeds=(0, 1, 2), n_splits=5, groups=None, eval_splits=("val", "test"), **model_kwargs):
    blocks = data["blocks"]
    block_names = tuple(blocks) if block_names is None else tuple(block_names)
    X_train = select_columns(data["X_train"], blocks, block_names)
    if groups is None:
        groups = data["df_train"]["folder"].to_numpy()

    cv_folds, cv_seeds = cross_validate_model(X_train, data["y_train"], groups, seeds, n_splits, **model_kwargs)
    model = train_model(X_train, data["y_train"], **model_kwargs)

    result = {"model": model, "name": model_kwargs.get("name", "svm"), "block_names": block_names, "cv_folds": cv_folds, "cv_seeds": cv_seeds}
    for split in eval_splits:
        if f"X_{split}" in data:
            X = select_columns(data[f"X_{split}"], blocks, block_names)
            result[split] = evaluate_split(model, X, data[f"y_{split}"], data[f"df_{split}"])
    return result


def score_without(split_result, folders):
    keep = ~split_result["df"]["folder"].isin(folders).to_numpy()
    work = split_result["work_table"]
    work = work[~work["folder"].isin(folders)]
    return {
        "F1 chunk": round(f1_score(split_result["y_true"][keep], split_result["y_pred"][keep], average="macro"), 4),
        "F1 tác phẩm": round(f1_score(work["thực tế"], work["dự đoán"], average="macro"), 4),
        "số tác phẩm": len(work),
    }


def score_by_length(split_result, min_chunks=3):
    work = split_result["work_table"]
    rows = []
    for name, part in (("đủ dài", work[work["số chunk"] >= min_chunks]), ("quá ngắn", work[work["số chunk"] < min_chunks])):
        if len(part) == 0:
            continue
        low, high = bootstrap_macro_f1(part["thực tế"], part["dự đoán"])
        rows.append({
            "nhóm": f"{name} (>= {min_chunks} chunk)" if name == "đủ dài" else f"{name} (< {min_chunks} chunk)",
            "số tác phẩm": len(part),
            "accuracy": round(float((part["thực tế"] == part["dự đoán"]).mean()), 4),
            "macro-F1": round(f1_score(part["thực tế"], part["dự đoán"], average="macro"), 4),
            "KTC95": f"{low:.3f} - {high:.3f}",
        })
    return pd.DataFrame(rows)


def summarize_result(result):
    row = {
        "mô hình": MODEL_NAMES[result.get("name", "svm")],
        "khối": " + ".join(result["block_names"]),
        "CV macro-F1": round(result["cv_folds"].mean(), 4),
        "std fold": round(result["cv_folds"].std(), 4),
    }
    for split in ("val", "test"):
        if split in result:
            r = result[split]
            row[f"{split} F1 chunk"] = round(r["f1_chunk"], 4)
            row[f"{split} F1 tác phẩm"] = round(r["f1_work"], 4)
            row[f"{split} KTC95 tác phẩm"] = f"{r['work_ci95'][0]:.3f} - {r['work_ci95'][1]:.3f}"
    return row


def load_model(path):
    return joblib.load(path)


def save_result(result, checkpoint_dir, predictions_dir, name="stylometry"):
    checkpoint_dir, predictions_dir = Path(checkpoint_dir), Path(predictions_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(result["model"], checkpoint_dir / f"{name}_classifier.joblib")
    metrics = summarize_result(result)
    metrics["cv_folds"] = result["cv_folds"].tolist()
    with open(checkpoint_dir / f"{name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    for split in ("val", "test"):
        if split in result:
            r = result[split]
            pred = r["df"][["chunk_id", "folder", "translator", "formula"]].copy()
            pred["predicted"] = r["y_pred"]
            pred.to_csv(predictions_dir / f"{name}_{split}_chunk.csv", index=False, encoding="utf-8-sig")
            r["work_table"].to_csv(predictions_dir / f"{name}_{split}_work.csv", index=False, encoding="utf-8-sig")
    return metrics
