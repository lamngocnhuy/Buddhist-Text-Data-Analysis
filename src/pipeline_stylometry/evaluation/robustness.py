import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from stylometry import fit_features, transform_features
from classifier import (select_columns, train_model, predict_labels, cross_validate_model,
                        run_classifier, score_by_length)
from .validate_confound import evaluate_topic_holdout, predict_control


def cross_validate_refit(df, groups, block_names, seeds=(0,), n_splits=5, feature_params=None, **model_kwargs):
    feature_params = feature_params or {}
    y, groups = df["translator"].to_numpy(), np.asarray(groups)
    scores = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, va in cv.split(df, y, groups):
            part_tr, part_va = df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)
            state = fit_features(part_tr, None, **feature_params)
            X_tr, _, blocks = transform_features(part_tr, state)
            X_va, _, _ = transform_features(part_va, state)
            model = train_model(select_columns(X_tr, blocks, block_names), y[tr], **model_kwargs)
            pred = predict_labels(model, select_columns(X_va, blocks, block_names))
            scores.append(f1_score(y[va], pred, average="macro"))
    return np.array(scores)


def cv_selection_table(data, groups, block_names, seeds=(0,), n_splits=5, feature_params=None, **model_kwargs):
    X = select_columns(data["X_train"], data["blocks"], block_names)
    before, _ = cross_validate_model(X, data["y_train"], groups, seeds, n_splits, **model_kwargs)
    after = cross_validate_refit(data["df_train"], groups, block_names, seeds, n_splits, feature_params, **model_kwargs)
    return pd.DataFrame([
        {"cách chọn đặc trưng": "trên toàn bộ train", "CV macro-F1": round(before.mean(), 4), "std fold": round(before.std(), 4)},
        {"cách chọn đặc trưng": "trong từng fold", "CV macro-F1": round(after.mean(), 4), "std fold": round(after.std(), 4)},
    ])


def evaluate_variant(data, families, block_names, seeds=(0, 1, 2, 3, 4), n_splits=5, min_chunks=3, **model_kwargs):
    X_train = select_columns(data["X_train"], data["blocks"], block_names)
    folds, seed_means = cross_validate_model(X_train, data["y_train"], families, seeds, n_splits, **model_kwargs)
    result = run_classifier(data, block_names, seeds=(0,), n_splits=2, groups=families, eval_splits=("val",), **model_kwargs)
    result["cv_folds"], result["cv_seeds"] = folds, seed_means
    holdout = evaluate_topic_holdout(X_train, data["y_train"], data["df_train"], **model_kwargs)
    control = predict_control(result["model"], select_columns(data["X_control"], data["blocks"], block_names), data["df_control"])
    long_val = score_by_length(result["val"], min_chunks).iloc[0]
    row = {
        "CV macro-F1 (nhóm họ)": round(folds.mean(), 4),
        "std fold": round(folds.std(), 4),
        "val F1 chunk": round(result["val"]["f1_chunk"], 4),
        "val F1 tác phẩm": round(result["val"]["f1_work"], 4),
        f"val F1 tác phẩm (>={min_chunks} chunk)": long_val["macro-F1"],
        "topic-holdout chunk": round(holdout["macro-F1"].mean(), 4),
        "topic-holdout tác phẩm": round(holdout["macro-F1 tác phẩm"].mean(), 4),
        "control đúng": f"{int(control['đúng'].sum())}/{len(control)}",
    }
    return row, result, holdout, control


def coverage_risk(work_table, margins=None):
    if margins is None:
        margins = np.round(np.arange(0, 2.01, 0.1), 2)
    rows = []
    for m in margins:
        kept = work_table[work_table["biên"] >= m]
        if len(kept) == 0:
            continue
        wrong = work_table[work_table["biên"] < m]
        rows.append({
            "ngưỡng biên": m,
            "độ phủ": round(len(kept) / len(work_table), 3),
            "tỉ lệ sai (nhận)": round(float((kept["thực tế"] != kept["dự đoán"]).mean()), 4),
            "số lỗi bị từ chối": int((wrong["thực tế"] != wrong["dự đoán"]).sum()),
            "số tác phẩm bị từ chối": len(wrong),
        })
    return pd.DataFrame(rows)


def choose_margin(val_work, max_error=0.05, min_coverage=0.5):
    table = coverage_risk(val_work)
    ok = table[(table["tỉ lệ sai (nhận)"] <= max_error) & (table["độ phủ"] >= min_coverage)]
    if len(ok) == 0:
        return float(table.loc[table["tỉ lệ sai (nhận)"].idxmin(), "ngưỡng biên"])
    return float(ok["ngưỡng biên"].min())


def apply_reject(work_table, margin, min_chunks=3):
    out = work_table.copy()
    accepted = (out["biên"] >= margin) & (out["số chunk"] >= min_chunks)
    out["quyết định"] = np.where(accepted, "nhận", "từ chối")
    return out


def reject_summary(work_table):
    rows = []
    for name, part in (("nhận", work_table[work_table["quyết định"] == "nhận"]),
                       ("từ chối", work_table[work_table["quyết định"] == "từ chối"]),
                       ("tất cả", work_table)):
        if len(part) == 0:
            continue
        rows.append({
            "nhóm": name,
            "số tác phẩm": len(part),
            "tỉ lệ": round(len(part) / len(work_table), 3),
            "accuracy": round(float((part["thực tế"] == part["dự đoán"]).mean()), 4),
            "số lỗi": int((part["thực tế"] != part["dự đoán"]).sum()),
        })
    return pd.DataFrame(rows)
