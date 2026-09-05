import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from evaluation import evaluate_by_work


def build_model(C=1.0, class_weight="balanced", max_iter=5000, random_state=42):
    return LinearSVC(C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state)


def build_blocks(block_sizes):
    blocks = {}
    offset = 0
    for name, size in block_sizes.items():
        blocks[name] = slice(offset, offset + size)
        offset += size
    return blocks


def select_columns(X, blocks, block_names):
    cols = np.concatenate([np.arange(blocks[name].start, blocks[name].stop) for name in block_names])
    return X[:, cols]


def load_feature_matrix(stylometry_dir):
    stylometry_dir = Path(stylometry_dir)

    X_train = sparse.load_npz(stylometry_dir / "X_train.npz")
    X_test = sparse.load_npz(stylometry_dir / "X_test.npz")
    df_train = pd.read_csv(stylometry_dir / "meta_train.csv")
    df_test = pd.read_csv(stylometry_dir / "meta_test.csv")
    y_train = df_train["translator"].to_numpy()
    y_test = df_test["translator"].to_numpy()

    with open(stylometry_dir / "feature_names.json", encoding="utf-8") as f:
        feature_names = json.load(f)
    with open(stylometry_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    blocks = build_blocks(config["blocks"])

    return X_train, y_train, df_train, X_test, y_test, df_test, feature_names, blocks


def cross_validate_model(X, y, groups, seeds=(0, 1, 2, 3, 4), n_splits=5, **model_kwargs):
    scores = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        model = build_model(**model_kwargs)
        scores.extend(cross_val_score(model, X, y, groups=groups, cv=cv, scoring="f1_macro"))
    return np.array(scores)


def train_model(X, y, **model_kwargs):
    model = build_model(**model_kwargs)
    model.fit(X, y)
    return model


def evaluate_chunk_level(model, X_test, y_test, verbose=True):
    y_pred = model.predict(X_test)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    if verbose:
        print(f"Test macro-F1: {macro_f1:.4f}\n")
        print(classification_report(y_test, y_pred, digits=3))

    return y_pred, macro_f1


def plot_confusion_matrix(y_test, y_pred, save_path=None):
    labels = sorted(set(y_test) | set(y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title("Ma trận nhầm lẫn (cấp chunk)")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return cm


def save_model(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)


def run_classifier(stylometry_dir, block_names=None, checkpoint_dir=None, predictions_dir=None,
                    seeds=(0, 1, 2, 3, 4), n_splits=5, **model_kwargs):
    X_train, y_train, df_train, X_test, y_test, df_test, feature_names, blocks = load_feature_matrix(stylometry_dir)

    if block_names is None:
        block_names = tuple(blocks)
    X_train_sel = select_columns(X_train, blocks, block_names)
    X_test_sel = select_columns(X_test, blocks, block_names)
    print(f"Khối sử dụng: {block_names} ({X_train_sel.shape[1]} chiều)")

    groups_train = df_train["folder"]
    cv_scores = cross_validate_model(X_train_sel, y_train, groups_train,
                                      seeds=seeds, n_splits=n_splits, **model_kwargs)
    print(f"CV macro-F1 ({len(cv_scores)} fold): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    model = train_model(X_train_sel, y_train, **model_kwargs)
    y_pred, test_f1 = evaluate_chunk_level(model, X_test_sel, y_test)

    work_result = evaluate_by_work(df_test, y_test, y_pred)

    result = {
        "model": model,
        "block_names": block_names,
        "cv_scores": cv_scores,
        "y_pred": y_pred,
        "test_macro_f1": test_f1,
        "work_result": work_result,
    }

    if checkpoint_dir:
        checkpoint_dir = Path(checkpoint_dir)
        save_model(model, checkpoint_dir / "classifier.joblib")
        print(f"Đã lưu mô hình vào {checkpoint_dir}")

    if predictions_dir:
        predictions_dir = Path(predictions_dir)
        predictions_dir.mkdir(parents=True, exist_ok=True)

        pred_df = df_test[["chunk_id", "folder", "translator"]].copy()
        pred_df["predicted"] = y_pred
        pred_df.to_csv(predictions_dir / "predictions_test.csv", index=False, encoding="utf-8-sig")

        plot_confusion_matrix(y_test, y_pred, save_path=predictions_dir / "confusion_matrix.png")
        print(f"Đã lưu dự đoán vào {predictions_dir}")

    return result
