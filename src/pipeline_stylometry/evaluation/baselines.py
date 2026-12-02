import numpy as np
import pandas as pd

from classifier import select_columns, evaluate_split, train_model, MODEL_NAMES


class MajorityModel:
    def __init__(self, label, classes):
        self.label = label
        self.classes_ = np.array(sorted(classes))

    def predict(self, X):
        return np.full(X.shape[0], self.label)

    def decision_function(self, X):
        scores = np.zeros((X.shape[0], len(self.classes_)))
        scores[:, list(self.classes_).index(self.label)] = 1.0
        return scores


class DeltaModel:
    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array(sorted(set(y)))
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        Z = (X - self.mean_) / self.std_
        self.centroids_ = np.array([Z[y == c].mean(axis=0) for c in self.classes_])
        return self

    def distances(self, X):
        Z = (X - self.mean_) / self.std_
        return np.array([np.abs(Z - c).mean(axis=1) for c in self.centroids_]).T

    def decision_function(self, X):
        return -self.distances(X)

    def predict(self, X):
        return self.classes_[self.distances(X).argmin(axis=1)]


def majority_label(split_csv):
    split = pd.read_csv(split_csv, encoding="utf-8-sig")
    train = split[split["split"].str.lower() == "train"]
    return train.groupby("translator")["n_chunks"].sum().idxmax()


def delta_features(data, kind, top_k=300):
    blocks = data["blocks"]
    out = {}
    for split in ("train", "val", "test"):
        X = data[f"X_{split}"]
        if kind == "fw":
            cols = X[:, blocks["fw"]]
        else:
            cols = X[:, blocks["char"]][:, :top_k]
        out[split] = np.asarray(cols.todense())
    return out


def summarize_row(name, feature_label, results):
    row = {"mô hình": name, "đặc trưng": feature_label}
    for split, r in results.items():
        row[f"{split} F1 chunk"] = round(r["f1_chunk"], 4)
        row[f"{split} F1 tác phẩm"] = round(r["f1_work"], 4)
        row[f"{split} KTC95 tác phẩm"] = f"{r['work_ci95'][0]:.3f} - {r['work_ci95'][1]:.3f}"
        work = r["work_table"]
        row[f"{split} accuracy tác phẩm"] = round(float((work["thực tế"] == work["dự đoán"]).mean()), 4)
    return row


def run_majority(data, split_csv):
    model = MajorityModel(majority_label(split_csv), np.unique(data["y_train"]))
    results = {}
    for split in ("val", "test"):
        results[split] = evaluate_split(model, data[f"X_{split}"], data[f"y_{split}"], data[f"df_{split}"])
    return summarize_row(f"Lớp đa số ({model.label})", "-", results)


def run_delta(data, kind, top_k=300):
    feats = delta_features(data, kind, top_k)
    model = DeltaModel().fit(feats["train"], data["y_train"])
    results = {}
    for split in ("val", "test"):
        results[split] = evaluate_split(model, feats[split], data[f"y_{split}"], data[f"df_{split}"])
    label = "60 hư từ" if kind == "fw" else f"{top_k} n-gram ký tự phổ biến nhất"
    return summarize_row("Burrows' Delta", label, results)


def run_supervised(data, name, block_names, **model_kwargs):
    model = train_model(select_columns(data["X_train"], data["blocks"], block_names), data["y_train"], name=name, **model_kwargs)
    results = {}
    for split in ("val", "test"):
        X = select_columns(data[f"X_{split}"], data["blocks"], block_names)
        results[split] = evaluate_split(model, X, data[f"y_{split}"], data[f"df_{split}"])
    return summarize_row(MODEL_NAMES[name], " + ".join(block_names), results)
