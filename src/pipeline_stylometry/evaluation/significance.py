import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

from .compare import align_predictions


def resample_index(clusters, rng):
    names = np.unique(clusters)
    rows = {c: np.where(clusters == c)[0] for c in names}
    pick = rng.choice(names, len(names))
    return np.concatenate([rows[c] for c in pick])


def cluster_bootstrap(y_true, y_pred, clusters, n=2000, seed=0):
    y_true, y_pred, clusters = np.asarray(y_true), np.asarray(y_pred), np.asarray(clusters)
    labels = np.unique(y_true)
    rng = np.random.default_rng(seed)
    f1s, accs = [], []
    for _ in range(n):
        idx = resample_index(clusters, rng)
        f1s.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0))
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
    return {"macro-F1": np.percentile(f1s, [2.5, 97.5]), "accuracy": np.percentile(accs, [2.5, 97.5])}


def ci_table(split_result, n=2000, seed=0):
    work = split_result["work_table"]
    folders = split_result["df"]["folder"].to_numpy()
    levels = {
        "chunk": (split_result["y_true"], split_result["y_pred"], folders),
        "tác phẩm": (work["thực tế"], work["dự đoán"], work["folder"]),
    }
    rows = []
    for level, (y_true, y_pred, clusters) in levels.items():
        ci = cluster_bootstrap(y_true, y_pred, clusters, n, seed)
        labels = np.unique(y_true)
        for metric, value in (("macro-F1", f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
                              ("accuracy", accuracy_score(y_true, y_pred))):
            rows.append({"cấp": level, "chỉ số": metric, "điểm": round(value, 4),
                         "KTC95": f"{ci[metric][0]:.3f} - {ci[metric][1]:.3f}"})
    return pd.DataFrame(rows)


def per_class_table(y_true, y_pred, clusters, n=1000, seed=0):
    y_true, y_pred, clusters = np.asarray(y_true), np.asarray(y_pred), np.asarray(clusters)
    labels = sorted(np.unique(y_true))
    point = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n):
        idx = resample_index(clusters, rng)
        boot.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average=None, zero_division=0))
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "dịch giả": labels,
        "số tác phẩm": [len(np.unique(clusters[y_true == c])) for c in labels],
        "số chunk": [int((y_true == c).sum()) for c in labels],
        "F1": point.round(4),
        "KTC95": [f"{a:.3f} - {b:.3f}" for a, b in zip(low, high)],
    })


def paired_bootstrap(pred_a, pred_b, name_a="A", name_b="B", level="chunk", n=2000, seed=0):
    if level == "chunk":
        m = align_predictions(pred_a, pred_b)
        y, a, b, clusters = m["translator"], m["predicted_a"], m["predicted_b"], m["folder"]
    else:
        m = pred_a[["folder", "thực tế", "dự đoán"]].merge(pred_b[["folder", "dự đoán"]], on="folder", suffixes=("_a", "_b"))
        y, a, b, clusters = m["thực tế"], m["dự đoán_a"], m["dự đoán_b"], m["folder"]

    y, a, b, clusters = np.asarray(y), np.asarray(a), np.asarray(b), np.asarray(clusters)
    labels = np.unique(y)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = resample_index(clusters, rng)
        fa = f1_score(y[idx], a[idx], labels=labels, average="macro", zero_division=0)
        fb = f1_score(y[idx], b[idx], labels=labels, average="macro", zero_division=0)
        diffs.append(fa - fb)
    diffs = np.array(diffs)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return pd.DataFrame([{
        "cấp": level,
        "số mẫu chung": len(m),
        f"F1 {name_a}": round(f1_score(y, a, labels=labels, average="macro", zero_division=0), 4),
        f"F1 {name_b}": round(f1_score(y, b, labels=labels, average="macro", zero_division=0), 4),
        "hiệu F1": round(float(np.mean(diffs)), 4),
        "KTC95 hiệu": f"{low:.3f} - {high:.3f}",
        f"tỉ lệ {name_a} > {name_b}": round(float((diffs > 0).mean()), 3),
    }])


def mcnemar_work(work_a, work_b, name_a="A", name_b="B"):
    m = work_a[["folder", "thực tế", "dự đoán"]].merge(work_b[["folder", "dự đoán"]], on="folder", suffixes=("_a", "_b"))
    ok_a, ok_b = m["dự đoán_a"] == m["thực tế"], m["dự đoán_b"] == m["thực tế"]
    only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return pd.DataFrame([{
        "số tác phẩm chung": len(m),
        f"accuracy {name_a}": round(float(ok_a.mean()), 4),
        f"accuracy {name_b}": round(float(ok_b.mean()), 4),
        f"chỉ {name_a} đúng": only_a,
        f"chỉ {name_b} đúng": only_b,
        "p-value McNemar": round(float(p), 6),
    }])
