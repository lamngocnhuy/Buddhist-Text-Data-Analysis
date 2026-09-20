from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score


def make_test_manifest(df, path):
    manifest = df[["chunk_id", "folder", "translator", "n_chars", "formula"]].copy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False, encoding="utf-8-sig")
    return manifest.groupby("translator").agg(**{"số tác phẩm": ("folder", "nunique"), "số chunk": ("chunk_id", "size")})


def export_predictions(y_pred, scores, classes, df, path, branch="stylometry"):
    out = df[["chunk_id", "folder", "translator"]].copy()
    out["predicted"] = np.asarray(y_pred)
    out["correct"] = out["predicted"] == out["translator"]
    out["branch"] = branch
    for i, c in enumerate(classes):
        out[f"score_{c}"] = np.round(scores[:, i], 5)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return out


def align_predictions(pred_a, pred_b):
    cols = ["chunk_id", "folder", "translator", "predicted"]
    merged = pred_a[cols].merge(pred_b[cols], on=["chunk_id", "folder", "translator"], suffixes=("_a", "_b"))
    return merged


def mcnemar_test(pred_a, pred_b, name_a="A", name_b="B"):
    m = align_predictions(pred_a, pred_b)
    ok_a = m["predicted_a"] == m["translator"]
    ok_b = m["predicted_b"] == m["translator"]
    only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return pd.DataFrame([{
        "số chunk chung": len(m),
        f"F1 {name_a}": round(f1_score(m["translator"], m["predicted_a"], average="macro"), 4),
        f"F1 {name_b}": round(f1_score(m["translator"], m["predicted_b"], average="macro"), 4),
        f"chỉ {name_a} đúng": only_a,
        f"chỉ {name_b} đúng": only_b,
        "p-value McNemar": round(float(p), 6),
    }])


def compare_by_translator(pred_a, pred_b, name_a="A", name_b="B"):
    m = align_predictions(pred_a, pred_b)
    labels = sorted(m["translator"].unique())
    return pd.DataFrame({
        "dịch giả": labels,
        f"F1 {name_a}": np.round(f1_score(m["translator"], m["predicted_a"], labels=labels, average=None), 3),
        f"F1 {name_b}": np.round(f1_score(m["translator"], m["predicted_b"], labels=labels, average=None), 3),
    })


def compare_by_work(work_a, work_b, name_a="A", name_b="B"):
    m = work_a[["folder", "thực tế", "dự đoán"]].merge(work_b[["folder", "dự đoán"]], on="folder", suffixes=(f" {name_a}", f" {name_b}"))
    m[f"đúng {name_a}"] = m[f"dự đoán {name_a}"] == m["thực tế"]
    m[f"đúng {name_b}"] = m[f"dự đoán {name_b}"] == m["thực tế"]
    return m[m[f"đúng {name_a}"] != m[f"đúng {name_b}"]].reset_index(drop=True)
