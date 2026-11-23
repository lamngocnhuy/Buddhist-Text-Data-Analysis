import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from stylometry import fit_features, transform_features, preprocess_chunks, drop_folders
from classifier import select_columns, train_model, predict_labels, predict_by_work


def score_split(model, X, y, df):
    pred = predict_labels(model, X)
    work = predict_by_work(model, X, df)
    labels = sorted(np.unique(y))
    scores = {
        "F1 chunk": f1_score(y, pred, average="macro"),
        "F1 tác phẩm": f1_score(work["thực tế"], work["dự đoán"], average="macro"),
    }
    for label, value in zip(labels, f1_score(y, pred, labels=labels, average=None)):
        scores[f"dịch giả::{label}"] = value
    return scores


def sample_works(df, fraction, seed):
    rng = np.random.default_rng(seed)
    keep = []
    for _, group in df.groupby("translator"):
        works = group["folder"].unique()
        n = max(1, int(round(len(works) * fraction)))
        keep.extend(rng.choice(works, n, replace=False))
    return np.isin(df["folder"], keep)


def learning_curve(data, block_names, fractions=(0.25, 0.5, 0.75, 1.0), seeds=(0, 1, 2), splits=("val", "test"), **model_kwargs):
    blocks = data["blocks"]
    X_train = select_columns(data["X_train"], blocks, block_names)
    X_eval = {s: select_columns(data[f"X_{s}"], blocks, block_names) for s in splits}
    rows = []
    for fraction in fractions:
        for seed in (seeds if fraction < 1 else seeds[:1]):
            mask = sample_works(data["df_train"], fraction, seed)
            model = train_model(X_train[mask], data["y_train"][mask], **model_kwargs)
            sub = data["df_train"][mask]
            row = {
                "tỉ lệ": fraction,
                "seed": seed,
                "số tác phẩm": sub["folder"].nunique(),
                "số tác phẩm ít nhất của 1 dịch giả": int(sub.groupby("translator")["folder"].nunique().min()),
                "số chunk": int(mask.sum()),
            }
            for split in splits:
                for name, value in score_split(model, X_eval[split], data[f"y_{split}"], data[f"df_{split}"]).items():
                    row[f"{split} {name}"] = value
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_curve(curve):
    value_cols = [c for c in curve.columns if c.endswith("F1 chunk") or c.endswith("F1 tác phẩm")]
    mean = curve.groupby("tỉ lệ")[value_cols].mean().round(4)
    std = curve.groupby("tỉ lệ")[value_cols].std().fillna(0).round(4)
    size = curve.groupby("tỉ lệ")[["số tác phẩm", "số tác phẩm ít nhất của 1 dịch giả", "số chunk"]].mean().round(0).astype(int)
    out = size.join(mean)
    for c in value_cols:
        out[c + " (std)"] = std[c]
    return out.reset_index()


def summarize_by_translator(curve, split="test"):
    prefix = f"{split} dịch giả::"
    cols = [c for c in curve.columns if c.startswith(prefix)]
    table = curve.groupby("tỉ lệ")[cols].mean().round(4)
    table.columns = [c[len(prefix):] for c in cols]
    return table.reset_index()


def rebuild_works(df_raw, source_overlap):
    rows = []
    for folder, group in df_raw.groupby("folder", sort=False):
        parts = group["text_raw"].tolist()
        rows.append({
            "folder": folder,
            "translator": group["translator"].iloc[0],
            "topic_group": group["topic_group"].iloc[0],
            "attribution_status": group["attribution_status"].iloc[0],
            "text_raw": parts[0] + "".join(p[source_overlap:] for p in parts[1:]),
        })
    return pd.DataFrame(rows)


def cut_works(works, size, overlap_ratio=0.1):
    step = size - int(size * overlap_ratio)
    rows = []
    for _, w in works.iterrows():
        text = w["text_raw"]
        for k, start in enumerate(range(0, len(text), step)):
            rows.append({
                "folder": w["folder"],
                "translator": w["translator"],
                "topic_group": w["topic_group"],
                "attribution_status": w["attribution_status"],
                "text_raw": text[start:start + size],
                "chunk_id": f"{w['folder']}_{k:04d}",
            })
            if start + size >= len(text):
                break
    return pd.DataFrame(rows)


def balance_chunks(df):
    cap = int(df.groupby("translator").size().min())
    parts = []
    for _, group in df.groupby("translator"):
        sizes = group.groupby("folder", sort=False).size()
        share = np.maximum(1, np.round(cap * sizes / sizes.sum())).astype(int)
        for folder, n in share.items():
            chunks = group[group["folder"] == folder]
            n = min(n, len(chunks))
            parts.append(chunks.iloc[np.linspace(0, len(chunks) - 1, n).astype(int)])
    return pd.concat(parts, ignore_index=True)


def chunk_size_curve(raw, sizes, block_names, feature_params, exclude_folders=(), min_ratio=0.6,
                     source_overlap=50, overlap_ratio=0.1, **model_kwargs):
    works = {s: rebuild_works(drop_folders(df, exclude_folders), source_overlap) for s, df in raw.items()}
    rows = []
    for size in sizes:
        min_chars = int(size * min_ratio)
        dfs = {s: preprocess_chunks(cut_works(w, size, overlap_ratio), min_chars) for s, w in works.items()}
        dfs["train"] = balance_chunks(dfs["train"])
        state = fit_features(dfs["train"], None, **feature_params)
        X, blocks = {}, None
        for s, df in dfs.items():
            X[s], _, blocks = transform_features(df, state)
        model = train_model(select_columns(X["train"], blocks, block_names), dfs["train"]["translator"].to_numpy(), **model_kwargs)
        row = {"cỡ chunk": size, "số chunk train": len(dfs["train"]), "số chunk val": len(dfs["val"]), "số chunk test": len(dfs["test"])}
        for s in ("val", "test"):
            scores = score_split(model, select_columns(X[s], blocks, block_names), dfs[s]["translator"].to_numpy(), dfs[s])
            for name, value in scores.items():
                if name.startswith("F1"):
                    row[f"{s} {name}"] = round(value, 4)
        rows.append(row)
    return pd.DataFrame(rows)
