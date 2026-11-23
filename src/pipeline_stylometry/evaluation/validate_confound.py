import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC


def build_svc(**model_kwargs):
    params = {"class_weight": "balanced", "max_iter": 5000, "random_state": 42}
    params.update(model_kwargs)
    return LinearSVC(**params)


def check_topic_confound(df):
    table = pd.crosstab(df["translator"], df["topic_group"])
    share = table.div(table.sum(axis=1), axis=0)
    summary = pd.DataFrame({
        "thể loại chính": share.idxmax(axis=1),
        "tỉ lệ thể loại chính": share.max(axis=1).round(3),
        "số thể loại": (table > 0).sum(axis=1),
    })
    return table, summary


def evaluate_topic_holdout(X, y, df, min_class=30, **model_kwargs):
    topics, y, folders = np.asarray(df["topic_group"]), np.asarray(y), np.asarray(df["folder"])
    rows = []
    for topic in pd.unique(topics):
        te = topics == topic
        tr = ~te
        labels = [c for c in np.unique(y[te]) if (y[tr] == c).sum() >= min_class]
        if len(labels) < 2:
            continue
        keep = te & np.isin(y, labels)
        pred = build_svc(**model_kwargs).fit(X[tr], y[tr]).predict(X[keep])
        work = pd.DataFrame({"folder": folders[keep], "y": y[keep], "pred": pred}).groupby("folder").agg(
            y=("y", "first"), pred=("pred", lambda s: s.value_counts().index[0]))
        rows.append({
            "thể loại giữ lại": topic,
            "số chunk test": int(keep.sum()),
            "số tác phẩm": len(work),
            "số dịch giả": len(labels),
            "macro-F1": round(f1_score(y[keep], pred, average="macro", labels=labels, zero_division=0), 4),
            "macro-F1 tác phẩm": round(f1_score(work["y"], work["pred"], average="macro", labels=labels, zero_division=0), 4),
        })
    return pd.DataFrame(rows).sort_values("số chunk test", ascending=False).reset_index(drop=True)


def summarize_topic_holdout(table):
    weights = table["số chunk test"]
    return pd.DataFrame([{
        "số thể loại": len(table),
        "macro-F1 chunk (TB)": round(table["macro-F1"].mean(), 4),
        "macro-F1 chunk (trọng số theo chunk)": round(float(np.average(table["macro-F1"], weights=weights)), 4),
        "macro-F1 tác phẩm (TB)": round(table["macro-F1 tác phẩm"].mean(), 4),
        "macro-F1 tác phẩm (trọng số theo tác phẩm)": round(float(np.average(table["macro-F1 tác phẩm"], weights=table["số tác phẩm"])), 4),
    }])


def evaluate_pair(X_train, y_train, groups, X_test, y_test, pair=("Xuanzang", "Yijing"), seeds=(0, 1, 2), n_splits=5, **model_kwargs):
    y_train, y_test, groups = np.asarray(y_train), np.asarray(y_test), np.asarray(groups)
    tr = np.isin(y_train, pair)
    te = np.isin(y_test, pair)
    X, y, g = X_train[tr], y_train[tr], groups[tr]

    scores = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for a, b in cv.split(X, y, g):
            pred = build_svc(**model_kwargs).fit(X[a], y[a]).predict(X[b])
            scores.append(f1_score(y[b], pred, average="macro"))

    pred = build_svc(**model_kwargs).fit(X, y).predict(X_test[te])
    return {
        "CV macro-F1": round(float(np.mean(scores)), 4),
        "std fold": round(float(np.std(scores)), 4),
        "test macro-F1": round(f1_score(y_test[te], pred, average="macro"), 4),
        "số chunk test": int(te.sum()),
    }


def pair_confusion(y_true, y_pred, pair=("Xuanzang", "Yijing")):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = np.isin(y_true, pair)
    table = pd.crosstab(pd.Series(y_true[mask], name="thực tế"), pd.Series(y_pred[mask], name="dự đoán"))
    return table.div(table.sum(axis=1), axis=0).round(3)


def formula_effect(y_true, y_pred, df):
    temp = pd.DataFrame({"y": np.asarray(y_true), "pred": np.asarray(y_pred), "vị trí": np.asarray(df["formula"])})
    rows = []
    for name, g in temp.groupby("vị trí"):
        rows.append({
            "vị trí": name,
            "số chunk": len(g),
            "accuracy": round(accuracy_score(g["y"], g["pred"]), 4),
            "macro-F1": round(f1_score(g["y"], g["pred"], average="macro", zero_division=0), 4),
        })
    return pd.DataFrame(rows)


def predict_control(model, X_control, df_control):
    pred = model.predict(X_control)
    if hasattr(model, "label_encoder_"):
        pred = model.label_encoder_.inverse_transform(pred.astype(int))
    temp = pd.DataFrame({"folder": df_control["folder"], "thực tế": df_control["translator"], "dự đoán": pred})
    share = pd.crosstab(temp["folder"], temp["dự đoán"], normalize="index").round(3)
    work = temp.groupby("folder").agg(**{
        "thực tế": ("thực tế", "first"),
        "số chunk": ("dự đoán", "size"),
        "dự đoán đa số": ("dự đoán", lambda s: s.value_counts().index[0]),
    })
    work["đúng"] = work["thực tế"] == work["dự đoán đa số"]
    return work.join(share)


def build_families(df, n=4, min_cover=0.3):
    folders = list(dict.fromkeys(df["folder"]))
    parent = {f: f for f in folders}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = find_parallel_works(df, df, n, min_cover)
    for a, b in zip(pairs["tác phẩm"], pairs["tác phẩm giống"]):
        parent[find(a)] = find(b)

    family_id = {}
    for f in folders:
        family_id.setdefault(find(f), len(family_id))
    return df["folder"].map(lambda f: family_id[find(f)])


def work_grams(df, n=4):
    grams = {}
    for folder, texts in df.groupby("folder")["text_clean"]:
        text = "".join(texts)
        grams[folder] = set(hash(text[i:i + n]) for i in range(len(text) - n + 1))
    return grams


def find_parallel_works(df_query, df_train, n=4, min_cover=0.3):
    query, train = work_grams(df_query, n), work_grams(df_train, n)
    q_label = df_query.groupby("folder")["translator"].first()
    t_label = df_train.groupby("folder")["translator"].first()

    rows = []
    for q, q_set in query.items():
        for t, t_set in train.items():
            if q == t or not q_set:
                continue
            cover = len(q_set & t_set) / len(q_set)
            if cover >= min_cover:
                rows.append({"tác phẩm": q, "dịch giả": q_label[q], "tác phẩm giống": t, "dịch giả giống": t_label[t],
                             "tỉ lệ 4-gram trùng": round(cover, 3), "khác dịch giả": q_label[q] != t_label[t]})
    return pd.DataFrame(rows, columns=["tác phẩm", "dịch giả", "tác phẩm giống", "dịch giả giống", "tỉ lệ 4-gram trùng", "khác dịch giả"]
                        ).sort_values("tỉ lệ 4-gram trùng", ascending=False).reset_index(drop=True)
