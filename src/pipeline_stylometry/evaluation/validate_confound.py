import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


def check_topic_confound(df):
    table = pd.crosstab(df["translator"], df["topic_group"])
    share = table.div(table.sum(axis=1), axis=0)

    summary = pd.DataFrame({
        "thể loại chính": share.idxmax(axis=1),
        "tỉ lệ thể loại chính": share.max(axis=1).round(3),
        "số thể loại": (table > 0).sum(axis=1),
    })
    return {"table": table, "summary": summary}


def evaluate_topic_holdout(X, y, df, min_class=30, **model_kwargs):
    topics, y = np.asarray(df["topic_group"]), np.asarray(y)
    params = {"class_weight": "balanced", "max_iter": 5000, "random_state": 42, **model_kwargs}

    rows = []
    for topic in pd.unique(topics):
        te = topics == topic
        tr = ~te
        labels = [c for c in np.unique(y[te]) if (y[tr] == c).sum() >= min_class]
        if len(labels) < 2:
            continue

        keep = te & np.isin(y, labels)
        pred = LinearSVC(**params).fit(X[tr], y[tr]).predict(X[keep])
        rows.append({
            "thể loại giữ lại": topic,
            "số chunk test": int(keep.sum()),
            "số dịch giả": len(labels),
            "macro-F1": round(f1_score(y[keep], pred, average="macro", labels=labels, zero_division=0), 4),
        })
    return pd.DataFrame(rows).sort_values("số chunk test", ascending=False)


def check_punct_contribution(X, y, groups, blocks, feature_names, **model_kwargs):
    stat = list(range(blocks["stat"].start, blocks["stat"].stop))
    punct = [i for i, n in enumerate(feature_names) if n.startswith("stat::") and ("punct" in n or "sent_len" in n or n == "stat::n_sentences")]
    if not punct:
        return None

    params = {"class_weight": "balanced", "max_iter": 5000,
              "random_state": 42, **model_kwargs}

    def cv(cols):
        Xs = normalize(X[:, cols])
        scores = []
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xs, y, groups):
            pred = LinearSVC(**params).fit(Xs[tr], y[tr]).predict(Xs[va])
            scores.append(f1_score(y[va], pred, average="macro"))
        return round(float(np.mean(scores)), 4)

    return {
        "stat đầy đủ": cv(stat),
        "stat bỏ dấu câu": cv([i for i in stat if i not in punct]),
        "chỉ dấu câu": cv(punct),
    }
