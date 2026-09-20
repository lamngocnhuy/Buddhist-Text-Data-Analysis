import numpy as np
import pandas as pd


def top_coefficients(model, feature_names, top_k=20, prefix=None):
    names = np.asarray(feature_names)
    coef = model.coef_
    if coef.shape[0] == 1:
        coef = np.vstack([-coef[0], coef[0]])

    rows = []
    for label, weights in zip(model.classes_, coef):
        idx = np.argsort(weights)[::-1]
        if prefix:
            idx = [i for i in idx if names[i].startswith(prefix)]
        for rank, i in enumerate(idx[:top_k], 1):
            block, feature = names[i].split("::", 1)
            rows.append({"dịch giả": label, "hạng": rank, "khối": block, "đặc trưng": feature, "hệ số": round(float(weights[i]), 4)})
    return pd.DataFrame(rows)


def match_markers(coef_table, markers):
    own = markers.groupby("translator")["ngram"].apply(list).to_dict()
    table = coef_table.copy()
    table["số marker TACL chứa"] = [
        sum(feature in m for m in own.get(t, [])) for t, feature in zip(table["dịch giả"], table["đặc trưng"])
    ]
    table["hội tụ"] = table["số marker TACL chứa"] > 0
    return table


def convergence_summary(matched):
    return matched.groupby("dịch giả").agg(**{
        "số đặc trưng top": ("đặc trưng", "size"),
        "số hội tụ với TACL": ("hội tụ", "sum"),
    }).assign(**{"tỉ lệ": lambda t: (t["số hội tụ với TACL"] / t["số đặc trưng top"]).round(3)})


def coef_pivot(coef_table, top_k=15):
    table = coef_table[coef_table["hạng"] <= top_k]
    return table.pivot(index="hạng", columns="dịch giả", values="đặc trưng")
