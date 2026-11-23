import pandas as pd
from sklearn.metrics import accuracy_score


def work_info(df):
    return df.drop_duplicates("folder").set_index("folder")[["topic_group", "attribution_status"]].reset_index()


def confident_errors(work_table, df, min_margin=1.0):
    wrong = work_table[work_table["thực tế"] != work_table["dự đoán"]]
    wrong = wrong[wrong["biên"] >= min_margin].merge(work_info(df), on="folder", how="left")
    cols = ["folder", "thực tế", "dự đoán", "số chunk", "tỉ lệ phiếu", "biên", "topic_group", "attribution_status"]
    return wrong[cols].sort_values("biên", ascending=False).reset_index(drop=True)


def work_errors(work_table, df):
    wrong = work_table[work_table["thực tế"] != work_table["dự đoán"]].merge(work_info(df), on="folder", how="left")
    cols = ["folder", "thực tế", "dự đoán", "số chunk", "tỉ lệ phiếu", "biên", "topic_group"]
    return wrong[cols].sort_values("biên", ascending=False).reset_index(drop=True)


def error_pairs(work_table, df):
    wrong = work_errors(work_table, df)
    pairs = wrong.groupby(["thực tế", "dự đoán", "topic_group"]).agg(**{
        "số tác phẩm": ("folder", "size"),
        "tác phẩm": ("folder", lambda s: ", ".join(s)),
    })
    return pairs.reset_index().sort_values("số tác phẩm", ascending=False).reset_index(drop=True)


def error_by_topic(work_table, df):
    merged = work_table.merge(work_info(df), on="folder", how="left")
    merged["sai"] = merged["thực tế"] != merged["dự đoán"]
    table = merged.groupby("topic_group").agg(**{
        "số tác phẩm": ("folder", "size"),
        "số sai": ("sai", "sum"),
        "tỉ lệ sai": ("sai", "mean"),
        "biên TB": ("biên", "mean"),
    }).round(3)
    return table.sort_values("số sai", ascending=False)


def chunk_score_by_topic(y_true, y_pred, df):
    temp = pd.DataFrame({"y": list(y_true), "pred": list(y_pred), "topic_group": df["topic_group"].to_numpy()})
    rows = []
    for topic, g in temp.groupby("topic_group"):
        rows.append({
            "topic_group": topic,
            "số chunk": len(g),
            "accuracy": round(accuracy_score(g["y"], g["pred"]), 4),
        })
    return pd.DataFrame(rows).sort_values("số chunk", ascending=False).reset_index(drop=True)
