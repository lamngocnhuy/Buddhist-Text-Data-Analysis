import json
import re
import unicodedata

import pandas as pd

CJK = "\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff"
RE_NOT_CJK = re.compile(f"[^{CJK}]")
RE_NOTE = re.compile(r"【[^】]*】|〔[^〕]*〕|\[[^\]]*\]")

OPENING = ("如是我聞", "聞如是", "我聞如是")
CLOSING = ("歡喜奉行", "信受奉行", "作禮而去", "歡喜而去")


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = RE_NOTE.sub("", text)
    return RE_NOT_CJK.sub("", text)


def find_formula(text):
    if any(f in text for f in OPENING):
        return "mở kinh"
    if any(f in text for f in CLOSING):
        return "kết kinh"
    return "giữa kinh"


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]

    rows = []
    for entry in data:
        chunks = entry.get("chunks", [entry])
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            rows.append({
                "folder": entry.get("folder", "UNKNOWN"),
                "translator": entry.get("translator") or meta.get("translator") or "UNKNOWN",
                "topic_group": entry.get("topic_group", "UNKNOWN"),
                "attribution_status": entry.get("attribution_status", "UNKNOWN"),
                "text_raw": chunk.get("content", ""),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"Không đọc được chunk nào từ {path}")
    df["chunk_id"] = df["folder"] + "_" + df.groupby("folder").cumcount().astype(str).str.zfill(4)
    return df


def preprocess_chunks(df, min_chars=300):
    df = df.copy()
    df["text_clean"] = df["text_raw"].apply(clean_text)
    df["n_chars"] = df["text_clean"].str.len()
    df["formula"] = df["text_clean"].apply(find_formula)
    df = df[df["n_chars"] >= min_chars]
    return df.drop(columns="text_raw").reset_index(drop=True)


def drop_folders(df, folders):
    return df[~df["folder"].isin(set(folders))].reset_index(drop=True)


def keep_folders(df, folders):
    return df[df["folder"].isin(set(folders))].reset_index(drop=True)


def summarize_chunks(df):
    return df.groupby("translator").agg(**{
        "số tác phẩm": ("folder", "nunique"),
        "số chunk": ("folder", "size"),
        "độ dài TB": ("n_chars", "mean"),
        "chunk mở kinh": ("formula", lambda s: (s == "mở kinh").sum()),
        "chunk kết kinh": ("formula", lambda s: (s == "kết kinh").sum()),
    }).round(1)
