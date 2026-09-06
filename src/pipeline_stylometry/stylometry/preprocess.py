import json
import re
import unicodedata

import pandas as pd

CJK_RANGES = "\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff"

PUNCTUATION = "，。、；：？！「」『』（）〔〕【】《》〈〉…—·,.;:?!\"'()[]"

PUNCT_MAP = str.maketrans({
    ",": "，", ";": "；", ":": "：", "?": "？", "!": "！", "(": "（", ")": "）",
})

RE_NOT_CJK = re.compile(f"[^{CJK_RANGES}]")
RE_BRACKET = re.compile(r"【[^】]*】|〔[^〕]*〕|\[[^\]]*\]")
RE_NOISE = re.compile(r"[A-Za-z0-9〓▆■□※ ]+")
RE_SPACE = re.compile(r"\s+")
RE_SENTENCE = re.compile(r"[。！？；]+")


def normalize_text(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(PUNCT_MAP)
    text = RE_BRACKET.sub("", text)
    text = RE_NOISE.sub("", text)
    return RE_SPACE.sub("", text)


def clean_text(text):
    return RE_NOT_CJK.sub("", normalize_text(text))


def split_sentences(text):
    return [s for s in RE_SENTENCE.split(text) if s]


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]

    rows = []
    seen = set()
    for entry in data:
        folder = entry.get("folder", "UNKNOWN")
        if folder in seen:
            raise ValueError(f"Folder {folder} xuất hiện nhiều lần trong {path}")
        seen.add(folder)

        for chunk in entry.get("chunks", []):
            meta = chunk.get("metadata", {})
            rows.append({
                "folder": folder,
                "translator": meta.get("translator") or entry.get("translator") or "UNKNOWN",
                "topic_group": entry.get("topic_group", "UNKNOWN"),
                "topic_primary": entry.get("topic_primary", "UNKNOWN"),
                "attribution_status": entry.get("attribution_status", "UNKNOWN"),
                "chunk_size": meta.get("chunk_size"),
                "overlap_ratio": meta.get("overlap_ratio"),
                "text_raw": chunk.get("content", ""),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"Không đọc được chunk nào từ {path}")

    df["chunk_id"] = df["folder"] + "_" + df.groupby("folder").cumcount().astype(str).str.zfill(4)
    return df[["chunk_id", "folder", "translator", "topic_group", "topic_primary", "attribution_status", "chunk_size", "overlap_ratio", "text_raw"]]


def preprocess_chunks(df, min_chars=50):
    df = df.copy()
    df["text_punct"] = df["text_raw"].apply(normalize_text)
    df["text_clean"] = df["text_punct"].apply(lambda t: RE_NOT_CJK.sub("", t))
    df["n_chars"] = df["text_clean"].str.len()
    return df[df["n_chars"] >= min_chars].reset_index(drop=True)


def summarize_chunks(df):
    return {
        "số chunk": len(df),
        "độ dài trung bình": round(df["n_chars"].mean(), 1),
        "số tác phẩm": df["folder"].nunique(),
        "số dịch giả": df["translator"].nunique(),
    }
