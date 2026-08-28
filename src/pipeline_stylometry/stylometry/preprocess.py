import json
import re
import unicodedata
import pandas as pd

# Các khoảng Unicode chứa chữ Hán (gồm cả khối mở rộng hay gặp trong CBETA)
CJK_RANGES = "\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff"

# Giữ cả dạng ASCII làm dự phòng: NFKC biến … thành "..." nên vẫn cần dấu chấm ASCII.
PUNCTUATION = "，。、；：？！「」『』（）〔〕【】《》〈〉…—·,.;:?!\"'()[]"

# NFKC chuyển dấu câu fullwidth về ASCII (，-> , ; ？-> ? ; ；-> ; ...).
PUNCT_MAP = str.maketrans({
    ",": "，",
    ";": "；",
    ":": "：",
    "?": "？",
    "!": "！",
    "(": "（",
    ")": "）",
})

RE_NOT_CJK = re.compile(f"[^{CJK_RANGES}]")
RE_PUNCT = re.compile(f"[{re.escape(PUNCTUATION)}]")
RE_BRACKET = re.compile(r"【[^】]*】|〔[^〕]*〕|\[[^\]]*\]")  # nhãn biên tập, dị bản
RE_NOISE = re.compile(r"[A-Za-z0-9〓▆■□※�]+")               # mã kinh, chữ khuyết
RE_SPACE = re.compile(r"\s+")
RE_SENTENCE = re.compile(r"[。！？；]+")


def normalize_text(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(PUNCT_MAP)  # trả dấu câu về dạng CJK, xem PUNCT_MAP
    text = RE_BRACKET.sub("", text)
    text = RE_NOISE.sub("", text)
    text = RE_SPACE.sub("", text)  # bỏ luôn xuống dòng của bản gốc
    return text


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
    for entry in data:
        folder = entry.get("folder", "UNKNOWN")
        for chunk in entry.get("chunks", []):
            meta = chunk.get("metadata", {})
            rows.append({
                "folder": folder,
                "translator": meta.get("translator") or entry.get("translator") or "UNKNOWN",
                "chunk_size": meta.get("chunk_size"),
                "overlap_ratio": meta.get("overlap_ratio"),
                "text_raw": chunk.get("content", ""),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"Không đọc được chunk nào từ {path}")

    # Đánh mã chunk theo dạng T0097_0000, T0097_0001, ...
    df["chunk_id"] = df["folder"] + "_" + df.groupby("folder").cumcount().astype(str).str.zfill(4)
    return df[["chunk_id", "folder", "translator", "chunk_size", "overlap_ratio", "text_raw"]]


def preprocess_chunks(df, min_chars=50, verbose=True):
    df = df.copy()
    df["text_punct"] = df["text_raw"].apply(normalize_text)
    df["text_clean"] = df["text_punct"].apply(lambda t: RE_NOT_CJK.sub("", t))
    df["n_chars"] = df["text_clean"].str.len()

    n_before = len(df)
    df = df[df["n_chars"] >= min_chars].reset_index(drop=True)

    if verbose:
        print(f"Tổng chunk       : {n_before:,}")
        print(f"Bỏ do quá ngắn   : {n_before - len(df):,} (< {min_chars} ký tự)")
        print(f"Còn lại          : {len(df):,}")
        print(f"Độ dài trung bình: {df['n_chars'].mean():.0f} ký tự")
        print(f"Số tác phẩm      : {df['folder'].nunique()} | "f"Số dịch giả: {df['translator'].nunique()}")
    return df
