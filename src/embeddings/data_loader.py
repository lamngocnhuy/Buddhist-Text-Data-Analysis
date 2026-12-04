import re
import pandas as pd
from utils import config

def normalize_tid(tid: str) -> str:
    tid = str(tid).strip().upper()
    tid = re.sub(r"^T", "", tid)
    m = re.match(r"(\d+)([A-Z]?)(-\d+)?", tid)
    if not m:
        return tid
    return f"T{int(m.group(1)):04d}{m.group(2) or ''}{m.group(3) or ''}"

def to_chunk_level(df: pd.DataFrame) -> pd.DataFrame:
    if "chunks" not in df.columns:
        return df.copy().reset_index(drop=True)
    rows = []
    for _, row in df.iterrows():
        for j, ch in enumerate(row["chunks"]):
            rows.append({
                "folder": row["folder"],
                "translator": row["translator"],
                "topic_group": row["topic_group"],
                "chunk_id": ch.get("chunk_id", j),
                "content": ch["content"],
            })
    return pd.DataFrame(rows)

def download_data():
    missing = [
        path for path in config.DATA_FILES.values()
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        names = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing required data files: {names}")

def load_all_splits():
    download_data()
    train_df = to_chunk_level(pd.read_json(config.DATA_FILES["balanced_train.json"]))
    val_df = to_chunk_level(pd.read_json(config.DATA_FILES["val.json"]))
    test_df = to_chunk_level(pd.read_json(config.DATA_FILES["test.json"]))
    doc_df = pd.read_csv(config.DATA_FILES["cmi_documents.csv"])

    for df_item in (train_df, val_df, test_df):
        df_item["folder"] = df_item["folder"].apply(normalize_tid)
    doc_df["t_id"] = doc_df["t_id"].apply(normalize_tid)

    # Lọc bỏ 4 tác phẩm đối chứng
    train_df = train_df[~train_df["folder"].isin(config.CONTROL_IDS)].reset_index(drop=True)
    val_df = val_df[~val_df["folder"].isin(config.CONTROL_IDS)].reset_index(drop=True)
    test_df = test_df[~test_df["folder"].isin(config.CONTROL_IDS)].reset_index(drop=True)
    doc_df = doc_df[~doc_df["t_id"].isin(config.CONTROL_IDS)].reset_index(drop=True)

    required = {"folder", "translator", "topic_group", "content"}
    for split_name, split_df in (
        ("train", train_df), ("validation", val_df), ("test", test_df)
    ):
        missing = required - set(split_df.columns)
        if missing:
            raise ValueError(f"{split_name} data is missing columns: {sorted(missing)}")
        if split_df.empty:
            raise ValueError(f"{split_name} data contains no chunks")

    if "t_id" not in doc_df or doc_df["t_id"].duplicated().any():
        raise ValueError("CMI document data must contain unique t_id values")

    train_ids = set(train_df["folder"])
    val_ids = set(val_df["folder"])
    test_ids = set(test_df["folder"])
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Train, validation, and test works must be disjoint")

    missing_docs = (train_ids | val_ids | test_ids) - set(doc_df["t_id"])
    if missing_docs:
        raise ValueError(
            "Chunk data contains works missing from CMI documents: "
            f"{sorted(missing_docs)[:10]}"
        )

    train_docs = doc_df[doc_df["t_id"].isin(set(train_df["folder"]))].reset_index(drop=True)
    if set(train_docs["t_id"]) != train_ids:
        raise ValueError("CMI training documents must match the training work IDs")
    return train_df, val_df, test_df, train_docs, doc_df