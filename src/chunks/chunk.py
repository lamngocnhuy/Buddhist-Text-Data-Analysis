from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from pathlib import Path
import json
import re
import pandas as pd
import logging
from utils.config import (RAW_DIR, CHUNKS_DIR, MERGED_FILE, MAPPING_CSV)
logging.getLogger("langchain_text_splitters").setLevel(logging.ERROR)

def normalize_tid(tid):
    """Chuẩn hóa t_id thành định dạng Txxxx[A-Z][-n] (ví dụ: T0001, T0001A, T0001-2)."""
    tid = str(tid).strip().upper()
    tid = re.sub(r"^T", "", tid)
    match = re.match(r"(\d+)([A-Z]?)(-\d+)?", tid)
    if match:
        num = int(match.group(1))
        letter = match.group(2) or ""
        suffix = match.group(3) or ""
        return f"T{num:04d}{letter}{suffix}"
    return tid


def load_mapping(csv_path: Path) -> pd.DataFrame:
    """Load file mapping CSV và chuẩn hóa cột t_id."""
    mapping_df = pd.read_csv(csv_path)
    mapping_df["t_id"] = mapping_df["t_id"].apply(normalize_tid)
    return mapping_df


def get_valid_cb_files(mapping_df: pd.DataFrame):
    """Lấy danh sách các file CB.txt hợp lệ dựa trên mapping CSV."""
    valid_df = mapping_df[
        (mapping_df["include_core"] == True) &
        (mapping_df["attribution_status"] == "canonical_attribution")
    ]
    valid_folders = set(valid_df["folder"])

    all_cb_files = [p for p in RAW_DIR.rglob("*.txt") if p.name == "CB.txt"]
    valid_cb_files = [p for p in all_cb_files if p.parent.name in valid_folders]

    print(f"Tổng CB.txt: {len(all_cb_files)}")
    print(f"Tổng valid folders với mapping: {len(valid_folders)}")
    print(f"CB.txt khớp với valid folders: {len(valid_cb_files)}")

    return valid_cb_files


def process_txt_file(txt_path: Path, translator: str, chunk_size=500, separators=["。", "\n", "，", ""]):
    """Xử lý một file CB.txt: đọc nội dung, tách thành chunks và save vào file JSON."""
    loader = TextLoader(str(txt_path), encoding="utf-8")
    docs = loader.load()
    chunks = RecursiveCharacterTextSplitter(
        separators=separators,
        chunk_size=chunk_size,
        chunk_overlap=int(chunk_size * 0.1),
        keep_separator=True,
    ).split_documents(docs)

    relative_path = txt_path.relative_to(RAW_DIR)
    output_folder = CHUNKS_DIR / relative_path.parent
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / f"{txt_path.stem}_chunks.json"
    data = [{
            "content": c.page_content,
            "metadata": {**c.metadata, "translator": translator},
        } for c in chunks]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def process_all_cb_files(cb_files, mapping_df: pd.DataFrame):
    """
    Xử lý các file CB.txt hợp lệ: tách thành chunks, gắn tên dịch giả, và save vào file JSON.
    """
    if not cb_files:
        print("Không có file CB.txt nào để xử lý")
        return
    folder_to_translator = dict(zip(mapping_df["folder"], mapping_df["translator"]))
    for cb_path in cb_files:
        folder_name = cb_path.parent.name
        translator = folder_to_translator.get(folder_name, "UNKNOWN")
        process_txt_file(cb_path, translator=translator)


def merge_all_chunks(mapping_df: pd.DataFrame = None):
    """Gộp tất cả các file CB_chunks.json thành một file merged JSON."""
    folder_info = {}
    if mapping_df is not None:
        for _, row in mapping_df.iterrows():
            folder_info[row["folder"]] = {
                "translator": row["translator"],
                "attribution_status": row["attribution_status"],
                "include_core": bool(row["include_core"]),
                "type": row["type"],
                "topic_primary": row["topic_primary"],
            }

    merged = []
    skipped_no_mapping = []

    for chunk_file in CHUNKS_DIR.rglob("CB_chunks.json"):
        folder_name = chunk_file.parent.name
        with open(chunk_file, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        info = folder_info.get(folder_name)
        if mapping_df is not None and info is None:
            skipped_no_mapping.append(folder_name)

        entry = {"folder": folder_name, "chunks": chunks}
        if info:
            entry.update(info)
        merged.append(entry)

    with open(MERGED_FILE, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    if skipped_no_mapping:
        print(f"{len(skipped_no_mapping)} folder không tìm thấy trong mapping CSV: {skipped_no_mapping[:10]}...")


if __name__ == "__main__":
    mapping_df = load_mapping(MAPPING_CSV)
    cb_files = get_valid_cb_files(mapping_df) 

    process_all_cb_files(cb_files, mapping_df)
    merge_all_chunks(mapping_df)