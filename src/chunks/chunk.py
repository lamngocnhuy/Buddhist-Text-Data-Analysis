import json
import re
import pandas as pd
from pathlib import Path
from utils.config import (RAW_DIR, CHUNKS_DIR, MERGED_FILE, MAPPING_CSV)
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

def normalize_text(text):
    text = re.sub(r"[ \\t]+", " ", text)
    text = re.sub(r"\\n{2,}", "\\n", text)
    return text.strip()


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
    valid_folders = set(valid_df["t_id"])

    all_cb_files = [p for p in RAW_DIR.rglob("*.txt") if p.name == "CB.txt"]
    valid_cb_files = [p for p in all_cb_files if p.parent.name in valid_folders]

    print(f"Tổng CB.txt: {len(all_cb_files)}")
    print(f"Tổng valid folders với mapping: {len(valid_folders)}")
    print(f"CB.txt khớp với valid folders: {len(valid_cb_files)}")

    return valid_cb_files
import shutil


def copy_valid_cb_files(cb_files):
    """
    Copy các CB.txt hợp lệ sang thư mục core_documents
    trước khi thực hiện chunking.

    Giữ nguyên cấu trúc folder theo t_id:
        RAW_DIR/T0001/CB.txt
        ->
        CORE_DOCUMENTS_DIR/T0001/CB.txt
    """


    copied = 0
    for src_path in cb_files:
        relative_path = src_path.relative_to(RAW_DIR)
        dst_path = Path("D:/project_git/Buddhist-Text-Data-Analysis/data/02_catalogue/filtered") / relative_path
        dst_path.parent.mkdir(parents=True ,exist_ok=True)
        shutil.copy2(src_path,dst_path)
        copied += 1

def sliding_window_chunks(text, chunk_size, overlap_ratio):
    overlap = int(chunk_size * overlap_ratio)
    if overlap >= chunk_size:
        raise ValueError("overlap phải < chunk_size")
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        if not chunk:
            break
        chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks

def process_txt_file(txt_path: Path,translator: str,chunk_size=500,overlap_ratio=0.10):
    """Xử lý một file CB.txt: đọc nội dung, chuẩn hóa, chunk, và lưu vào file JSON."""
    text = txt_path.read_text(encoding="utf-8")
    text = normalize_text(text)
    chunks = sliding_window_chunks(
        text,
        chunk_size=chunk_size,
        overlap_ratio=overlap_ratio
    )
    relative_path = txt_path.relative_to(RAW_DIR)
    output_folder = CHUNKS_DIR / "raw_chunks" / relative_path.parent
    output_folder.mkdir(parents=True, exist_ok=True)
    output_path = output_folder / f"{txt_path.stem}_chunks.json"

    data = [
        {
            "content": chunk,
            "metadata": {
                "source": str(txt_path),
                "translator": translator,
                "chunk_size": chunk_size,
                "overlap_ratio": overlap_ratio,
            },
        }
        for chunk in chunks
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)

    return output_path, len(chunks)


def process_all_cb_files(cb_files, mapping_df: pd.DataFrame):
    """
    Xử lý các file CB.txt hợp lệ: tách thành chunks, gắn tên dịch giả, và save vào file JSON.
    """
    if not cb_files:
        print("Không có file CB.txt nào để xử lý")
        return
    folder_to_translator = dict(zip(mapping_df["t_id"], mapping_df["translator"]))
    for cb_path in cb_files:
        folder_name = cb_path.parent.name
        translator = folder_to_translator.get(folder_name, "UNKNOWN")
        process_txt_file(cb_path, translator=translator)


def merge_all_chunks(mapping_df: pd.DataFrame = None):
    """Gộp tất cả các file CB_chunks.json thành một file merged JSON."""
    folder_info = {}
    if mapping_df is not None:
        for _, row in mapping_df.iterrows():
            folder_info[row["t_id"]] = {
                "translator": row["translator"],
                "attribution_status": row["attribution_status"],
                "include_core": bool(row["include_core"]),
                "type": row["type"],
                "topic_group": row["topic_group"],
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
    copy_valid_cb_files(cb_files)
    # process_all_cb_files(cb_files, mapping_df)
    # merge_all_chunks(mapping_df)