import json
from pathlib import Path
from collections import Counter
from utils.config import (CHUNKS_DIR, MERGED_FILE)
def count_chunks_from_files():
    """Đếm số lượng chunks từ các file CB_chunks.json trong thư mục CHUNKS_DIR."""
    chunk_files = list(CHUNKS_DIR.rglob("CB_chunks.json"))
    print(f"Số file CB_chunks.json: {len(chunk_files)}")

    total_chunks = 0
    for f in chunk_files:
        with open(f, encoding="utf-8") as fp:
            data = json.load(fp)
        total_chunks += len(data)

    print(f"Total: {total_chunks}")
    return len(chunk_files), total_chunks


def count_chunks_from_merged():
    """Đếm số lượng chunks từ file merged JSON."""
    with open(MERGED_FILE, encoding="utf-8") as f:
        merged = json.load(f)

    print(f"Folder trong  merged: {len(merged)}")

    total_chunks = 0
    translator_counter = Counter()

    for entry in merged:
        n_chunks = len(entry["chunks"])
        total_chunks += n_chunks
        translator = entry.get("translator", "UNKNOWN")
        translator_counter[translator] += n_chunks

    print(f"Total chunk: {total_chunks}")
    print("\nSố chunk theo dịch giả:")
    for translator, count in translator_counter.most_common():
        print(f"  {translator}: {count} chunks")
    return total_chunks, translator_counter


if __name__ == "__main__":
    count_chunks_from_files()
    count_chunks_from_merged()