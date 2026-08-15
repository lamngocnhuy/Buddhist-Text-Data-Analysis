import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from utils.config import (OUTPUT_TRAIN, OUTPUT_TEST, OUTPUT_SPLIT_INFO, MERGED_FILE)

def build_and_save_split(test_size=0.2, random_state=42):
    """Chia dữ liệu merged thành train và test, lưu vào file JSON và CSV."""
    with open(MERGED_FILE, encoding="utf-8") as f:
        merged = json.load(f)

    folders_df = pd.DataFrame([
        {"folder": e["folder"], "translator": e["translator"]}
        for e in merged
    ])

    train_folders_df, test_folders_df = train_test_split(
        folders_df, test_size=test_size,
        stratify=folders_df["translator"],
        random_state=random_state,
    )

    train_set = set(train_folders_df["folder"])
    test_set = set(test_folders_df["folder"])

    train_entries = [e for e in merged if e["folder"] in train_set]
    test_entries = [e for e in merged if e["folder"] in test_set]

    OUTPUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_TRAIN, "w", encoding="utf-8") as f:
        json.dump(train_entries, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_TEST, "w", encoding="utf-8") as f:
        json.dump(test_entries, f, ensure_ascii=False, indent=2)

    split_info = pd.concat([
        train_folders_df.assign(split="train"),
        test_folders_df.assign(split="test"),
    ])
    split_info.to_csv(OUTPUT_SPLIT_INFO, index=False, encoding="utf-8-sig")

    train_chunks = sum(len(e["chunks"]) for e in train_entries)
    test_chunks = sum(len(e["chunks"]) for e in test_entries)

    print(f"Train: {len(train_entries)} bài")
    print(f"Test:  {len(test_entries)} bài")
    print(f"Split info → {OUTPUT_SPLIT_INFO}")

    print("\nTrain:")
    print(train_folders_df["translator"].value_counts())
    print("\nTest:")
    print(test_folders_df["translator"].value_counts())


if __name__ == "__main__":
    build_and_save_split()