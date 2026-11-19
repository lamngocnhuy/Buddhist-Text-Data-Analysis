import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.config import (
    OUTPUT_TRAIN,
    OUTPUT_TEST,
    OUTPUT_VAL,
    OUTPUT_SPLIT_INFO,
    MERGED_FILE,
)


# =========================================================
# Document statistics
# =========================================================

def get_n_chars(entry):
    return sum(
        len(chunk["content"])
        for chunk in entry["chunks"]
    )


def get_n_chunks(entry):
    return len(entry["chunks"])


# =========================================================
# Một lần chia 60 / 20 / 20
# =========================================================

def split_once(folders_df, random_state):

    train_df, temp_df = train_test_split(
        folders_df,
        test_size=0.4,
        stratify=folders_df["translator"],
        random_state=random_state,
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["translator"],
        random_state=random_state,
    )

    return train_df, val_df, test_df


# =========================================================
# Đo độ lệch độ dài / số chunk giữa các split
# =========================================================

def distribution_score(train_df, val_df, test_df):

    splits = [train_df, val_df, test_df]

    score = 0.0

    for translator in train_df["translator"].unique():

        stats = []

        for df in splits:

            sub = df[
                df["translator"] == translator
            ]

            stats.append([
                np.log1p(sub["n_chars"]).mean(),
                np.log1p(sub["n_chunks"]).mean(),
            ])

        stats = np.asarray(stats)

        score += stats[:, 0].std()
        score += stats[:, 1].std()

    return score


# =========================================================
# Thử nhiều seed và chọn split cân bằng hơn
# =========================================================

def find_best_split(
    folders_df,
    n_trials=500
):

    best_score = float("inf")
    best = None
    best_seed = None

    for seed in range(n_trials):

        train_df, val_df, test_df = split_once(
            folders_df,
            random_state=seed
        )

        score = distribution_score(
            train_df,
            val_df,
            test_df
        )

        if score < best_score:
            best_score = score
            best = (
                train_df,
                val_df,
                test_df
            )
            best_seed = seed

    print("Best seed:", best_seed)
    print(
        "Balance score:",
        round(best_score, 6)
    )

    return (
        best[0],
        best[1],
        best[2],
        best_seed
    )


# =========================================================
# Main
# =========================================================

def build_and_save_split():

    # -----------------------------------------------------
    # Load merged data
    # -----------------------------------------------------

    with open(
        MERGED_FILE,
        encoding="utf-8"
    ) as f:
        merged = json.load(f)

    folders_df = pd.DataFrame([
        {
            "folder": e["folder"],
            "translator": e["translator"],
            "n_chars": get_n_chars(e),
            "n_chunks": get_n_chunks(e),
        }
        for e in merged
    ])

    print(
        "Tổng số bài:",
        len(folders_df)
    )

    print("\nSố bài theo dịch giả:")
    print(
        folders_df["translator"]
        .value_counts()
    )

    # -----------------------------------------------------
    # Kiểm tra document
    # -----------------------------------------------------

    assert folders_df["folder"].is_unique, \
        "Có folder bị lặp trong merged!"

    assert (
        folders_df
        .groupby("folder")["translator"]
        .nunique()
        .max()
        == 1
    ), "Có folder thuộc nhiều translator!"

    # -----------------------------------------------------
    # Tìm split
    # -----------------------------------------------------

    (
        train_folders_df,
        val_folders_df,
        test_folders_df,
        seed
    ) = find_best_split(
        folders_df,
        n_trials=500
    )

    # -----------------------------------------------------
    # Folder sets
    # -----------------------------------------------------

    train_set = set(
        train_folders_df["folder"]
    )

    val_set = set(
        val_folders_df["folder"]
    )

    test_set = set(
        test_folders_df["folder"]
    )

    # -----------------------------------------------------
    # Kiểm tra leakage
    # -----------------------------------------------------

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    print("\nOverlap check: PASSED")

    # -----------------------------------------------------
    # Lấy toàn bộ document tương ứng
    # -----------------------------------------------------

    train_entries = [
        e for e in merged
        if e["folder"] in train_set
    ]

    val_entries = [
        e for e in merged
        if e["folder"] in val_set
    ]

    test_entries = [
        e for e in merged
        if e["folder"] in test_set
    ]

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    OUTPUT_TRAIN.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_TRAIN,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            train_entries,
            f,
            ensure_ascii=False,
            indent=2
        )

    with open(
        OUTPUT_VAL,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            val_entries,
            f,
            ensure_ascii=False,
            indent=2
        )

    with open(
        OUTPUT_TEST,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            test_entries,
            f,
            ensure_ascii=False,
            indent=2
        )

    # -----------------------------------------------------
    # Save split info
    # -----------------------------------------------------

    split_info = pd.concat(
        [
            train_folders_df.assign(
                split="Train"
            ),
            val_folders_df.assign(
                split="Val"
            ),
            test_folders_df.assign(
                split="Test"
            ),
        ],
        ignore_index=True
    )

    split_info.to_csv(
        OUTPUT_SPLIT_INFO,
        index=False,
        encoding="utf-8-sig"
    )

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    print("\nSelected seed:", seed)

    print(
        f"Train: {len(train_entries)} bài"
    )

    print(
        f"Val:   {len(val_entries)} bài"
    )

    print(
        f"Test:  {len(test_entries)} bài"
    )

    summary = (
        split_info
        .groupby(
            ["translator", "split"]
        )
        .agg(
            n_works=("folder", "count"),

            mean_chars=("n_chars", "mean"),
            median_chars=("n_chars", "median"),
            min_chars=("n_chars", "min"),
            max_chars=("n_chars", "max"),

            total_chunks=("n_chunks", "sum"),
            mean_chunks=("n_chunks", "mean"),
            median_chunks=("n_chunks", "median"),
        )
    )

    print("\nDistribution summary:")
    print(
        summary.round(2).to_string()
    )


# =========================================================
# Run
# =========================================================

if __name__ == "__main__":
    build_and_save_split()