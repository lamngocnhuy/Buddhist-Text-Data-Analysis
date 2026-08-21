from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline_stylometry.stylometry.feature_extractor import StylometryFeatureExtractor
from src.pipeline_stylometry.stylometry.feature_validation import (
    assert_no_group_overlap,
    compare_feature_distributions,
)

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "04_stylometry"


def main():
    with open(DATA_DIR / "all_chunks_merged.json", "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    rows = []
    for item in raw_data:
        for chunk in item.get("chunks", []):
            meta = chunk.get("metadata", {})
            translator = meta.get("translator") or chunk.get("translator")
            source = meta.get("source") or item.get("folder") or chunk.get("source")
            content = chunk.get("content", "")
            if translator and source and len(content) >= 200:
                row = dict(chunk)
                row["translator"] = translator
                row["_source_group"] = source
                rows.append(row)

    df = pd.DataFrame(rows).reset_index(drop=True)
    groups = df["_source_group"].astype(str).values

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    assert_no_group_overlap(
        train_df["_source_group"].values,
        test_df["_source_group"].values,
    )

    extractor = StylometryFeatureExtractor(
        ngram_range=(1, 2),
        max_ngram_features=2000,
        use_tfidf=False,
        keep_punctuation=False,
        min_df=2,
        max_df=0.95,
        min_length=50,
    )

    X_train = extractor.fit_transform(train_df["content"].tolist())
    X_test = extractor.transform(test_df["content"].tolist())
    feature_names = extractor.get_feature_names()

    train_report = extractor.validate(X_train)
    test_report = extractor.validate(X_test)
    distribution = compare_feature_distributions(
        X_train, X_test, feature_names
    )

    # Fail-fast checks before ML.
    if train_report["nan_count"] or train_report["inf_count"]:
        raise ValueError("TRAIN contains NaN/Inf.")
    if test_report["nan_count"] or test_report["inf_count"]:
        raise ValueError("TEST contains NaN/Inf.")
    if not train_report["feature_names_unique"]:
        raise ValueError("Feature names are not unique.")
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Train/test feature dimensions differ.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "X_test.npy", X_test)
    np.save(OUTPUT_DIR / "y_train.npy", train_df["translator"].to_numpy())
    np.save(OUTPUT_DIR / "y_test.npy", test_df["translator"].to_numpy())

    pd.DataFrame({"feature_name": feature_names}).to_csv(
        OUTPUT_DIR / "feature_names.csv", index=False, encoding="utf-8-sig"
    )
    train_report["feature_stats"].to_csv(
        OUTPUT_DIR / "train_feature_stats.csv", index=False, encoding="utf-8-sig"
    )
    test_report["feature_stats"].to_csv(
        OUTPUT_DIR / "test_feature_stats.csv", index=False, encoding="utf-8-sig"
    )
    distribution.to_csv(
        OUTPUT_DIR / "train_test_feature_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        k: v for k, v in train_report.items() if k != "feature_stats"
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)
    print("Artifacts:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
