import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from .features_function_words import get_candidates

RE_DIFF = re.compile(r"diff_asym_(.+)_vs_(.+)\.csv$")


def list_diff_files(diff_dir):
    rows = []
    for path in sorted(Path(diff_dir).glob("diff_asym_*_vs_*.csv")):
        owner, opponent = RE_DIFF.search(path.name).groups()
        rows.append({"owner": owner, "opponent": opponent, "path": path})
    return pd.DataFrame(rows)


def check_diff_files(files):
    table = pd.crosstab(files["owner"], files["opponent"])
    translators = sorted(set(files["owner"]) | set(files["opponent"]))
    missing = [f"{a}_vs_{b}" for a in translators for b in translators
               if a != b and not ((files["owner"] == a) & (files["opponent"] == b)).any()]
    return table, missing


def read_diff(path, works=None):
    df = pd.read_csv(path, encoding="utf-8-sig", usecols=["ngram", "size", "work", "count"],
                     dtype={"ngram": str, "work": str})
    df = df.dropna(subset=["ngram", "work"])
    if works is not None:
        df = df[df["work"].isin(set(works))]
    return df


def remove_nested(markers):
    kept = []
    for _, group in markers.groupby("translator"):
        chosen = set()
        min_size = group["size"].min()
        for ngram in group.sort_values("size")["ngram"]:
            n = len(ngram)
            parts = {ngram[i:i + k] for k in range(min_size, n) for i in range(n - k + 1)}
            if not parts & chosen:
                chosen.add(ngram)
        kept.append(group[group["ngram"].isin(chosen)])
    return pd.concat(kept, ignore_index=True)


def function_word_ratio(ngram, chars):
    return sum(ch in chars for ch in ngram) / len(ngram)


def find_markers(diff_dir, train_folders, min_works=3, max_per_translator=300):
    files = list_diff_files(diff_dir)
    tables = []
    for owner, group in files.groupby("owner"):
        common, stats = None, None
        for path in group["path"]:
            df = read_diff(path, train_folders)
            common = set(df["ngram"]) if common is None else common & set(df["ngram"])
            if stats is None:
                stats = df
        stats = stats[stats["ngram"].isin(common)]
        table = stats.groupby("ngram").agg(size=("size", "first"), n_works=("work", "nunique"), total=("count", "sum")).reset_index()
        table["translator"] = owner
        tables.append(table)

    markers = pd.concat(tables, ignore_index=True)
    markers = markers[markers["n_works"] >= min_works]
    markers = remove_nested(markers)
    markers = markers.sort_values(["translator", "n_works", "total", "ngram"], ascending=[True, False, False, True])
    markers["rank"] = markers.groupby("translator").cumcount() + 1
    markers = markers[markers["rank"] <= max_per_translator].copy()
    chars = set(w for w in get_candidates()["hư từ"] if len(w) == 1)
    markers["fw_ratio"] = markers["ngram"].apply(lambda ng: function_word_ratio(ng, chars)).round(2)
    markers["category"] = ""
    return markers[["translator", "rank", "ngram", "size", "n_works", "total", "fw_ratio", "category"]].reset_index(drop=True)


def save_markers(markers, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    markers.to_csv(path, index=False, encoding="utf-8-sig")


def load_markers(path, categories=None):
    markers = pd.read_csv(path, encoding="utf-8-sig", dtype={"ngram": str, "category": str}).fillna({"category": ""})
    if categories:
        markers = markers[markers["category"].isin(categories)]
    return markers.reset_index(drop=True)


def wallpaper_markers(markers, min_fw_ratio=0.5):
    return markers[markers["fw_ratio"] >= min_fw_ratio].reset_index(drop=True)


def summarize_markers(markers):
    table = markers.pivot_table(index="translator", columns="size", values="ngram", aggfunc="count", fill_value=0)
    table.columns = [f"{c}-gram" for c in table.columns]
    table["tổng"] = table.sum(axis=1)
    table["số tác phẩm TB"] = markers.groupby("translator")["n_works"].mean().round(1)
    table["tỉ lệ hư từ TB"] = markers.groupby("translator")["fw_ratio"].mean().round(2)
    return table


def build_marker_vectorizer(markers):
    return CountVectorizer(
        analyzer="char",
        ngram_range=(int(markers["size"].min()), int(markers["size"].max())),
        vocabulary=sorted(set(markers["ngram"])),
        lowercase=False,
    )


def marker_features(texts, vectorizer, markers):
    counts = vectorizer.transform(texts)
    lengths = np.array([max(len(t), 1) for t in texts])
    rate = (sparse.diags(1000 / lengths) @ counts).tocsr()

    vocab = vectorizer.get_feature_names_out()
    owner = markers.drop_duplicates("ngram").set_index("ngram").loc[vocab, "translator"].to_numpy()
    translators = sorted(set(owner))
    M = np.column_stack([(owner == t).astype(np.float32) for t in translators])

    X_marker = rate.log1p()
    X_density = np.asarray(rate @ M)
    names_marker = ["tacl::" + ng for ng in vocab]
    names_density = ["tacl_density::" + t for t in translators]
    return X_marker, X_density, names_marker, names_density
