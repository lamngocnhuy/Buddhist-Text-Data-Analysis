import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler, normalize

from .preprocess import load_chunks, preprocess_chunks, drop_folders, keep_folders
from .features_char_ngram import select_char_ngrams, build_char_ngram_vectorizer, get_char_feature_names
from .features_function_words import select_function_words, extract_function_word_features
from .features_statistical import extract_statistical_features
from .features_tacl import build_marker_vectorizer, marker_features
from .mask import MASK, mask_content, top_chars, distort_text

META_COLS = ["chunk_id", "folder", "translator", "n_chars", "formula", "topic_group", "attribution_status"]

DEFAULT_PARAMS = {
    "ngram_range": (1, 3),
    "max_features": 5000,
    "min_work_ratio": 0.1,
    "fw_top_k": 60,
    "stat_len": 300,
    "mattr_window": 100,
    "dense_weight": 0.125,
    "tacl_weight": 0.5,
    "mask": False,
    "distort_top": 300,
}


def get_texts(df, p, keep=None):
    texts = df["text_clean"].tolist()
    if p.get("mask") == "distort":
        return [distort_text(t, keep) for t in texts], texts
    if p.get("mask", False):
        texts = [mask_content(t) for t in texts]
    plain = [t.replace(MASK, "") for t in texts]
    return texts, plain


def fit_features(df, markers=None, **params):
    p = {**DEFAULT_PARAMS, **params}
    keep = top_chars(df["text_clean"], df["folder"], p["distort_top"]) if p.get("mask") == "distort" else None
    texts, plain = get_texts(df, p, keep)
    state = {"params": p, "keep_chars": keep}

    vocab, state["char_min_works"] = select_char_ngrams(texts, df["folder"], p["ngram_range"], p["min_work_ratio"], p["max_features"])
    state["char_vectorizer"] = build_char_ngram_vectorizer(vocab, p["ngram_range"]).fit(texts)

    state["fw_table"], state["fw_words"] = select_function_words(plain, df["folder"], df["translator"], p["fw_top_k"])
    X_fw, _ = extract_function_word_features(plain, state["fw_words"])
    state["fw_scaler"] = StandardScaler().fit(X_fw)

    X_stat, _ = extract_statistical_features(plain, p["stat_len"], p["mattr_window"])
    state["stat_scaler"] = StandardScaler().fit(X_stat)

    if markers is not None and len(markers):
        state["markers"] = markers
        state["marker_vectorizer"] = build_marker_vectorizer(markers)
        _, X_density, _, _ = marker_features(df["text_clean"].tolist(), state["marker_vectorizer"], markers)
        state["density_scaler"] = StandardScaler().fit(X_density)
    return state


def transform_features(df, state):
    p = state["params"]
    texts, plain = get_texts(df, p, state.get("keep_chars"))
    parts, names, blocks = [], [], {}

    def add(block, X, cols):
        start = sum(part.shape[1] for part in parts)
        parts.append(sparse.csr_matrix(X))
        names.extend(cols)
        blocks[block] = slice(start, start + len(cols))

    add("char", state["char_vectorizer"].transform(texts), get_char_feature_names(state["char_vectorizer"]))

    X_fw, fw_names = extract_function_word_features(plain, state["fw_words"])
    add("fw", normalize(state["fw_scaler"].transform(X_fw)) * p["dense_weight"], fw_names)

    X_stat, stat_names = extract_statistical_features(plain, p["stat_len"], p["mattr_window"])
    add("stat", normalize(state["stat_scaler"].transform(X_stat)) * p["dense_weight"], stat_names)

    if "markers" in state:
        X_marker, X_density, marker_names, density_names = marker_features(df["text_clean"].tolist(), state["marker_vectorizer"], state["markers"])
        add("tacl", normalize(X_marker) * p["tacl_weight"], marker_names)
        add("tacl_density", normalize(state["density_scaler"].transform(X_density)) * p["dense_weight"], density_names)

    X = sparse.hstack(parts, format="csr").astype(np.float32)
    return X, names, blocks


def block_sizes(blocks):
    return {name: sl.stop - sl.start for name, sl in blocks.items()}


def save_stylometry(out_dir, state, data):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test", "control"):
        if data.get(f"X_{split}") is not None:
            sparse.save_npz(out / f"X_{split}.npz", data[f"X_{split}"])
            data[f"df_{split}"][META_COLS].to_csv(out / f"meta_{split}.csv", index=False, encoding="utf-8-sig")

    with open(out / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(data["feature_names"], f, ensure_ascii=False, indent=2)

    config = {k: list(v) if isinstance(v, tuple) else v for k, v in state["params"].items()}
    config["blocks"] = block_sizes(data["blocks"])
    config["fw_words"] = state["fw_words"]
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    joblib.dump(state, out / "extractor.joblib")
    return out


def build_feature_matrix(train_path, test_path, val_path=None, control_path=None, markers=None,
                         exclude_folders=(), control_folders=(), output_dir=None, min_chars=300, **params):
    skip = set(exclude_folders) | set(control_folders)
    dfs = {"train": train_path, "test": test_path, "val": val_path}
    dfs = {k: drop_folders(preprocess_chunks(load_chunks(v), min_chars), skip) for k, v in dfs.items() if v}

    if control_path and control_folders:
        dfs["control"] = keep_folders(preprocess_chunks(load_chunks(control_path), min_chars), control_folders)

    state = fit_features(dfs["train"], markers, **params)

    data = {}
    for split, df in dfs.items():
        X, names, blocks = transform_features(df, state)
        data[f"X_{split}"] = X
        data[f"y_{split}"] = df["translator"].to_numpy()
        data[f"df_{split}"] = df
    data["feature_names"] = names
    data["blocks"] = blocks
    data["state"] = state

    if output_dir:
        save_stylometry(output_dir, state, data)
    return data
