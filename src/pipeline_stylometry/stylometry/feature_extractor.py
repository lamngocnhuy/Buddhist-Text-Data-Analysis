import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler, normalize

from .preprocess import load_chunks, preprocess_chunks
from .features_char_ngram import build_char_ngram_vectorizer, get_char_feature_names
from .features_function_words import extract_function_word_features
from .features_statistical import extract_statistical_features

META_COLS = ["chunk_id", "folder", "translator", "n_chars", "topic_group", "attribution_status"]


class StylometryFeatureExtractor:
    def __init__(self, ngram_range=(1, 3), max_features=5000, min_df=3, max_df=0.95, include_formula=True, mattr_window=100, include_punct=False, dense_weight=0.125):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.include_formula = include_formula
        self.mattr_window = mattr_window
        self.include_punct = include_punct
        self.dense_weight = dense_weight

        self.vectorizer = None
        self.scaler_fw = None
        self.scaler_stat = None
        self.feature_names = []
        self.blocks = {}

    def _dense(self, df):
        X_fw, names_fw = extract_function_word_features(df["text_clean"].tolist(), self.include_formula)
        X_stat, names_stat = extract_statistical_features(df["text_clean"].tolist(), df["text_punct"].tolist(), self.mattr_window, self.include_punct)
        return X_fw, names_fw, X_stat, names_stat

    def _scale(self, X, scaler):
        return normalize(scaler.transform(X)) * self.dense_weight

    def _assemble(self, parts, names_list):
        blocks, offset = {}, 0
        for name, part in zip(["char", "fw", "stat"], parts):
            blocks[name] = slice(offset, offset + part.shape[1])
            offset += part.shape[1]
        X = sparse.hstack(parts, format="csr").astype(np.float32)
        return X, sum(names_list, []), blocks

    def fit_transform(self, df):
        self.vectorizer = build_char_ngram_vectorizer(self.ngram_range, self.max_features, self.min_df, self.max_df)
        X_char = self.vectorizer.fit_transform(df["text_clean"])
        names_char = get_char_feature_names(self.vectorizer)

        X_fw, names_fw, X_stat, names_stat = self._dense(df)
        self.scaler_fw = StandardScaler().fit(X_fw)
        self.scaler_stat = StandardScaler().fit(X_stat)

        parts = [X_char, sparse.csr_matrix(self._scale(X_fw, self.scaler_fw)), sparse.csr_matrix(self._scale(X_stat, self.scaler_stat))]
        X, self.feature_names, self.blocks = self._assemble(
            parts, [names_char, names_fw, names_stat])
        return X

    def transform(self, df):
        if self.vectorizer is None:
            raise RuntimeError("Chưa fit extractor.")

        X_char = self.vectorizer.transform(df["text_clean"])
        names_char = get_char_feature_names(self.vectorizer)
        X_fw, names_fw, X_stat, names_stat = self._dense(df)

        parts = [X_char, sparse.csr_matrix(self._scale(X_fw, self.scaler_fw)), sparse.csr_matrix(self._scale(X_stat, self.scaler_stat))]
        X, _, _ = self._assemble(parts, [names_char, names_fw, names_stat])
        return X

    def summary(self):
        return {name: sl.stop - sl.start for name, sl in self.blocks.items()}

    def config(self):
        return {k: getattr(self, k) for k in ["ngram_range", "max_features", "min_df", "max_df", "include_formula", "mattr_window", "include_punct", "dense_weight"]}


def save_stylometry(out_dir, extractor, X_train, df_train, X_test, df_test, min_chars):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(out / "X_train.npz", X_train)
    sparse.save_npz(out / "X_test.npz", X_test)
    df_train[META_COLS].to_csv(out / "meta_train.csv", index=False, encoding="utf-8-sig")
    df_test[META_COLS].to_csv(out / "meta_test.csv", index=False, encoding="utf-8-sig")

    with open(out / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(extractor.feature_names, f, ensure_ascii=False, indent=2)

    config = extractor.config()
    config["min_chars"] = min_chars
    config["blocks"] = extractor.summary()
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    joblib.dump(extractor, out / "extractor.joblib")
    return out


def build_feature_matrix(train_path, test_path, output_dir=None, min_chars=50, **kwargs):
    df_train = preprocess_chunks(load_chunks(train_path), min_chars)
    df_test = preprocess_chunks(load_chunks(test_path), min_chars)

    extractor = StylometryFeatureExtractor(**kwargs)
    X_train = extractor.fit_transform(df_train)
    X_test = extractor.transform(df_test)

    if output_dir:
        save_stylometry(output_dir, extractor, X_train, df_train, X_test, df_test, min_chars)

    return {
        "extractor": extractor,
        "X_train": X_train, "y_train": df_train["translator"].to_numpy(), "df_train": df_train,
        "X_test": X_test, "y_test": df_test["translator"].to_numpy(), "df_test": df_test,
        "feature_names": extractor.feature_names,
    }
