import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler, normalize

from .preprocess import load_chunks, preprocess_chunks
from .features_char_ngram import build_char_ngram_vectorizer, get_char_feature_names
from .features_function_words import extract_function_word_features
from .features_statistical import extract_statistical_features


class StylometryFeatureExtractor:
    def __init__(self, ngram_range=(1, 3), max_features=5000, min_df=3, max_df=0.95, include_formula=True,
                    mattr_window=100, use_char=True, use_fw=True, use_stat=True, scale_dense=True, dense_weight=1.0):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.include_formula = include_formula
        self.mattr_window = mattr_window
        self.use_char = use_char
        self.use_fw = use_fw
        self.use_stat = use_stat
        self.scale_dense = scale_dense
        self.dense_weight = dense_weight

        self.vectorizer = None
        self.scaler = None
        self.feature_names = []
        self.blocks = {}

    def _dense_features(self, df):
        parts, names, sizes = [], [], {}

        if self.use_fw:
            X_fw, names_fw = extract_function_word_features(
                df["text_clean"].tolist(), include_formula=self.include_formula)
            parts.append(X_fw)
            names += names_fw
            sizes["fw"] = X_fw.shape[1]

        if self.use_stat:
            X_stat, names_stat = extract_statistical_features(
                df["text_clean"].tolist(), df["text_punct"].tolist(), self.mattr_window)
            parts.append(X_stat)
            names += names_stat
            sizes["stat"] = X_stat.shape[1]

        X = np.hstack(parts) if parts else None
        return X, names, sizes

    def _rescale_dense(self, X_dense):
        return normalize(X_dense) * self.dense_weight

    def _assemble(self, X_char, X_dense, names_char, names_dense, sizes_dense):
        parts, names, blocks, offset = [], [], {}, 0

        if X_char is not None:
            parts.append(X_char)
            names += names_char
            blocks["char"] = slice(0, X_char.shape[1])
            offset = X_char.shape[1]

        if X_dense is not None:
            parts.append(sparse.csr_matrix(X_dense))
            names += names_dense
            for block_name, size in sizes_dense.items():
                blocks[block_name] = slice(offset, offset + size)
                offset += size

        if not parts:
            raise ValueError("Không có khối đặc trưng nào được bật (use_char/use_fw/use_stat).")

        X = sparse.hstack(parts, format="csr") if len(parts) > 1 else parts[0].tocsr()
        return X.astype(np.float32), names, blocks

    def fit_transform(self, df):
        X_char, names_char = None, []
        if self.use_char:
            self.vectorizer = build_char_ngram_vectorizer(
                self.ngram_range, self.max_features, self.min_df, self.max_df)
            X_char = self.vectorizer.fit_transform(df["text_clean"])
            names_char = get_char_feature_names(self.vectorizer)

        X_dense, names_dense, sizes = self._dense_features(df)
        if X_dense is not None:
            if self.scale_dense:
                # chuẩn hóa vì TTR (~0.6) và số câu (~20) lệch thang đo rất xa nhau
                self.scaler = StandardScaler()
                X_dense = self.scaler.fit_transform(X_dense)
            X_dense = self._rescale_dense(X_dense)

        X, self.feature_names, self.blocks = self._assemble(
            X_char, X_dense, names_char, names_dense, sizes)
        return X

    def transform(self, df):
        if self.use_char and self.vectorizer is None:
            raise RuntimeError("Chưa fit extractor.")

        X_char, names_char = None, []
        if self.use_char:
            X_char = self.vectorizer.transform(df["text_clean"])
            names_char = get_char_feature_names(self.vectorizer)

        X_dense, names_dense, sizes = self._dense_features(df)
        if X_dense is not None:
            if self.scaler is not None:
                X_dense = self.scaler.transform(X_dense)
            X_dense = self._rescale_dense(X_dense)

        X, _, _ = self._assemble(X_char, X_dense, names_char, names_dense, sizes)
        return X

    def get_block(self, X, name):
        return X[:, self.blocks[name]]

    def summary(self):
        return {name: sl.stop - sl.start for name, sl in self.blocks.items()}

    def save(self, path):
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        import joblib
        return joblib.load(path)

def rescale_blocks(X, blocks, factor, skip=("char",)):
    scale = np.ones(X.shape[1], dtype=np.float32)
    for name, sl in blocks.items():
        if name not in skip:
            scale[sl] = factor
    return (X @ sparse.diags(scale)).tocsr().astype(np.float32)

def build_feature_matrix(train_path, test_path, output_dir=None, min_chars=50, **kwargs):
    print("--- Bước 1: Nạp và tiền xử lý dữ liệu ---")
    print("[TRAIN]")
    df_train = preprocess_chunks(load_chunks(train_path), min_chars)
    print("\n[TEST]")
    df_test = preprocess_chunks(load_chunks(test_path), min_chars)

    print("\n--- Bước 2: Trích xuất đặc trưng (fit trên train) ---")
    extractor = StylometryFeatureExtractor(**kwargs)
    X_train = extractor.fit_transform(df_train)
    X_test = extractor.transform(df_test)

    print(f"X_train: {X_train.shape[0]:,} mẫu x {X_train.shape[1]:,} đặc trưng")
    print(f"X_test : {X_test.shape[0]:,} mẫu x {X_test.shape[1]:,} đặc trưng")
    for name, size in extractor.summary().items():
        print(f"  khối {name:<5}: {size:,} chiều")

    result = {
        "extractor": extractor,
        "X_train": X_train, "y_train": df_train["translator"].to_numpy(), "df_train": df_train,
        "X_test": X_test, "y_test": df_test["translator"].to_numpy(), "df_test": df_test,
        "feature_names": extractor.feature_names,
    }

    if output_dir:
        print("\n--- Bước 3: Lưu kết quả ---")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        sparse.save_npz(out / "X_train.npz", X_train)
        sparse.save_npz(out / "X_test.npz", X_test)
        df_train[["chunk_id", "folder", "translator", "n_chars"]].to_csv(
            out / "meta_train.csv", index=False, encoding="utf-8-sig")
        df_test[["chunk_id", "folder", "translator", "n_chars"]].to_csv(
            out / "meta_test.csv", index=False, encoding="utf-8-sig")
        with open(out / "feature_names.json", "w", encoding="utf-8") as f:
            json.dump(extractor.feature_names, f, ensure_ascii=False, indent=2)

        config = {k: getattr(extractor, k) for k in
                    ["ngram_range", "max_features", "min_df", "max_df", "include_formula",
                    "mattr_window", "use_char", "use_fw", "use_stat",
                    "scale_dense", "dense_weight"]}
        config["min_chars"] = min_chars
        config["blocks"] = extractor.summary()
        with open(out / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        extractor.save(out / "extractor.joblib")
        print(f"Đã lưu vào {out}")

    return result
