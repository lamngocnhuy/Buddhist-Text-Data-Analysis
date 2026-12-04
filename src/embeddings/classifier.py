import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from utils import config
    from .cmi import fit_soft_cmi
    from .encoder import BertSoftCMIEncoder
except ImportError:
    from utils import config
    from cmi import fit_soft_cmi
    from encoder import BertSoftCMIEncoder


class TranslatorAttributionModel:
    def __init__(self, layer=config.LAYER_PICK, lam=config.SELECTED_LAMBDA):
        self.layer = layer
        self.lam = lam
        self.encoder = BertSoftCMIEncoder(config.MODEL_NAME, config.DEVICE)

        self.uni_soft = None
        self.bi_soft = None
        self.idf_lookup = None
        self.common_topics = None
        self.translator_clf = None
        self.topic_clf = None

    @staticmethod
    def _build_svm():
        return make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, class_weight="balanced", dual=False, max_iter=30000, tol=1e-4, random_state=config.SEED),
        )

    def fit(self, train_df: pd.DataFrame, train_docs: pd.DataFrame):
        required = {"folder", "content", "translator", "topic_group"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"Training chunks are missing columns: {sorted(missing)}")
        if train_df.empty:
            raise ValueError("Cannot fit the model on an empty training set")

        self.uni_soft, self.bi_soft = fit_soft_cmi(train_docs)
        train_texts = train_df["content"].astype(str).tolist()
        self.idf_lookup = self.encoder.build_idf_lookup(train_texts)

        signature = self.encoder.encoder_signature(
            self.idf_lookup, self.uni_soft, self.bi_soft
        )
        X_train = self.encoder.encode_cached(
            "train",
            train_texts,
            self.idf_lookup,
            self.uni_soft,
            self.bi_soft,
            [self.lam],
            [self.layer],
            signature,
        )[(self.layer, self.lam)]
        if len(X_train) != len(train_df):
            raise ValueError("Encoded training rows do not match training metadata")

        self.translator_clf = self._build_svm()
        self.translator_clf.fit(X_train, train_df["translator"].to_numpy())

        counts = train_docs.groupby("topic_group")["t_id"].nunique()
        self.common_topics = set(
            counts[counts >= config.TOPIC_MIN_TRAIN_DOCS].index
        )
        mask_common = train_df["topic_group"].isin(self.common_topics).to_numpy()
        if not mask_common.any():
            raise ValueError("No training chunks belong to a common topic")

        self.topic_clf = self._build_svm()
        self.topic_clf.fit(X_train[mask_common], train_df.loc[mask_common, "topic_group"].to_numpy())
        return self

    def _aggregate_predictions(self, X_eval: np.ndarray, meta_df: pd.DataFrame, clf, label_col: str = None):
        scores = clf.decision_function(X_eval)
        classes = np.asarray(clf.classes_)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])

        # 1. Chunk-level
        chunk_df = meta_df.copy()
        chunk_df["pred"] = classes[np.argmax(scores, axis=1)]
        if label_col and label_col in chunk_df.columns:
            chunk_df["is_correct"] = (chunk_df["pred"] == chunk_df[label_col]).astype(int)

        # 2. Document-level pooling
        score_cols = [f"s_{i}" for i in range(scores.shape[1])]
        score_df = pd.DataFrame(scores, columns=score_cols)
        score_df["folder"] = meta_df["folder"].to_numpy()

        doc_scores = score_df.groupby("folder", sort=False)[score_cols].mean()
        doc_df = pd.DataFrame({
            "folder": doc_scores.index.to_numpy(),
            "pred": classes[np.argmax(doc_scores.to_numpy(), axis=1)],
            "n_chunks": meta_df.groupby("folder", sort=False).size().to_numpy(),
        })

        if label_col and label_col in meta_df.columns:
            meta_unique = meta_df.drop_duplicates("folder").set_index("folder")
            doc_df["true"] = meta_unique.loc[doc_df["folder"], label_col].to_numpy()
            if "topic_group" in meta_unique.columns:
                doc_df["topic_group"] = meta_unique.loc[doc_df["folder"], "topic_group"].to_numpy()
            doc_df["is_correct"] = (doc_df["pred"] == doc_df["true"]).astype(int)
            doc_df["chunk_accuracy"] = chunk_df.groupby("folder", sort=False)["is_correct"].mean().loc[doc_df["folder"]].to_numpy()

        return doc_df, chunk_df

    def predict(
        self,
        df: pd.DataFrame,
        include_topic: bool = False,
        cache_name: str = "prediction",
    ):
        df = df.reset_index(drop=True)
        if df.empty:
            raise ValueError("Cannot predict an empty dataset")
        required = {"folder", "content"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Prediction data is missing columns: {sorted(missing)}")

        signature = self.encoder.encoder_signature(
            self.idf_lookup, self.uni_soft, self.bi_soft
        )
        X_eval = self.encoder.encode_cached(
            cache_name,
            df["content"].astype(str).tolist(),
            self.idf_lookup,
            self.uni_soft,
            self.bi_soft,
            [self.lam],
            [self.layer],
            signature,
        )[(self.layer, self.lam)]
        if len(X_eval) != len(df):
            raise ValueError("Encoded prediction rows do not match metadata")

        trans_doc, trans_chunk = self._aggregate_predictions(
            X_eval, df, self.translator_clf, "translator"
        )
        result = {"translator_doc": trans_doc, "translator_chunk": trans_chunk}

        if include_topic and self.topic_clf is not None:
            if "topic_group" in df.columns:
                common_mask = df["topic_group"].isin(self.common_topics).to_numpy()
                topic_meta = df.loc[common_mask].reset_index(drop=True)
                topic_embeddings = X_eval[common_mask]
            else:
                topic_meta = df
                topic_embeddings = X_eval
            if len(topic_meta):
                topic_doc, topic_chunk = self._aggregate_predictions(
                    topic_embeddings,
                    topic_meta,
                    self.topic_clf,
                    "topic_group",
                )
                result["topic_doc"] = topic_doc
                result["topic_chunk"] = topic_chunk

        return result

    def save(self, filepath=config.MODEL_SAVE_PATH):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "layer": self.layer, "lam": self.lam,
            "lambda": self.lam,
            "model_name": config.MODEL_NAME,
            "max_length": config.MAX_LENGTH,
            "uni_soft": self.uni_soft, "bi_soft": self.bi_soft,
            "idf_lookup": self.idf_lookup.cpu(),
            "common_topics": self.common_topics,
            "translator_clf": self.translator_clf, "topic_clf": self.topic_clf,
        }, filepath)
        print(f"✓ Saved model to {filepath}")

    @classmethod
    def load(cls, filepath=config.MODEL_SAVE_PATH):
        state = joblib.load(filepath)
        if state.get("model_name", config.MODEL_NAME) != config.MODEL_NAME:
            raise ValueError(
                "Saved model was created with a different transformer model: "
                f"{state.get('model_name')}"
            )
        if state.get("max_length", config.MAX_LENGTH) != config.MAX_LENGTH:
            raise ValueError("Saved model was created with a different max_length")
        lam = state.get("lam", state.get("lambda", config.SELECTED_LAMBDA))
        inst = cls(layer=state["layer"], lam=lam)
        inst.uni_soft, inst.bi_soft = state["uni_soft"], state["bi_soft"]
        idf_lookup = state["idf_lookup"]
        if hasattr(idf_lookup, "cpu"):
            idf_lookup = idf_lookup.detach().cpu()
            idf_lookup = idf_lookup.numpy()
        inst.idf_lookup = torch.as_tensor(idf_lookup, device=inst.encoder.device)
        inst.common_topics = state["common_topics"]
        inst.translator_clf, inst.topic_clf = state["translator_clf"], state["topic_clf"]
        print(f"✓ Loaded model from {filepath}")
        return inst