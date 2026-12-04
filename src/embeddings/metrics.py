import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
try:
    from utils import config
    from .classifier import TranslatorAttributionModel
except ImportError:
    from utils import config
    from classifier import TranslatorAttributionModel


def common_topics(train_docs: pd.DataFrame) -> set:
    counts = train_docs.groupby("topic_group")["t_id"].nunique()
    return set(counts[counts >= config.TOPIC_MIN_TRAIN_DOCS].index)


def predict_document_level(
    X_train,
    train_meta: pd.DataFrame,
    X_eval,
    eval_meta: pd.DataFrame,
    target_col: str,
    allowed_labels=None,
):
    train_meta = train_meta.reset_index(drop=True)
    eval_meta = eval_meta.reset_index(drop=True)
    if target_col not in train_meta or target_col not in eval_meta:
        raise ValueError(f"Both metadata frames must contain {target_col!r}")
    if len(X_train) != len(train_meta) or len(X_eval) != len(eval_meta):
        raise ValueError("Embedding rows must match their metadata rows")

    if allowed_labels is not None:
        train_mask = train_meta[target_col].isin(allowed_labels).to_numpy()
        eval_mask = eval_meta[target_col].isin(allowed_labels).to_numpy()
        X_train, X_eval = X_train[train_mask], X_eval[eval_mask]
        train_meta = train_meta.loc[train_mask].reset_index(drop=True)
        eval_meta = eval_meta.loc[eval_mask].reset_index(drop=True)
    if train_meta.empty or eval_meta.empty:
        raise ValueError(f"No data available for document-level task {target_col!r}")

    for split_name, meta in (("TRAIN", train_meta), ("EVAL", eval_meta)):
        if (meta.groupby("folder")[target_col].nunique() > 1).any():
            raise ValueError(
                f"{split_name}: one work contains multiple {target_col} labels"
            )

    clf = TranslatorAttributionModel._build_svm()
    clf.fit(X_train, train_meta[target_col].to_numpy())
    scores = clf.decision_function(X_eval)
    classes = np.asarray(clf.classes_)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])

    score_columns = [f"score_{index}" for index in range(scores.shape[1])]
    score_frame = pd.DataFrame(scores, columns=score_columns)
    score_frame["folder"] = eval_meta["folder"].to_numpy()
    work_scores = score_frame.groupby("folder", sort=False)[score_columns].mean()
    work_predictions = classes[np.argmax(work_scores.to_numpy(), axis=1)]
    work_truth = (
        eval_meta.groupby("folder", sort=False)[target_col]
        .first()
        .reindex(work_scores.index)
        .to_numpy()
    )
    return work_truth, work_predictions, work_scores.index.to_numpy()


def evaluate_document_level(
    X_train,
    X_eval,
    train_meta: pd.DataFrame,
    eval_meta: pd.DataFrame,
    common_topics_set,
):
    translator_true, translator_pred, translator_ids = predict_document_level(
        X_train, train_meta, X_eval, eval_meta, target_col="translator"
    )
    topic_true, topic_pred, topic_ids = predict_document_level(
        X_train,
        train_meta,
        X_eval,
        eval_meta,
        target_col="topic_group",
        allowed_labels=common_topics_set,
    )
    return {
        "translator_doc_macro_f1": f1_score(
            translator_true, translator_pred, average="macro", zero_division=0
        ),
        "translator_doc_accuracy": accuracy_score(translator_true, translator_pred),
        "translator_n_docs": len(translator_ids),
        "topic_doc_macro_f1_common": f1_score(
            topic_true, topic_pred, average="macro", zero_division=0
        ),
        "topic_doc_accuracy_common": accuracy_score(topic_true, topic_pred),
        "topic_common_n_docs": len(topic_ids),
    }


def get_document_margins(
    X_train,
    train_meta: pd.DataFrame,
    X_eval,
    eval_meta: pd.DataFrame,
) -> pd.DataFrame:
    required = {"folder", "translator"}
    for split_name, meta, embeddings in (
        ("TRAIN", train_meta, X_train),
        ("EVAL", eval_meta, X_eval),
    ):
        missing = required - set(meta.columns)
        if missing:
            raise ValueError(f"{split_name} metadata is missing: {sorted(missing)}")
        if len(meta) != len(embeddings):
            raise ValueError(f"{split_name} embeddings do not match metadata rows")
        if (meta.groupby("folder")["translator"].nunique() > 1).any():
            raise ValueError(f"{split_name}: a work has multiple translator labels")
    if train_meta.empty or eval_meta.empty:
        raise ValueError("Margin analysis requires non-empty train and evaluation data")

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(X_train)
    classifier = LinearSVC(
        C=1.0,
        class_weight="balanced",
        random_state=config.SEED,
    )
    classifier.fit(train_scaled, train_meta["translator"].to_numpy())
    scores = classifier.decision_function(scaler.transform(X_eval))
    classes = np.asarray(classifier.classes_)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])

    if scores.shape[1] < 2:
        raise ValueError("At least two translator classes are required for margins")
    score_columns = [f"score_{label}" for label in classes]
    score_frame = pd.DataFrame(scores, columns=score_columns)
    score_frame["folder"] = eval_meta["folder"].to_numpy()
    score_frame["translator"] = eval_meta["translator"].to_numpy()
    if "topic_group" in eval_meta.columns:
        score_frame["topic_group"] = eval_meta["topic_group"].to_numpy()

    rows = []
    for folder, group in score_frame.groupby("folder", sort=True):
        mean_scores = group[score_columns].mean().to_numpy()
        ranking = np.argsort(mean_scores)[::-1]
        top, runner_up = ranking[:2]
        rows.append({
            "folder": folder,
            "y_true": group["translator"].iloc[0],
            "y_pred": classes[top],
            "margin": float(mean_scores[top] - mean_scores[runner_up]),
            "n_chunks": len(group),
            "topic_group": (
                group["topic_group"].iloc[0]
                if "topic_group" in group.columns
                else None
            ),
        })
    return pd.DataFrame(rows)


def analyze_margin_predictions(
    document_results: pd.DataFrame,
    high_margin_threshold=0.5,
    acceptance_margin=0.3,
    min_chunks=3,
):
    required = {"y_true", "y_pred", "margin", "n_chunks"}
    missing = required - set(document_results.columns)
    if missing:
        raise ValueError(f"Margin results are missing columns: {sorted(missing)}")
    if document_results.empty:
        raise ValueError("Cannot analyze an empty margin result set")

    errors = document_results[
        document_results["y_true"] != document_results["y_pred"]
    ].sort_values("margin", ascending=False)
    high_margin_errors = errors[errors["margin"] >= high_margin_threshold]
    accepted_mask = (
        (document_results["margin"] >= acceptance_margin)
        & (document_results["n_chunks"] >= min_chunks)
    )
    accepted = document_results[accepted_mask].copy()
    rejected = document_results[~accepted_mask].copy()

    topic_errors = pd.DataFrame()
    if "topic_group" in document_results.columns:
        topic_errors = (
            document_results.assign(
                is_error=document_results["y_true"] != document_results["y_pred"]
            )
            .groupby("topic_group", dropna=False)["is_error"]
            .agg(errors="sum", total="size")
        )
        topic_errors = topic_errors[topic_errors["errors"] > 0]

    summary = {
        "n_documents": len(document_results),
        "n_errors": len(errors),
        "n_high_margin_errors": len(high_margin_errors),
        "acceptance_margin": acceptance_margin,
        "min_chunks": min_chunks,
        "n_accepted": len(accepted),
        "accepted_accuracy": (
            float((accepted["y_true"] == accepted["y_pred"]).mean())
            if not accepted.empty
            else None
        ),
        "n_rejected": len(rejected),
        "n_errors_rejected": int(
            (rejected["y_true"] != rejected["y_pred"]).sum()
        ),
    }
    return {
        "errors": errors,
        "high_margin_errors": high_margin_errors,
        "topic_errors": topic_errors,
        "accepted": accepted,
        "rejected": rejected,
        "summary": summary,
    }


def bootstrap_document_metrics(y_true, y_pred, n_boot=5000, seed=config.SEED):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("Bootstrap labels must be non-empty and have equal lengths")
    rng = np.random.default_rng(seed)
    accuracy, macro_f1 = [], []
    for _ in range(n_boot):
        indices = rng.integers(0, len(y_true), len(y_true))
        accuracy.append((y_true[indices] == y_pred[indices]).mean())
        macro_f1.append(
            f1_score(
                y_true[indices],
                y_pred[indices],
                average="macro",
                zero_division=0,
            )
        )
    return np.asarray(accuracy), np.asarray(macro_f1)


def bootstrap_chunk_metrics(folders, y_true, y_pred, n_boot=2000, seed=config.SEED):
    folders, y_true, y_pred = map(np.asarray, (folders, y_true, y_pred))
    if not len(folders) or not (len(folders) == len(y_true) == len(y_pred)):
        raise ValueError("Chunk labels and work IDs must have equal non-zero lengths")
    groups = [np.flatnonzero(folders == folder) for folder in np.unique(folders)]
    rng = np.random.default_rng(seed)
    accuracy, macro_f1 = [], []
    for _ in range(n_boot):
        selected_groups = rng.integers(0, len(groups), len(groups))
        indices = np.concatenate([groups[index] for index in selected_groups])
        accuracy.append((y_true[indices] == y_pred[indices]).mean())
        macro_f1.append(
            f1_score(
                y_true[indices],
                y_pred[indices],
                average="macro",
                zero_division=0,
            )
        )
    return np.asarray(accuracy), np.asarray(macro_f1)


def print_evaluation_report(pred_dict: dict, common_topics: set, split_name="TEST"):
    doc_df = pred_dict["translator_doc"]
    chunk_df = pred_dict["translator_chunk"]

    print(f"\n{'='*55}\nEVALUATION ON {split_name}\n{'='*55}")
    print(f"[Doc-Level]   Acc: {accuracy_score(doc_df['true'], doc_df['pred']):.4f} | "
          f"Macro-F1: {f1_score(doc_df['true'], doc_df['pred'], average='macro', zero_division=0):.4f}")
    print(f"[Chunk-Level] Acc: {accuracy_score(chunk_df['translator'], chunk_df['pred']):.4f} | "
          f"Macro-F1: {f1_score(chunk_df['translator'], chunk_df['pred'], average='macro', zero_division=0):.4f}")

    if "topic_doc" in pred_dict:
        t_doc = pred_dict["topic_doc"]
        valid = t_doc[t_doc["true"].isin(common_topics)]
        if not valid.empty:
            print(f"[Topic Probe] Acc: {accuracy_score(valid['true'], valid['pred']):.4f} | "
                  f"Macro-F1: {f1_score(valid['true'], valid['pred'], average='macro', zero_division=0):.4f}")

    print("\n--- Document-Level Classification Report ---")
    print(classification_report(doc_df["true"], doc_df["pred"], digits=4, zero_division=0))

def run_loto(all_chunks: pd.DataFrame, all_docs: pd.DataFrame):
    rows = []
    for topic in sorted(all_chunks["topic_group"].unique()):
        test_mask = all_chunks["topic_group"] == topic
        tr_df, te_df = all_chunks[~test_mask].reset_index(drop=True), all_chunks[test_mask].reset_index(drop=True)

        valid_trans = set(tr_df["translator"]) & set(te_df["translator"])
        if len(valid_trans) < 2:
            continue

        tr_df = tr_df[tr_df["translator"].isin(valid_trans)].reset_index(drop=True)
        te_df = te_df[te_df["translator"].isin(valid_trans)].reset_index(drop=True)
        tr_docs = all_docs[all_docs["t_id"].isin(set(tr_df["folder"]))].reset_index(drop=True)

        fold_model = TranslatorAttributionModel()
        fold_model.fit(tr_df, tr_docs)
        doc_res = fold_model.predict(te_df)["translator_doc"]

        f1 = f1_score(doc_res["true"], doc_res["pred"], average="macro", zero_division=0)
        acc = accuracy_score(doc_res["true"], doc_res["pred"])
        print(f"LOTO Topic: {topic:<18} | Docs: {len(doc_res):<3} | Macro-F1: {f1:.4f} | Acc: {acc:.4f}")
        rows.append({"topic": topic, "n_docs": len(doc_res), "doc_macro_f1": f1, "doc_accuracy": acc})

    return pd.DataFrame(rows)