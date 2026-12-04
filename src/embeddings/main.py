import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

BASELINE_LAMBDA = 0.0

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from utils import config
    from .classifier import TranslatorAttributionModel
    from .data_loader import load_all_splits
    from .metrics import (
        analyze_margin_predictions,
        get_document_margins,
        predict_document_level,
        print_evaluation_report,
    )
    from .plots import plot_confusion_matrix, plot_per_work_scatter
except ImportError:
    from utils import config
    from classifier import TranslatorAttributionModel
    from data_loader import load_all_splits
    from metrics import (
        analyze_margin_predictions,
        get_document_margins,
        predict_document_level,
        print_evaluation_report,
    )
    from plots import plot_confusion_matrix, plot_per_work_scatter


def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _baseline_predictions(model, train_df, eval_df, X_train, X_eval):
    translator_clf = model._build_svm()
    translator_clf.fit(X_train, train_df["translator"].to_numpy())
    chunk_predictions = translator_clf.predict(X_eval)
    chunk_results = eval_df.reset_index(drop=True).copy()
    chunk_results["pred"] = chunk_predictions
    chunk_results["is_correct"] = (
        chunk_results["pred"] == chunk_results["translator"]
    ).astype(int)

    doc_true, doc_pred, doc_ids = predict_document_level(
        X_train, train_df, X_eval, eval_df, target_col="translator"
    )
    doc_results = pd.DataFrame({
        "folder": doc_ids,
        "true": doc_true,
        "pred": doc_pred,
    })
    doc_results["is_correct"] = (doc_results["true"] == doc_results["pred"]).astype(int)
    work_counts = eval_df.groupby("folder", sort=False).size()
    chunk_accuracy = chunk_results.groupby("folder", sort=False)["is_correct"].mean()
    doc_results["n_chunks"] = work_counts.reindex(doc_results["folder"]).to_numpy()
    doc_results["chunk_accuracy"] = chunk_accuracy.reindex(
        doc_results["folder"]
    ).to_numpy()
    doc_results["topic_group"] = (
        eval_df.drop_duplicates("folder")
        .set_index("folder")
        .loc[doc_results["folder"], "topic_group"]
        .to_numpy()
    )
    topic_true, topic_pred, topic_ids = predict_document_level(
        X_train,
        train_df,
        X_eval,
        eval_df,
        target_col="topic_group",
        allowed_labels=model.common_topics,
    )
    topic_results = pd.DataFrame({
        "folder": topic_ids,
        "true": topic_true,
        "pred": topic_pred,
    })
    return {
        "translator_doc": doc_results,
        "translator_chunk": chunk_results,
        "topic_doc": topic_results,
    }


def _save_predictions(predictions, split_name):
    chunk_results = predictions["translator_chunk"].copy()
    doc_results = predictions["translator_doc"].copy()
    chunk_results.to_csv(
        config.EMB_PREDICTIONS_DIR / f"{split_name.lower()}_chunk_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    doc_results.to_csv(
        config.EMB_PREDICTIONS_DIR / f"{split_name.lower()}_per_work.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return chunk_results, doc_results


def _metric_row(split_name, model_name, predictions):
    doc_results = predictions["translator_doc"]
    chunk_results = predictions["translator_chunk"]
    return {
        "split": split_name,
        "model": model_name,
        "n_chunks": len(chunk_results),
        "chunk_accuracy": accuracy_score(
            chunk_results["translator"], chunk_results["pred"]
        ),
        "chunk_macro_f1": f1_score(
            chunk_results["translator"],
            chunk_results["pred"],
            average="macro",
            zero_division=0,
        ),
        "n_documents": len(doc_results),
        "document_accuracy": accuracy_score(
            doc_results["true"], doc_results["pred"]
        ),
        "document_macro_f1": f1_score(
            doc_results["true"],
            doc_results["pred"],
            average="macro",
            zero_division=0,
        ),
    }


def _save_margin_analysis(split_name, document_results):
    analysis = analyze_margin_predictions(document_results)
    tag = f"L{config.LAYER_PICK}_lam{str(config.SELECTED_LAMBDA).replace('.', 'p')}"
    prefix = f"{split_name.lower()}_margin_{tag}"
    document_results.to_csv(
        config.EMB_PREDICTIONS_DIR / f"{prefix}_by_work.csv",
        index=False,
        encoding="utf-8-sig",
    )
    analysis["errors"].to_csv(
        config.EMB_PREDICTIONS_DIR / f"{prefix}_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )
    analysis["high_margin_errors"].to_csv(
        config.EMB_PREDICTIONS_DIR / f"{prefix}_high_confidence_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )
    analysis["topic_errors"].to_csv(
        config.EMB_PREDICTIONS_DIR / f"{prefix}_errors_by_topic.csv",
        encoding="utf-8-sig",
    )
    analysis["accepted"].to_csv(
        config.EMB_PREDICTIONS_DIR / f"{prefix}_accepted.csv",
        index=False,
        encoding="utf-8-sig",
    )
    analysis["rejected"].to_csv(
        config.EMB_PREDICTIONS_DIR / f"{prefix}_rejected.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = analysis["summary"]
    print(
        f"\n{split_name} margin analysis: "
        f"{summary['n_errors']}/{summary['n_documents']} errors; "
        f"{summary['n_high_margin_errors']} errors with margin >= 0.5"
    )
    print(
        f"Selective prediction (margin >= {summary['acceptance_margin']}, "
        f"chunks >= {summary['min_chunks']}): "
        f"accepted {summary['n_accepted']}/{summary['n_documents']}, "
        f"accepted accuracy {summary['accepted_accuracy']}, "
        f"rejected {summary['n_rejected']} "
        f"(rejected errors {summary['n_errors_rejected']}/{summary['n_errors']})"
    )
    if not analysis["errors"].empty:
        print("Misclassified works, sorted by margin:")
        print(analysis["errors"].to_string(index=False))
    if not analysis["topic_errors"].empty:
        print("Errors by topic:")
        print(analysis["topic_errors"].to_string())


def main():
    set_seed()
    for output_dir in (
        config.EMB_PREDICTIONS_DIR,
        config.EMB_FIGURES_DIR,
        config.EMB_CHECKPOINT_DIR,
        config.COMPARE_DIR / "embeddings",
    ):
        output_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, train_docs, _ = load_all_splits()
    model = TranslatorAttributionModel(
        layer=config.LAYER_PICK,
        lam=config.SELECTED_LAMBDA,
    ).fit(train_df, train_docs)

    train_texts = train_df["content"].astype(str).tolist()
    signature = model.encoder.encoder_signature(
        model.idf_lookup, model.uni_soft, model.bi_soft
    )
    X_train_baseline = model.encoder.encode_cached(
        "train",
        train_texts,
        model.idf_lookup,
        model.uni_soft,
        model.bi_soft,
        [BASELINE_LAMBDA],
        [config.LAYER_PICK],
        signature,
    )[(config.LAYER_PICK, BASELINE_LAMBDA)]
    X_train_selected = model.encoder.encode_cached(
        "train",
        train_texts,
        model.idf_lookup,
        model.uni_soft,
        model.bi_soft,
        [model.lam],
        [model.layer],
        signature,
    )[(model.layer, model.lam)]

    split_name, split_df = "VAL", val_df
    validation_texts = split_df["content"].astype(str).tolist()
    X_validation_baseline = model.encoder.encode_cached(
        "val",
        validation_texts,
        model.idf_lookup,
        model.uni_soft,
        model.bi_soft,
        [BASELINE_LAMBDA],
        [config.LAYER_PICK],
        signature,
    )[(config.LAYER_PICK, BASELINE_LAMBDA)]
    validation_results = {
        "Baseline": _baseline_predictions(
            model,
            train_df,
            split_df,
            X_train_baseline,
            X_validation_baseline,
        ),
        "Soft CMI": model.predict(
            split_df, include_topic=True, cache_name="val"
        ),
    }
    X_validation_selected = model.encoder.encode_cached(
        "val",
        validation_texts,
        model.idf_lookup,
        model.uni_soft,
        model.bi_soft,
        [model.lam],
        [model.layer],
        signature,
    )[(model.layer, model.lam)]
    val_margins = get_document_margins(
        X_train_selected,
        train_df,
        X_validation_selected,
        split_df,
    )
    _save_margin_analysis("VAL", val_margins)

    result_rows = [
        _metric_row(split_name, label, predictions)
        for label, predictions in validation_results.items()
    ]
    pd.DataFrame(result_rows).to_csv(
        config.COMPARE_DIR / "embeddings" / "val_baseline_vs_soft_cmi.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for label, predictions in validation_results.items():
        print(f"\n{split_name} — {label}")
        print_evaluation_report(
            predictions, model.common_topics, split_name=split_name
        )
        chunks, works = _save_predictions(predictions, f"{split_name}_{label}")
        plot_confusion_matrix(
            chunks,
            split_name=split_name,
            level="Chunk",
            true_col="translator",
            cmap="Blues",
            save_path=config.EMB_FIGURES_DIR
            / f"{split_name.lower()}_{label.lower().replace(' ', '_')}_chunk_cm.png",
        )
        plot_confusion_matrix(
            works,
            split_name=split_name,
            level="Document",
            true_col="true",
            cmap="Blues",
            save_path=config.EMB_FIGURES_DIR
            / f"{split_name.lower()}_{label.lower().replace(' ', '_')}_document_cm.png",
        )
        plot_per_work_scatter(
            works,
            split_name=split_name,
            save_path=config.EMB_FIGURES_DIR
            / f"{split_name.lower()}_{label.lower().replace(' ', '_')}_work_accuracy.png",
        )

    test_results = model.predict(test_df, include_topic=True, cache_name="test")
    test_texts = test_df["content"].astype(str).tolist()
    X_test_selected = model.encoder.encode_cached(
        "test",
        test_texts,
        model.idf_lookup,
        model.uni_soft,
        model.bi_soft,
        [model.lam],
        [model.layer],
        signature,
    )[(model.layer, model.lam)]
    test_margins = get_document_margins(
        X_train_selected,
        train_df,
        X_test_selected,
        test_df,
    )
    _save_margin_analysis("TEST", test_margins)
    print("\nTEST — Soft CMI")
    print_evaluation_report(test_results, model.common_topics, split_name="TEST")
    test_chunks, test_works = _save_predictions(test_results, "TEST")
    for frame, level, true_column, filename in (
        (
            test_chunks,
            "Chunk",
            "translator",
            "test_soft_cmi_chunk_cm.png",
        ),
        (
            test_works,
            "Document",
            "true",
            "test_soft_cmi_document_cm.png",
        ),
    ):
        plot_confusion_matrix(
            frame,
            split_name="TEST",
            level=level,
            true_col=true_column,
            cmap="Blues",
            save_path=config.EMB_FIGURES_DIR / filename,
        )
    plot_per_work_scatter(
        test_works,
        split_name="TEST",
        save_path=config.EMB_FIGURES_DIR / "test_soft_cmi_work_accuracy.png",
    )

    pd.DataFrame([
        _metric_row("TEST", "Soft CMI", test_results)
    ]).to_csv(
        config.COMPARE_DIR / "embeddings" / "final_test_soft_cmi.csv",
        index=False,
        encoding="utf-8-sig",
    )
    model.save(config.MODEL_SAVE_PATH)
    with (config.EMB_PREDICTIONS_DIR / "config.json").open(
        "w", encoding="utf-8"
    ) as config_file:
        json.dump(
            {
                "model": config.MODEL_NAME,
                "layer": config.LAYER_PICK,
                "selected_lambda": config.SELECTED_LAMBDA,
                "baseline_lambda": BASELINE_LAMBDA,
                "max_length": config.MAX_LENGTH,
                "seed": config.SEED,
                "control_ids_excluded": sorted(config.CONTROL_IDS),
            },
            config_file,
            ensure_ascii=False,
            indent=2,
        )

    new_texts = pd.DataFrame([
        {"folder": "DOC_NEW_1", "content": "如是我聞。一時佛在舍衛國祇樹給孤獨園。"},
        {"folder": "DOC_NEW_1", "content": "爾時世尊告諸比丘。諦聽諦聽。善思念之。"},
    ])
    new_results = model.predict(new_texts)
    print("\n--- PREDICT NEW TEXT ---")
    print(new_results["translator_doc"][["folder", "pred", "n_chunks"]])


if __name__ == "__main__":
    main()
