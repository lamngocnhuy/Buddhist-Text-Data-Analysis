from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from matplotlib.lines import Line2D

def plot_confusion_matrix(
    df: pd.DataFrame,
    split_name="TEST",
    level="Document",
    true_col="true",
    pred_col="pred",
    cmap="Blues",
    save_path=None,
):
    labels = sorted(set(df[true_col].dropna()).union(set(df[pred_col].dropna())))
    cm = confusion_matrix(df[true_col], df[pred_col], labels=labels)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    annot = np.array([[f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})" for j in range(len(labels))] for i in range(len(labels))])

    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(
        cm_norm, annot=annot, fmt="", cmap=cmap, vmin=0.0, vmax=1.0,
        xticklabels=labels, yticklabels=labels,
        cbar_kws={"label": "Tỷ lệ hồi quy theo hàng"}, ax=ax
    )
    level_vi = {"Document": "tác phẩm", "Chunk": "đoạn văn"}.get(level, level.lower())
    split_vi = {"VAL": "tập xác thực", "TEST": "tập kiểm tra"}.get(split_name, split_name)
    ax.set_title(
        f"Ma trận nhầm lẫn phân loại dịch giả ở mức {level_vi} ({split_vi})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Dịch giả dự đoán", fontsize=11, fontweight="bold")
    ax.set_ylabel("Dịch giả thực tế", fontsize=11, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

def plot_per_work_scatter(doc_df: pd.DataFrame, split_name="TEST", save_path=None):
    per_work = doc_df.copy()
    per_work["doc_ok"] = per_work["is_correct"].astype(bool)

    labels = sorted(per_work["true"].dropna().unique())
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(9, 5))
    for index, translator in enumerate(labels):
        group = per_work[per_work["true"] == translator]
        colors = np.where(group["doc_ok"], "tab:blue", "tab:red")
        y_positions = np.full(len(group), index) + rng.uniform(-0.15, 0.15, len(group))
        ax.scatter(
            group["chunk_accuracy"],
            y_positions,
            c=colors,
            s=28,
            alpha=0.8,
        )

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Tỷ lệ đoạn văn được dự đoán đúng trong tác phẩm")
    ax.set_xlim(-0.02, 1.02)
    ax.axvline(0.5, linestyle="--", color="gray", linewidth=0.8)
    split_vi = {"VAL": "tập xác thực", "TEST": "tập kiểm tra"}.get(split_name, split_name)
    ax.set_title(f"Độ chính xác phân loại theo tác phẩm ({split_vi})")
    ax.set_ylabel("Dịch giả")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", label="Phân loại tác phẩm đúng",
                   markerfacecolor="tab:blue", markersize=8),
            Line2D([0], [0], marker="o", color="w", label="Phân loại tác phẩm sai",
                   markerfacecolor="tab:red", markersize=8),
        ],
        loc="upper right",
        frameon=True,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()