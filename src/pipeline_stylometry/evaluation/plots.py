from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import confusion_matrix

from .validate_features import column_stats


def _save(fig, save_path):
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(y_true, y_pred, title="Ma trận nhầm lẫn", save_path=None, ax=None):
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    fig = ax.figure
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)
    return _save(fig, save_path)


def plot_features(X, y, blocks=None, save_path=None):
    _, var, nonzero = column_stats(X)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    labels, counts = np.unique(y, return_counts=True)
    order = np.argsort(counts)[::-1]
    axes[0, 0].bar(range(len(labels)), counts[order], color="steelblue")
    axes[0, 0].set_xticks(range(len(labels)))
    axes[0, 0].set_xticklabels(labels[order], rotation=30, ha="right", fontsize=8)
    axes[0, 0].set_title("Số chunk theo dịch giả")

    axes[0, 1].hist(np.log10(var[var > 0]), bins=50, color="darkorange")
    axes[0, 1].set_title(f"log10(phương sai) - {(var == 0).sum()} cột hằng số")

    if blocks:
        names = list(blocks)
        values = [1 - nonzero[blocks[b]].mean() for b in names]
        axes[1, 0].bar(names, values, color="seagreen")
        axes[1, 0].set_ylim(0, 1.1)
        for i, v in enumerate(values):
            axes[1, 0].text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
        axes[1, 0].set_title("Độ thưa theo khối")
    else:
        axes[1, 0].hist(nonzero, bins=50, color="seagreen")
        axes[1, 0].set_title("Tỉ lệ giá trị khác 0")

    coords = TruncatedSVD(n_components=2, random_state=42).fit_transform(X)
    for label in np.unique(y):
        mask = np.asarray(y) == label
        axes[1, 1].scatter(coords[mask, 0], coords[mask, 1], s=6, alpha=0.5, label=label)
    axes[1, 1].legend(fontsize=7, markerscale=2)
    axes[1, 1].set_title("Chiếu 2 chiều bằng TruncatedSVD")

    fig.tight_layout()
    return _save(fig, save_path)


def plot_work_dendrogram(X, df, save_path=None):
    folders = np.asarray(df["folder"])
    works = list(dict.fromkeys(folders.tolist()))
    V = np.vstack([np.asarray(X[folders == w].mean(axis=0)).ravel() for w in works])
    labels = [f"{w} | {df.loc[folders == w, 'translator'].iloc[0]}" for w in works]

    Z = linkage(V, method="average", metric="cosine")
    fig, ax = plt.subplots(figsize=(8, max(6, len(works) * 0.12)))
    dendrogram(Z, labels=labels, orientation="left", ax=ax, leaf_font_size=6)
    ax.set_title("Phân cụm average-linkage ở cấp tác phẩm")
    fig.tight_layout()
    return _save(fig, save_path)


def plot_curve(table, x, y="macro-F1", hue=None, title="", save_path=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    groups = table.groupby(hue) if hue else [("", table)]
    for name, g in groups:
        ax.plot(g[x], g[y], marker="o", label=name)
    if hue:
        ax.legend()
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_leave_one_topic_out(table, cv_value=None, save_path=None):
    topic_col = "thể loại giữ lại"
    score_col = "macro-F1"
    work_col = "số tác phẩm"
    chunk_col = "số chunk test"

    plot_table = table.sort_values(chunk_col, ascending=True).copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(plot_table))
    ax.barh(y, plot_table[score_col], height=0.48, color="#4C91C9")

    for i, (_, row) in enumerate(plot_table.iterrows()):
        ax.text(row[score_col] + 0.012, i,
                f"{row[score_col]:.3f} (n={int(row[work_col])})",
                va="center", fontsize=8)

    if cv_value is not None:
        ax.axvline(cv_value, color="#F46A6A", linestyle="--", linewidth=1.2)
        ax.text(cv_value + 0.008, 0.02, f"CV thông thường {cv_value:.3f}",
                transform=ax.get_xaxis_transform(), va="bottom", fontsize=7,
                color="#666666")

    ax.set_yticks(y)
    ax.set_yticklabels(plot_table[topic_col], fontsize=8)
    ax.set_xlim(0, 1.20)
    ax.set_xticks(np.arange(0, 1.21, 0.2))
    ax.set_xlabel("Macro-F1 (cấp chunk) khi giữ lại thể loại làm tập kiểm tra")
    ax.grid(axis="x", linestyle="-", linewidth=0.8, alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _save(fig, save_path)