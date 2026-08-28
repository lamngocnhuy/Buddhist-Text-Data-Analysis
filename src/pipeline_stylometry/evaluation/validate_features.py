import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_selection import f_classif
from sklearn.metrics import f1_score, classification_report


def _column_stats(X):
    if sparse.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
        var = np.maximum(mean_sq - mean ** 2, 0)
        nonzero = np.asarray((X != 0).sum(axis=0)).ravel() / X.shape[0]
    else:
        mean = X.mean(axis=0)
        var = X.var(axis=0)
        nonzero = (X != 0).mean(axis=0)
    return mean, var, nonzero


def check_feature_matrix(X, y, feature_names, blocks=None, name="train", is_train=True, verbose=True):
    n_samples, n_features = X.shape
    mean, var, nonzero = _column_stats(X)
    data = X.data if sparse.issparse(X) else X

    report = {
        "name": name,
        "is_train": is_train,
        "n_samples": n_samples,
        "n_features": n_features,
        "sparsity": float(1 - nonzero.mean()),
        "n_nan": int(np.isnan(data).sum()),
        "n_inf": int(np.isinf(data).sum()),
        "n_constant": int((var == 0).sum()),
        "n_all_zero": int((nonzero == 0).sum()),
        "samples_per_feature": n_samples / n_features,
        "warnings": [],
    }

    # phân bố lớp
    labels, counts = np.unique(y, return_counts=True)
    report["class_distribution"] = dict(zip(labels.tolist(), counts.tolist()))
    report["imbalance_ratio"] = float(counts.max() / counts.min())

    # sinh cảnh báo
    if report["n_nan"] or report["n_inf"]:
        report["warnings"].append(
            f"Có {report['n_nan']} giá trị NaN và {report['n_inf']} giá trị Inf.")
    if is_train:
        if report["n_constant"]:
            report["warnings"].append(
                f"{report['n_constant']:,} đặc trưng hằng số, không mang thông tin.")
        if report["samples_per_feature"] < 1:
            report["warnings"].append(
                f"Số mẫu ít hơn số đặc trưng ({report['samples_per_feature']:.2f} mẫu/chiều), "
                "dễ quá khớp. Nên giảm max_features hoặc tăng regularization.")
    if report["imbalance_ratio"] > 3:
        report["warnings"].append(
            f"Các lớp mất cân bằng {report['imbalance_ratio']:.1f} lần. "
            "Nên dùng class_weight='balanced' và báo cáo macro-F1.")

    # thống kê theo từng khối
    if blocks:
        rows = []
        for block_name, sl in blocks.items():
            rows.append({
                "khối": block_name,
                "số chiều": sl.stop - sl.start,
                "độ thưa": round(1 - nonzero[sl].mean(), 4),
                "phương sai TB": round(float(var[sl].mean()), 4),
            })
        report["block_table"] = pd.DataFrame(rows)

    if verbose:
        print("=" * 60)
        print(f"KIỂM TRA FEATURE MATRIX - {name.upper()}")
        print("=" * 60)
        print(f"Kích thước: {n_samples:,} mẫu x {n_features:,} đặc trưng")
        print(f"Độ thưa: {report['sparsity']:.2%}")
        if is_train:
            print(f"Số mẫu / số chiều: {report['samples_per_feature']:.2f}")
        print(f"NaN: {report['n_nan']} | Inf: {report['n_inf']} | "f"cột hằng số: {report['n_constant']} | cột toàn 0: {report['n_all_zero']}")
        if not is_train:
            print("(Tập test dùng lại số chiều của train, nên cột toàn 0 là bình thường: ""đó là các n-gram chỉ xuất hiện ở train.)")

        if blocks:
            print("\nTheo từng khối:")
            print(report["block_table"].to_string(index=False))

        print("\nPhân bố lớp:")
        total = counts.sum()
        for label, count in sorted(report["class_distribution"].items(), key=lambda x: -x[1]):
            print(f"  {label:<15} {count:>6,} ({count / total:.1%})")
        print(f"Tỉ lệ mất cân bằng: {report['imbalance_ratio']:.2f}")

        print("\nCảnh báo:")
        if report["warnings"]:
            for w in report["warnings"]:
                print(f"{w}")
        else:
            print("Không có. Ma trận sẵn sàng để huấn luyện.")
        print()

    return report


def top_features_by_anova(X, y, feature_names, top_k=20):
    _, var, _ = _column_stats(X)
    valid = np.flatnonzero(var > 0)

    scores = np.zeros(X.shape[1], dtype=float)
    scores[valid], _ = f_classif(X[:, valid], y)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    top_idx = np.argsort(scores)[::-1][:top_k]
    return pd.DataFrame({
        "đặc trưng": [feature_names[i] for i in top_idx],
        "điểm F": scores[top_idx].round(2),
    })


def compare_train_test(X_train, X_test, feature_names, top_k=10, verbose=True):
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            f"Số chiều không khớp: train {X_train.shape[1]} vs test {X_test.shape[1]}. "
            "Nhiều khả năng extractor đã bị fit lại trên tập test.")

    mean_tr, var_tr, nonzero_tr = _column_stats(X_train)
    mean_te, _, nonzero_te = _column_stats(X_test)
    drift = np.abs(mean_tr - mean_te) / (np.sqrt(var_tr) + 1e-9)

    unused = int(((nonzero_tr > 0) & (nonzero_te == 0)).sum())
    top_idx = np.argsort(drift)[::-1][:top_k]

    result = {
        "drift_mean": float(drift.mean()),
        "n_features_drift_high": int((drift > 1).sum()),
        "n_features_unused_in_test": unused,
        "top_drift": pd.DataFrame({
            "đặc trưng": [feature_names[i] for i in top_idx],
            "độ lệch": drift[top_idx].round(3),
        }),
    }

    if verbose:
        print(f"Độ lệch phân bố trung bình : {result['drift_mean']:.3f} độ lệch chuẩn")
        print(f"Số đặc trưng lệch > 1 std  : {result['n_features_drift_high']:,}")
        print(f"Đặc trưng không có ở test  : {unused:,} "f"({unused / X_train.shape[1]:.1%})")
        print("\nCác đặc trưng lệch nhiều nhất:")
        print(result["top_drift"].to_string(index=False))
    return result


def check_leakage(df_train, df_test, verbose=True):
    train_folders = set(df_train["folder"])
    test_folders = set(df_test["folder"])
    overlap = sorted(train_folders & test_folders)
    duplicate = set(df_train["text_clean"]) & set(df_test["text_clean"])

    result = {
        "n_folders_train": len(train_folders),
        "n_folders_test": len(test_folders),
        "overlap_folders": overlap,
        "n_duplicate_chunks": len(duplicate),
    }

    if verbose:
        print(f"Tác phẩm train: {len(train_folders)} | test: {len(test_folders)}")
        if overlap:
            print(f"RÒ RỈ: {len(overlap)} tác phẩm nằm ở cả hai tập: "f"{', '.join(overlap[:10])}")
            print("Cần chia dữ liệu theo folder thay vì theo chunk.")
        if duplicate:
            print(f"RÒ RỈ: {len(duplicate)} chunk trùng nội dung hoàn toàn.")
        if not overlap and not duplicate:
            print("Không phát hiện rò rỉ.")
    return result


def _work_vectors(X, df, sl=None):
    if sl is not None:
        X = X[:, sl]
    folders = np.asarray(df["folder"])
    works = list(dict.fromkeys(folders.tolist()))

    rows, labels = [], []
    for w in works:
        mask = folders == w
        rows.append(np.asarray(X[mask].mean(axis=0)).ravel())
        labels.append(df.loc[mask, "translator"].iloc[0])

    V = np.vstack(rows)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    return works, V, labels


def check_content_overlap(X_train, df_train, X_test, df_test, blocks=None, threshold=0.9, verbose=True):
    sl = blocks["char"] if blocks and "char" in blocks else None
    tr_works, V_tr, tr_labels = _work_vectors(X_train, df_train, sl)
    te_works, V_te, te_labels = _work_vectors(X_test, df_test, sl)

    sim = V_te @ V_tr.T

    rows = []
    for i, work in enumerate(te_works):
        j = int(np.argmax(sim[i]))
        rows.append({
            "tác phẩm test": work,
            "dịch giả": te_labels[i],
            "giống nhất ở train": tr_works[j],
            "dịch giả train": tr_labels[j],
            "cosine": round(float(sim[i, j]), 3),
        })

    table = pd.DataFrame(rows)
    table["khác dịch giả"] = table["dịch giả"] != table["dịch giả train"]
    table = table.sort_values("cosine", ascending=False)

    risky = table[(table["cosine"] >= threshold) & table["khác dịch giả"]]
    result = {
        "table": table,
        "risky": risky,
        "n_risky": len(risky),
        "mean_cosine": float(table["cosine"].mean()),
    }

    if verbose:
        print(f"Cosine trung bình test-train (cấp tác phẩm): {result['mean_cosine']:.3f}")
        print(f"Cặp giống >= {threshold} nhưng khác dịch giả: {len(risky)}\n")
        print(table.to_string(index=False))
        if len(risky):
            print("\nCác cặp này nhiều khả năng là bản dịch song song của cùng một bản gốc.")
            print("Nếu mô hình dự đoán sai đúng vào các tác phẩm này thì đó là bằng chứng")
            print("mô hình đang bám nội dung kinh chứ không bám văn phong dịch giả.")
    return result


def summarize_split(df_train, df_test, verbose=True):
    def count(df, prefix):
        return df.groupby("translator").agg(**{
            f"{prefix}_works": ("folder", "nunique"),
            f"{prefix}_chunks": ("folder", "size"),
        })

    table = count(df_train, "train").join(count(df_test, "test"), how="outer").fillna(0).astype(int)
    total_works = table["train_works"] + table["test_works"]
    total_chunks = table["train_chunks"] + table["test_chunks"]
    table["test_work_pct"] = (table["test_works"] / total_works * 100).round(1)
    table["test_chunk_pct"] = (table["test_chunks"] / total_chunks * 100).round(1)
    table = table.sort_values("train_chunks", ascending=False)

    if verbose:
        print(table.to_string())
        gap = table["test_chunk_pct"].max() - table["test_chunk_pct"].min()
        if gap > 15:
            print(f"\nTỉ lệ chunk dành cho test chênh nhau {gap:.1f} điểm phần trăm ""giữa các dịch giả. Nên báo cáo macro-F1 thay vì accuracy.")
    return table


def evaluate_by_work(df, y_true, y_pred, verbose=True):
    table = pd.DataFrame({
        "folder": np.asarray(df["folder"]),
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
    })

    rows = []
    for folder, group in table.groupby("folder"):
        votes = group["y_pred"].value_counts()
        rows.append({
            "folder": folder,
            "thực tế": group["y_true"].iloc[0],
            "dự đoán": votes.index[0],
            "số chunk": len(group),
            "tỉ lệ phiếu": round(votes.iloc[0] / len(group), 3),
        })

    work = pd.DataFrame(rows)
    work["đúng"] = work["thực tế"] == work["dự đoán"]
    work = work.sort_values(["đúng", "tỉ lệ phiếu"])

    result = {
        "n_works": len(work),
        "accuracy": float(work["đúng"].mean()),
        "macro_f1": float(f1_score(work["thực tế"], work["dự đoán"], average="macro")),
        "table": work,
    }

    if verbose:
        print(f"Đánh giá ở cấp tác phẩm ({result['n_works']} tác phẩm)")
        print(f"Accuracy : {result['accuracy']:.4f}")
        print(f"Macro-F1 : {result['macro_f1']:.4f}\n")
        print(classification_report(work["thực tế"], work["dự đoán"], digits=3, zero_division=0))
        wrong = work[~work["đúng"]]
        if len(wrong):
            print("Các tác phẩm dự đoán sai:")
            print(wrong.drop(columns="đúng").to_string(index=False))
        else:
            print("Không có tác phẩm nào dự đoán sai.")
    return result


def plot_features(X, y, feature_names, blocks=None, save_path=None):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import TruncatedSVD

    _, var, nonzero = _column_stats(X)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (1) phân bố lớp
    labels, counts = np.unique(y, return_counts=True)
    order = np.argsort(counts)[::-1]
    axes[0, 0].bar(range(len(labels)), counts[order], color="steelblue")
    axes[0, 0].set_xticks(range(len(labels)))
    axes[0, 0].set_xticklabels(labels[order], rotation=30, ha="right", fontsize=8)
    axes[0, 0].set_title("Số chunk theo dịch giả")

    # (2) phân bố phương sai
    positive_var = var[var > 0]
    axes[0, 1].hist(np.log10(positive_var), bins=50, color="darkorange")
    axes[0, 1].set_title(f"log10(phương sai) - {(var == 0).sum()} cột hằng số")
    axes[0, 1].set_xlabel("log10(var)")

    # (3) độ thưa theo khối
    if blocks:
        names = list(blocks)
        values = [1 - nonzero[blocks[b]].mean() for b in names]
        axes[1, 0].bar(names, values, color="seagreen")
        axes[1, 0].set_ylim(0, 1.1)
        for i, v in enumerate(values):
            axes[1, 0].text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
        axes[1, 0].set_title("Độ thưa theo khối đặc trưng")
    else:
        axes[1, 0].hist(nonzero, bins=50, color="seagreen")
        axes[1, 0].set_title("Tỉ lệ giá trị khác 0 của mỗi đặc trưng")

    # (4) chiếu 2 chiều bằng TruncatedSVD
    coords = TruncatedSVD(n_components=2, random_state=42).fit_transform(X)
    for label in np.unique(y):
        mask = np.asarray(y) == label
        axes[1, 1].scatter(coords[mask, 0], coords[mask, 1], s=6, alpha=0.5, label=label)
    axes[1, 1].legend(fontsize=7, markerscale=2)
    axes[1, 1].set_title("Chiếu 2 chiều bằng TruncatedSVD (LSA)")
    axes[1, 1].set_xlabel("Thành phần 1")
    axes[1, 1].set_ylabel("Thành phần 2")

    plt.tight_layout()
    if save_path:
        from pathlib import Path
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Đã lưu biểu đồ: {save_path}")
    plt.show()
