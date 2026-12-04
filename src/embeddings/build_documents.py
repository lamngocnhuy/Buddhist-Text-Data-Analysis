import argparse
import hashlib
import json
import re
from pathlib import Path
import pandas as pd


# loại bỏ các ký tự Hán (CJK Unified Ideographs) để đếm số lượng Hán tự trong tác phẩm
HAN_RE = re.compile(r"[\u4e00-\u9fff]")


def is_han(ch):
    """Kiểm tra ký tự có phải Hán tự hay không (CJK Unified Ideographs)."""
    return bool(HAN_RE.fullmatch(ch))


def han_count(text):
    """Đếm số Hán tự trong text (có thể là str hoặc pd.Series)."""
    return sum(is_han(ch) for ch in str(text))


def normalize_tid(tid):
    """Chuẩn hóa t_id: bỏ T đầu, giữ số và suffix số (T0001-1), bỏ phần mô tả sau đó.
    Agrs:
        tid : str, mã tác phẩm (có thể có T đầu, suffix số, mô tả, v.v.)
    Returns:
        str, t_id chuẩn hóa (T0001, T0001-1, T0001-2, v.v.)
    """
    tid = str(tid).strip().upper()
    tid = re.sub(r"^T", "", tid)
    # Giữ mã số và suffix số (T0001-1), nhưng bỏ phần tên mô tả sau đó.
    # Các tên variant không có suffix số (T0001-minus-30) được gộp về T0001.
    m = re.match(r"^(\d+)([A-Z]?)(.*)$", tid)
    if not m:
        return tid
    suffix = ""
    suffix_match = re.match(r"^-(\d+)(?:$|[-_])", m.group(3))
    if suffix_match:
        suffix = f"-{int(suffix_match.group(1))}"
    return f"T{int(m.group(1)):04d}{m.group(2) or ''}{suffix}"


def download_drive_file(filename, url, data_dir):
    """Tải một file từ Google Drive vào data_dir (bỏ qua nếu đã có).
    Args:
        filename : str, tên file lưu trong data_dir
        url      : str, URL Google Drive
        data_dir : str/Path, thư mục lưu file
    Returns:
        Path, đường dẫn tới file đã tải về
    """
    import gdown

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / filename

    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Đã tồn tại: {filename} ({output_path.stat().st_size / 1024**2:.2f} MB)")
        return output_path

    print(f"Downloading: {filename}")
    result = gdown.download(url=url, output=str(output_path), quiet=False, fuzzy=True)
    if result is None or not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Không tải được file hợp lệ: {filename}")
    return output_path


def _sig(*parts):
    """Tạo chữ ký MD5 từ các phần dữ liệu (dùng để cache)."""
    h = hashlib.md5()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode("utf-8"))
    return h.hexdigest()[:10]


def assert_disjoint(**id_sets):
    """Kiểm tra các tập t_id không giao nhau, ví dụ assert_disjoint(train=a, val=b, test=c)."""
    names = list(id_sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(id_sets[a]) & set(id_sets[b])
            assert not overlap, f"Leakage {a.upper()}/{b.upper()}: {sorted(overlap)[:5]}"



META_COLS = ["translator", "topic_group", "topic_primary"]


def load_metadata(*paths):
    """Đọc metadata từ CSV/JSON, trả về DataFrame với cột t_id và các META_COLS."""
    frames = []
    for p in paths:
        p = Path(p)
        df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_json(p)
        if "t_id" not in df.columns and "folder" in df.columns:
            df = df.rename(columns={"folder": "t_id"})
        assert "t_id" in df.columns, f"{p.name}: không có cột t_id/folder"
        keep = ["t_id"] + [c for c in META_COLS if c in df.columns]
        frames.append(df[keep])

    meta = pd.concat(frames, ignore_index=True)
    meta["t_id"] = meta["t_id"].map(normalize_tid)

    label_cols = [c for c in META_COLS if c in meta.columns]
    # cùng t_id mà nhãn khác nhau => lỗi nguồn dữ liệu
    conflict = meta.dropna(subset=label_cols, how="all").drop_duplicates().groupby("t_id").size()
    conflict = conflict[conflict > 1]
    assert conflict.empty, f"Metadata mâu thuẫn ở: {sorted(conflict.index)[:10]}"

    meta = meta.groupby("t_id", as_index=False).first()
    for c in META_COLS:
        if c not in meta.columns:
            meta[c] = pd.NA
    return meta[["t_id"] + META_COLS]



COLUMNS = ["t_id", "content", "source", "translator", "topic_group",
           "topic_primary", "type", "n_han"]


def build_documents(data_root, meta_df, filename="CB.txt", min_han=1, missing_meta="error"):
    """
    Đọc các file trong data_root, gắn metadata, trả về (docs, report).

    Args:
        data_root     : str/Path, thư mục chứa dữ liệu
        meta_df       : DataFrame, metadata
        filename      : str, tên file cần đọc
        min_han       : int, số Hán tự tối thiểu
        missing_meta  : str, "error" hoặc "drop"

    Returns:
        tuple: (DataFrame, dict)
    """
    assert missing_meta in ("error", "drop")
    data_root = Path(data_root)
    assert data_root.is_dir(), f"Không thấy thư mục: {data_root}"

    rows = []
    for d in sorted(p for p in data_root.iterdir()
                    if p.is_dir() and re.match(r"^T?\d+", p.name, re.I)):
        f = d / filename
        if not f.is_file():
            continue
        rows.append({
            "t_id": normalize_tid(d.name),
            "content": f.read_text(encoding="utf-8-sig"),
            "source": str(f.relative_to(data_root)),   
            "type": "whole",
        })
    assert rows, f"Không tìm thấy {filename} nào trong {data_root}"

    docs = pd.DataFrame(rows)
    dup = docs["t_id"][docs["t_id"].duplicated()].unique()
    assert len(dup) == 0, f"Trùng t_id sau chuẩn hóa: {sorted(dup)[:10]}"

    meta = meta_df.copy()
    meta["t_id"] = meta["t_id"].map(normalize_tid)
    docs = docs.merge(meta, on="t_id", how="left", validate="one_to_one")

    no_meta = docs.loc[
        docs[[c for c in META_COLS if c in docs.columns]].isna().any(axis=1),
        "t_id",
    ].tolist()
    if no_meta and missing_meta == "error":
        raise AssertionError(f"{len(no_meta)} tác phẩm thiếu metadata, ví dụ {no_meta[:10]}")
    docs = docs[~docs["t_id"].isin(no_meta)]

    docs["n_han"] = docs["content"].map(han_count)
    too_short = docs.loc[docs["n_han"] < min_han, "t_id"].tolist()
    docs = docs[docs["n_han"] >= min_han]

    docs = docs[COLUMNS].sort_values("t_id").reset_index(drop=True)
    report = {
        "n_found": len(rows),
        "n_kept": len(docs),
        "dropped_no_metadata": no_meta,
        "dropped_too_short": too_short,
        "metadata_without_text": sorted(set(meta["t_id"]) - {r["t_id"] for r in rows}),
    }
    return docs, report


def build_documents_from_catalogue(catalogue_path, data_root, filename="CB.txt", min_han=1):
    """Lấy t_id từ final_corpus.csv, đọc và gộp toàn bộ thư mục RAW cùng mã.
    Args:
        catalogue_path : str/Path, file CSV catalogue có cột t_id
        data_root      : str/Path, thư mục chứa các thư mục T*/CB.txt
        filename       : str, tên file cần đọc
        min_han        : int, số Hán tự tối thiểu
    Returns:
        tuple: (DataFrame, dict)
    """
    catalogue_path = Path(catalogue_path)
    data_root = Path(data_root)
    assert catalogue_path.is_file(), f"Không thấy catalogue: {catalogue_path}"
    assert data_root.is_dir(), f"Không thấy thư mục: {data_root}"

    catalogue = pd.read_csv(catalogue_path)
    assert "t_id" in catalogue.columns, "Catalogue thiếu cột t_id"

    if "include_core" in catalogue.columns:
        catalogue = catalogue[catalogue["include_core"].fillna(False).astype(bool)]

    catalogue = catalogue.copy()
    catalogue["t_id"] = catalogue["t_id"].map(normalize_tid)
    catalogue = catalogue.drop_duplicates("t_id", keep="first")

    raw_groups = {}
    for d in sorted(data_root.iterdir(), key=lambda p: p.name):
        if d.is_dir() and re.match(r"^T?\d+", d.name, re.I):
            raw_groups.setdefault(normalize_tid(d.name), []).append(d)

    rows = []
    missing_text = []
    for row in catalogue.itertuples(index=False):
        tid = row.t_id
        folders = raw_groups.get(tid, [])
        parts = []
        sources = []
        for folder in folders:
            text_path = folder / filename
            if not text_path.is_file():
                continue
            parts.append(text_path.read_text(encoding="utf-8-sig"))
            sources.append(str(text_path.relative_to(data_root)))

        if not parts:
            missing_text.append(tid)
            continue

        rows.append({
            "t_id": tid,
            "content": "\n".join(parts),
            "source": " | ".join(sources),
            "translator": getattr(row, "translator", pd.NA),
            "topic_group": getattr(row, "topic_group", pd.NA),
            "topic_primary": getattr(row, "topic_primary", pd.NA),
            "type": "whole",
        })

    assert rows, "Không xây dựng được tài liệu nào"

    docs = pd.DataFrame(rows)
    docs["n_han"] = docs["content"].map(han_count)
    too_short = docs.loc[docs["n_han"] < min_han, "t_id"].tolist()
    docs = docs[docs["n_han"] >= min_han]

    docs = docs[COLUMNS].sort_values("t_id").reset_index(drop=True)
    report = {
        "n_found": len(rows),
        "n_kept": len(docs),
        "dropped_no_metadata": [],
        "dropped_too_short": too_short,
        "metadata_without_text": missing_text,
    }
    return docs, report


def validate_documents(docs):
    """Kiểm tra tính hợp lệ của DataFrame docs."""
    required = {"t_id", "content", "translator", "topic_group", "topic_primary"}
    missing = required - set(docs.columns)
    assert not missing, f"Thiếu cột: {missing}"
    assert docs["t_id"].is_unique, "t_id bị trùng"
    assert docs["content"].notna().all(), "Còn content rỗng (NaN)"
    assert docs[["translator", "topic_group", "topic_primary"]].notna().all().all(), "Còn nhãn rỗng"
    assert (docs["content"].map(han_count) > 0).all(), "Có tác phẩm không có Hán tự"


def corpus_signature(docs):
    """Tạo chữ ký MD5 của corpus docs (dùng để cache)."""
    d = docs.sort_values("t_id")
    parts = []
    for column in COLUMNS:
        if column in d.columns:
            parts.append("\x00".join(d[column].fillna("").astype(str)))
    return _sig(*parts)


def save_documents(docs, out_path, report=None):
    """Ghi DataFrame docs ra CSV UTF-8 (không BOM) và file meta JSON.
    Args:
        docs     : DataFrame, các tác phẩm
        out_path : str/Path, file CSV đầu ra
        report   : dict, thông tin báo cáo (tùy chọn)
    Returns:
        dict, thông tin về corpus (signature, n_docs, v.v.)
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    docs.to_csv(out_path, index=False, encoding="utf-8")  
    info = {"signature": corpus_signature(docs), "n_docs": len(docs)}
    if report:
        info.update(report)
    out_path.with_suffix(".meta.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def main():
    ap = argparse.ArgumentParser(description="Dựng file tác phẩm gộp (mỗi dòng một tác phẩm).")
    ap.add_argument("--data-root", required=True, help="Thư mục chứa T*/CB.txt")
    ap.add_argument("--meta", nargs="+", help="CSV/JSON chứa metadata")
    ap.add_argument("--catalogue", help="Catalogue có cột t_id và metadata")
    ap.add_argument("--out", required=True, help="File CSV đầu ra")
    ap.add_argument("--filename", default="CB.txt")
    ap.add_argument("--min-han", type=int, default=1)
    ap.add_argument("--missing-meta", choices=["error", "drop"], default="error")
    a = ap.parse_args()

    if not a.catalogue and not a.meta:
        ap.error("Cần truyền --catalogue hoặc --meta")

    if a.catalogue:
        docs, report = build_documents_from_catalogue(
            a.catalogue, a.data_root, a.filename, a.min_han)
    else:
        meta = load_metadata(*a.meta)
        docs, report = build_documents(
            a.data_root, meta, a.filename, a.min_han, a.missing_meta)
    validate_documents(docs)
    info = save_documents(docs, a.out, report)

    print(f"{info['n_docs']} tác phẩm -> {a.out} | signature {info['signature']}")
    for k in ("dropped_no_metadata", "dropped_too_short", "metadata_without_text"):
        if report[k]:
            print(f"  {k}: {len(report[k])} (ví dụ {report[k][:5]})")


if __name__ == "__main__":
    main()
