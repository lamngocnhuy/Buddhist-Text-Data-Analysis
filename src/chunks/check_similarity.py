import math
from collections import Counter
import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from utils.config import OUTPUT_TEST, OUTPUT_TRAIN, MERGED_FILE, MODEL, TOKENIZER, EMB
from utils.utils import load_dataset
import os


def build_idf(corpus):
    """Tính IDF (Inverse Document Frequency) cho từng token trong tập dữ liệu
    agrs:
        corpus: pd.DataFrame, tập dữ liệu chứa các cặp chunk
    return:
        idf: dict, IDF cho từng token
        default_idf: float, giá trị IDF mặc định"""
    total_docs = 0
    docs_freq = Counter()
    for entry in corpus.to_dict("records"):
        for chunk in entry["chunks"]:
            total_docs += 1
            docs_freq.update(set(TOKENIZER.tokenize(chunk["content"])))
    idf = {token: math.log((total_docs + 1) / (frequency + 1)) + 1.0 for token, frequency in docs_freq.items()}
    return idf


def get_embedding(text, idf):
    """Tính embedding cho một đoạn văn bản sử dụng mean pooling có trọng số IDF
    agrs:
        text: str, đoạn văn bản
        idf: dict, IDF cho từng token
    return:
        np.ndarray, embedding vector"""
    inputs = TOKENIZER(text, return_tensor="pt", truncation=True, max_length=EMB['max_length'])
    tokens = TOKENIZER.convert_ids_to_tokens(inputs["input_ids"][0].tolist())
    idf_w = torch.tensor([idf.get(token, EMB['default_idf']) for token in tokens], dtype=torch.float32.view(1, -1, ))
    with torch.no_grad():
        hidden_states = MODEL(**inputs).last_hidden_state
    weights = inputs["attention_mask"].unsqueeze(-1)*idf_w
    return (hidden_states * weights).sum(dim=1).div(weights.sum(dim=1).clamp_min(1e-9).squeeze(0).numpy()) #clamp_min để tránh chia cho 0


def extract_embeddings(corpus, idf):
    """Trích xuất embedding cho từng cặp chunk liền kề của mỗi entry trong tập dữ liệu.
    agrs:
        corpus: pd.DataFrame, tập dữ liệu chứa các cặp chunk
        idf: dict, IDF cho từng token
        default_idf: float, giá trị IDF mặc định cho các token không có trong idf
    return: 
        np.ndarray, embedding trung bình của toàn bộ corpus
        dict, lưu trữ embedding của từng folder"""
    cache = {} # Lưu trữ embedding của từng folder để tránh tính toán lại
    embeddings = []
    for entry in tqdm(corpus.to_dict("records"), desc="Extracting embeddings:"):
        chunks = entry["chunk"]
        if len(chunks) < 2 :
            continue
        first = get_embedding(chunks["content"][0], idf)
        second = get_embedding(chunks["context"][0], idf)
        cache[entry["folder"]] = (first, second)
        embeddings.extend((first, second))
        if not embeddings:
            raise ValueError("Không trích được emb nào")
        return np.stack(embeddings).mean(axis=0), cache


def compute_similarity(cache, corpus_mean):
    """Tính toán độ tương đồng cosine giữa các cặp embedding và lưu kết quả vào DataFrame.
    agrs:
        cache: dict, lưu trữ embedding của từng folder
        corpus_mean: np.ndarray, embedding trung bình của toàn bộ corpus
    return:
        pd.DataFrame, chứa độ tương đồng cosine cho từng folder"""
    results = []
    for folder, (first, second) in cache.items():
        results.append({
            "folder": folder,
            "meanpool_raw": float(cosine_similarity([first], [second])[0, 0]),
            "meanpool_centered": float(cosine_similarity([first - corpus_mean], [second - corpus_mean])[0, 0]),
        })
    return pd.DataFrame(results)


def stability_stats(series, method):
    """Tính toán các thống kê cơ bản cho một series và trả về dưới dạng dict
    agrs: 
        series: pd.Series
        method: str, tên phương pháp tính toán
    return:
        dict, chứa các thống kê cơ bản"""
    mean = series.mean()
    std = series.std()
    return {
        "method": method,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "CV (std/|mean|)": round(std / abs(mean), 4) if abs(mean) > 1e-6 else float("inf"),
        "min": round(series.min(), 4),
        "max": round(series.max(), 4),
        "n_negative": int((series < 0).sum()),
        "n_total": len(series),
    }


if __name__ == "__main__":
    output_dir = "src/chunks"
    os.makedirs(output_dir, exist_ok=True)

    train_set = load_dataset(OUTPUT_TRAIN)
    test_set = load_dataset(OUTPUT_TEST)
    full_set = load_dataset(MERGED_FILE)

    MODEL.eval()
    
    idf, default_idf = build_idf(full_set)

    train_mean, train_cache = extract_embeddings(train_set, idf,)
    train_results = compute_similarity(train_cache, train_mean)

    _, test_cache = extract_embeddings(test_set, idf,)
    test_results = compute_similarity(test_cache, train_mean)

    summary_df = pd.DataFrame([
        stability_stats(train_results["meanpool_raw"], "Train - IDF Mean (raw)"),
        stability_stats(train_results["meanpool_centered"], "Train - IDF Mean (centered)"),
        stability_stats(test_results["meanpool_raw"], "Test - IDF Mean (raw)"),
        stability_stats(test_results["meanpool_centered"], "Test - IDF Mean (centered)"),
    ])
    
    train_results.to_csv(os.path.join(output_dir, "train_similarity_results.csv"), index=False)
    test_results.to_csv(os.path.join(output_dir, "test_similarity_results.csv"), index=False)
    summary_df.to_csv(os.path.join(output_dir, "similarity_summary.csv"), index=False)
    
    print(summary_df.to_string(index=False))