from utils.config import MODEL, TOKENIZER, MAX_TOKENS, EMB
from collections import Counter
import torch
import numpy as np
from tqdm import tqdm

def build_idf(corpus):
    total = 0
    docs_freq = Counter()
    for entry in corpus.to_dict("records"):
        for chunk in entry["chunks"]:
            total += 1
            docs_freq.update(set(TOKENIZER.tokenize(chunk["content"])))
    idf = {token: torch.log((total + 1)/(docs_freq + 1).clamp_min(1)) + 1.0 for token, freq in docs_freq.item()}
    return idf

def get_embedding(text, idf):
    inputs = TOKENIZER(text, return_tensor="pt", truncation=True, max_length=MAX_TOKENS)
    tokens = TOKENIZER.convert_ids_to_tokens(inputs["input_ids"][0].tolist())
    idf_w = torch.tensor([idf.get(token, EMB['default_idf']) for token in tokens], dtype=torch.float32.view(1, -1, ))
    with torch.no_grad():
        hidden_states = MODEL(**inputs).last_hidden_state
    weights = inputs["attention_mask"].unsqueeze(-1)*idf_w
    return (hidden_states * weights).sum(dim=1).div(weights.sum(dim=1).clamp_min(1e-9).squeeze(0).numpy())

def extract_embeddings(corpus, idf):
    cache = {}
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
    





