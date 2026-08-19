from src.embeddings import get_embedding

def build_features(data, idf):
    x = []
    y = []
    t_id = []
    for item in data:
        folder = item["folder"]
        translator = item["chunks"][0]["metadata"]["translator"]
        for chunk in item["chunks"]:
            text = chunk["content"]
            emb = get_embedding(text, idf)
            x.append(emb)
            y.append(translator)
            t_id.append(folder)
    return x, y, t_id