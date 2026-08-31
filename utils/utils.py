import json
import pandas as pd
from utils.config import EMB
from transformers import AutoModel, AutoTokenizer

def load_dataset(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return pd.DataFrame(data)
    except ValueError:
        records = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return pd.DataFrame(records)

def load_model_and_tokenizer():
    model = AutoModel.from_pretrained(EMB["model_name"])
    tokenizer = AutoTokenizer.from_pretrained(EMB["model_name"])
    return model, tokenizer