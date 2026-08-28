from pathlib import Path
from transformers import AutoModel, AutoTokenizer
ROOT = Path(__file__).resolve().parents[1]  

RAW_DIR = ROOT / "data" / "01_raw"
CATALOGUE_DIR = ROOT / "data" / "02_catalogue"
CHUNKS_DIR = ROOT / "data" / "03_chunks"
MERGED_FILE = ROOT / "data" / "all_chunks_merged.json"
SELECTED_CORPUS = ROOT / "data" / "02_catalogue" / "selected_corpus.csv"

STYLOMETRY_DIR = ROOT / "data" / "04_stylometry"
FIGURES_DIR = ROOT / "outputs" / "figures"

OUTPUT_TRAIN = ROOT / "data"  / "train.json"
OUTPUT_TEST = ROOT / "data"  / "test.json"
OUTPUT_SPLIT_INFO = ROOT / "data" / "split_folders.csv"


EMB = {
    'model_name': 'ethanyt/guwenbert-base',
    'max_length': '512',
    'default_idf': 1.0
}

STYLOMETRY = {
    "min_chars": 50,
    "ngram_range": (1, 3),
    "max_features": 5000,
    "min_df": 3,
    "max_df": 0.95,
    "include_formula": True,
    "mattr_window": 100,
    "dense_weight": 0.125,
}

MODEL = AutoModel.from_pretrained(EMB['model_name'])
TOKENIZER = AutoTokenizer.from_pretrained(EMB['model_name'])
