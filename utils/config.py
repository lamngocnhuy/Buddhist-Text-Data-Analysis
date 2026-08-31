from transformers import AutoModel, AutoTokenizer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "01_raw"
CATALOGUE_DIR = ROOT / "data" / "02_catalogue"
CHUNKS_DIR = ROOT / "data" / "03_chunks"
MERGED_FILE = CHUNKS_DIR /"chunks_merged.json"
MAPPING_CSV = CATALOGUE_DIR / "final_corpus.csv"
SELECTED_CORPUS = CATALOGUE_DIR / "selected_corpus.csv"

#dataset
OUTPUT_TRAIN = CHUNKS_DIR / "train.json"
OUTPUT_VAL = CHUNKS_DIR / "val.json"
OUTPUT_TEST = CHUNKS_DIR / "test.json"
OUTPUT_SPLIT_INFO = CHUNKS_DIR / "split_folders.csv"

#contextual
EMB = {
    "model_name": "ethanyt/guwenbert-base",
    "max_length": 512,
    "default_idf": 1.0,
}


#stylometry
STYLOMETRY_DIR = ROOT / "data" / "04_stylometry"
FIGURES_DIR = ROOT / "outputs" / "figures"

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


