from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "01_raw"
CATALOGUE_DIR = ROOT / "data" / "02_catalogue"
CHUNKS_DIR = ROOT / "data" / "03_chunks"
MERGED_FILE = CHUNKS_DIR / "chunks_merged.json"
MAPPING_CSV = CATALOGUE_DIR / "final_corpus.csv"
SELECTED_CORPUS = CATALOGUE_DIR / "selected_corpus.csv"

OUTPUT_TRAIN = CHUNKS_DIR / "train.json"
OUTPUT_VAL = CHUNKS_DIR / "val.json"
OUTPUT_TEST = CHUNKS_DIR / "test.json"
OUTPUT_SPLIT_INFO = CHUNKS_DIR / "split_folders.csv"

EMB = {
    "model_name": "ethanyt/guwenbert-base",
    "max_length": 512,
    "default_idf": 1.0,
}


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
    "include_punct": False,
    "dense_weight": 0.125,
}

CHECKPOINTS_DIR = ROOT / "outputs" / "checkpoints"
PREDICTIONS_DIR = ROOT / "outputs" / "predictions"

CLASSIFIER = {
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 5000,
    "random_state": 42,
    "seeds": (0, 1, 2),
    "n_splits": 5,
}

C_VALUES = (0.1, 0.3, 1.0, 3.0, 10.0)
