"""
Configuration module for Decision Tree API.
Contains paths, hyperparameters, and constants.
"""
import os
from pathlib import Path

# Base directory (project root)
BASE_DIR = Path(__file__).parent.parent

# Data paths
DATA_DIR = BASE_DIR / "data"
TRAINING_DATA_PATH = DATA_DIR / "training_data.csv"

# Model paths
MODELS_DIR = BASE_DIR / "models"
MODELS_SAVED_DIR = MODELS_DIR / "saved"
MODELS_METRICS_DIR = MODELS_DIR / "metrics"

# Model file names
MODEL_FILENAME = "decision_tree_model.pkl"
LABEL_ENCODER_FILENAME = "label_encoder.pkl"

# Model hyperparameters
MODEL_HYPERPARAMETERS = {
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "criterion": "gini",
    "random_state": 42
}

# Feature columns (input features)
FEATURE_COLUMNS = [
    "nilai_algoritma_struktur_data",
    "nilai_pemrograman",
    "nilai_basis_data",
    "nilai_kecerdasan_buatan"
]

# Target column (output)
TARGET_COLUMN = "kode_area_riset"

# Train/test split
TEST_SIZE = 0.2
RANDOM_STATE = 42

# API Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8001"))

# Rate limiting
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "100"))

# Ensure directories exist
MODELS_SAVED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_METRICS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

