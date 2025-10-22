"""Configuration settings for the price prediction service."""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Model configuration
MODEL_PATH = MODEL_DIR / "price_prediction_model.pkl"
VECTORIZERS_PATH = MODEL_DIR / "vectorizers.pkl"

# Feature engineering parameters
TFIDF_MAX_FEATURES = 55000
TFIDF_NGRAM_RANGE = (1, 2)
CV_MIN_DF = 10

# API configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_WORKERS = int(os.getenv("API_WORKERS", "1"))

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
