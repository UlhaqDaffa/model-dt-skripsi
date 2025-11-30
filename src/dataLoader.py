"""
Data loading module for Decision Tree API.
Handles CSV loading and train/test splitting.
"""
import sys
from pathlib import Path

# Add project root to path to enable imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from src.config import (
    TRAINING_DATA_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data():
    """
    Load training data from CSV file.
    
    Returns:
        pd.DataFrame: Loaded dataset
        
    Raises:
        FileNotFoundError: If training data file doesn't exist
    """
    if not TRAINING_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data file not found at {TRAINING_DATA_PATH}. "
            "Please ensure data/training_data.csv exists."
        )
    
    logger.info(f"Loading data from {TRAINING_DATA_PATH}")
    df = pd.read_csv(TRAINING_DATA_PATH)
    
    logger.info(f"Loaded {len(df)} samples with {len(df.columns)} columns")
    logger.info(f"Columns: {list(df.columns)}")
    
    # Validate required columns exist
    missing_features = set(FEATURE_COLUMNS) - set(df.columns)
    if missing_features:
        raise ValueError(f"Missing required feature columns: {missing_features}")
    
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")
    
    return df


def split_data(df):
    """
    Split data into train and test sets.
    
    Args:
        df: DataFrame with features and target
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test) as numpy arrays
    """
    # Extract features and target
    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values
    
    # Log class distribution
    unique, counts = np.unique(y, return_counts=True)
    logger.info("Class distribution in full dataset:")
    for cls, count in zip(unique, counts):
        logger.info(f"  {cls}: {count} samples ({count/len(y)*100:.1f}%)")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y  # Maintain class distribution
    )
    
    logger.info(f"Train set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    
    return X_train, X_test, y_train, y_test


def load_and_split_data():
    """
    Load data and split into train/test sets.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test) as numpy arrays
    """
    df = load_data()
    return split_data(df)

