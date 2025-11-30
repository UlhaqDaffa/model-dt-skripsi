"""
Preprocessing module for Decision Tree API.
Handles label encoding for target variable.
"""
import sys
from pathlib import Path

# Add project root to path to enable imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pickle
import logging
from sklearn.preprocessing import LabelEncoder
from src.config import MODELS_SAVED_DIR, LABEL_ENCODER_FILENAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_label_encoder(y):
    """
    Create and fit a label encoder for target variable.
    
    Args:
        y: Target variable array (research area codes)
        
    Returns:
        LabelEncoder: Fitted label encoder
    """
    encoder = LabelEncoder()
    encoder.fit(y)
    
    logger.info(f"Label encoder created with {len(encoder.classes_)} classes:")
    for i, cls in enumerate(encoder.classes_):
        logger.info(f"  {i}: {cls}")
    
    return encoder


def encode_target(y, encoder=None):
    """
    Encode target variable using label encoder.
    
    Args:
        y: Target variable array (research area codes)
        encoder: Optional pre-fitted encoder. If None, creates new one.
        
    Returns:
        tuple: (encoded_y, encoder)
    """
    if encoder is None:
        encoder = create_label_encoder(y)
    
    y_encoded = encoder.transform(y)
    
    return y_encoded, encoder


def decode_target(y_encoded, encoder):
    """
    Decode encoded target variable back to original labels.
    
    Args:
        y_encoded: Encoded target variable array
        encoder: Fitted label encoder
        
    Returns:
        np.ndarray: Decoded target variable array
    """
    return encoder.inverse_transform(y_encoded)


def save_label_encoder(encoder, filepath=None):
    """
    Save label encoder to disk.
    
    Args:
        encoder: Fitted label encoder
        filepath: Optional custom filepath. Defaults to config path.
    """
    if filepath is None:
        filepath = MODELS_SAVED_DIR / LABEL_ENCODER_FILENAME
    
    with open(filepath, 'wb') as f:
        pickle.dump(encoder, f)
    logger.info(f"Label encoder saved to {filepath}")


def load_label_encoder(filepath=None):
    """
    Load label encoder from disk.
    
    Args:
        filepath: Optional custom filepath. Defaults to config path.
        
    Returns:
        LabelEncoder: Loaded label encoder
        
    Raises:
        FileNotFoundError: If encoder file doesn't exist
    """
    if filepath is None:
        filepath = MODELS_SAVED_DIR / LABEL_ENCODER_FILENAME
    
    if not filepath.exists():
        raise FileNotFoundError(f"Label encoder not found at {filepath}")
    
    with open(filepath, 'rb') as f:
        encoder = pickle.load(f)
    logger.info(f"Label encoder loaded from {filepath}")
    
    return encoder

