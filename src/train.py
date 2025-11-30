"""
Training script for Decision Tree model.
Orchestrates data loading, preprocessing, training, and evaluation.
"""
import sys
from pathlib import Path

# Add project root to path to enable imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pickle
import logging
from sklearn.tree import DecisionTreeClassifier
from src.config import (
    MODELS_SAVED_DIR,
    MODEL_FILENAME,
    MODEL_HYPERPARAMETERS
)
from src.dataLoader import load_and_split_data
from src.preprocessing import encode_target, save_label_encoder
from src.evaluate import evaluate_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_model():
    """
    Main training function.
    Loads data, preprocesses, trains model, evaluates, and saves everything.
    """
    logger.info("=" * 60)
    logger.info("Starting Decision Tree Model Training")
    logger.info("=" * 60)
    
    # Step 1: Load and split data
    logger.info("\n[1/5] Loading and splitting data...")
    X_train, X_test, y_train, y_test = load_and_split_data()
    
    # Step 2: Preprocess target variable (label encoding)
    logger.info("\n[2/5] Preprocessing target variable...")
    y_train_encoded, encoder = encode_target(y_train)
    y_test_encoded, _ = encode_target(y_test, encoder=encoder)
    
    # Step 3: Train model
    logger.info("\n[3/5] Training Decision Tree model...")
    logger.info(f"Hyperparameters: {MODEL_HYPERPARAMETERS}")
    
    model = DecisionTreeClassifier(**MODEL_HYPERPARAMETERS)
    model.fit(X_train, y_train_encoded)
    
    logger.info("Model training completed!")
    
    # Step 4: Evaluate model
    logger.info("\n[4/5] Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test_encoded, encoder=encoder)
    
    # Step 5: Save model and encoder
    logger.info("\n[5/5] Saving model and encoder...")
    model_path = MODELS_SAVED_DIR / MODEL_FILENAME
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to {model_path}")
    
    save_label_encoder(encoder)
    
    logger.info("\n" + "=" * 60)
    logger.info("Training completed successfully!")
    logger.info("=" * 60)
    logger.info(f"\nFinal Metrics:")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    logger.info(f"  Recall (macro): {metrics['recall_macro']:.4f}")
    logger.info(f"  F1-Score (macro): {metrics['f1_macro']:.4f}")
    logger.info(f"\nModel saved to: {model_path}")
    logger.info(f"Metrics saved to: {MODELS_SAVED_DIR.parent / 'metrics'}")
    
    return model, encoder, metrics


if __name__ == "__main__":
    try:
        train_model()
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise

