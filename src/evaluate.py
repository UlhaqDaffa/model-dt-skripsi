"""
Evaluation module for Decision Tree API.
Calculates and saves model metrics.
"""
import sys
from pathlib import Path

# Add project root to path to enable imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import logging
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from src.config import MODELS_METRICS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_metrics(y_true, y_pred, labels=None):
    """
    Calculate classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Optional list of label names for display
        
    Returns:
        dict: Dictionary containing all metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    metrics = {
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "precision_weighted": float(precision_weighted),
        "recall_macro": float(recall_macro),
        "recall_weighted": float(recall_weighted),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm.tolist()
    }
    
    return metrics


def save_metrics(metrics, encoder=None):
    """
    Save metrics to files in models/metrics directory.
    
    Args:
        metrics: Dictionary containing metrics
        encoder: Optional label encoder for class names in confusion matrix
    """
    # Save accuracy
    accuracy_path = MODELS_METRICS_DIR / "accuracy.txt"
    with open(accuracy_path, 'w') as f:
        f.write(f"{metrics['accuracy']:.4f}\n")
    logger.info(f"Accuracy saved to {accuracy_path}")
    
    # Save confusion matrix
    cm_path = MODELS_METRICS_DIR / "confusion_matrix.txt"
    cm = np.array(metrics['confusion_matrix'])
    
    with open(cm_path, 'w') as f:
        f.write("Confusion Matrix:\n")
        f.write("=" * 50 + "\n")
        
        # Add header with class names if encoder provided
        if encoder is not None:
            class_names = encoder.classes_
            f.write(" " * 12)
            for name in class_names:
                f.write(f"{name:>8}")
            f.write("\n")
            f.write("-" * (12 + 8 * len(class_names)) + "\n")
            
            for i, row in enumerate(cm):
                f.write(f"{class_names[i]:>10} |")
                for val in row:
                    f.write(f"{val:>8}")
                f.write("\n")
        else:
            # Without class names
            for i, row in enumerate(cm):
                f.write(f"Class {i:>3} |")
                for val in row:
                    f.write(f"{val:>8}")
                f.write("\n")
        
        f.write("=" * 50 + "\n")
    
    logger.info(f"Confusion matrix saved to {cm_path}")
    
    # Save classification report
    report_path = MODELS_METRICS_DIR / "classification_report.txt"
    # Note: classification_report requires string labels, so we'll create a summary
    with open(report_path, 'w') as f:
        f.write("Classification Metrics Summary:\n")
        f.write("=" * 50 + "\n")
        f.write(f"Accuracy:           {metrics['accuracy']:.4f}\n")
        f.write(f"Precision (macro):   {metrics['precision_macro']:.4f}\n")
        f.write(f"Precision (weighted): {metrics['precision_weighted']:.4f}\n")
        f.write(f"Recall (macro):      {metrics['recall_macro']:.4f}\n")
        f.write(f"Recall (weighted):   {metrics['recall_weighted']:.4f}\n")
        f.write(f"F1-Score (macro):   {metrics['f1_macro']:.4f}\n")
        f.write(f"F1-Score (weighted): {metrics['f1_weighted']:.4f}\n")
        f.write("=" * 50 + "\n")
    
    logger.info(f"Classification report saved to {report_path}")


def evaluate_model(model, X_test, y_test, encoder=None):
    """
    Evaluate model and save metrics.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels (encoded)
        encoder: Optional label encoder for class names
        
    Returns:
        dict: Dictionary containing all metrics
    """
    logger.info("Evaluating model on test set...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    labels = None
    if encoder is not None:
        labels = list(range(len(encoder.classes_)))
    
    metrics = calculate_metrics(y_test, y_pred, labels=labels)
    
    # Log metrics
    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Precision (macro): {metrics['precision_macro']:.4f}")
    logger.info(f"Recall (macro): {metrics['recall_macro']:.4f}")
    logger.info(f"F1-Score (macro): {metrics['f1_macro']:.4f}")
    
    # Save metrics
    save_metrics(metrics, encoder=encoder)
    
    return metrics

