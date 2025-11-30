"""
Pydantic models for request/response validation.
"""
from pydantic import BaseModel, Field, field_validator
from typing import Dict, Optional


class PredictionRequest(BaseModel):
    """Request model for prediction endpoint."""
    algoritma: int = Field(..., description="Grade for Data Structures & Algorithms (1-5)", ge=1, le=5)
    pemrograman: int = Field(..., description="Grade for Programming (1-5)", ge=1, le=5)
    basis_data: int = Field(..., description="Grade for Databases (1-5)", ge=1, le=5)
    kecerdasan_buatan: int = Field(..., description="Grade for Artificial Intelligence (1-5)", ge=1, le=5)
    
    @field_validator('algoritma', 'pemrograman', 'basis_data', 'kecerdasan_buatan')
    @classmethod
    def validate_grade(cls, v):
        """Validate that grade is between 1 and 5."""
        if not isinstance(v, int) or v < 1 or v > 5:
            raise ValueError('Grade must be an integer between 1 and 5')
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "algoritma": 4,
                "pemrograman": 5,
                "basis_data": 4,
                "kecerdasan_buatan": 3
            }
        }


class PredictionResponse(BaseModel):
    """Response model for prediction endpoint."""
    kode_area: str = Field(..., description="Research area code (e.g., RPL, AI, DATA, NET)")
    confidence: float = Field(..., description="Prediction confidence score (0-1)", ge=0.0, le=1.0)
    
    class Config:
        json_schema_extra = {
            "example": {
                "kode_area": "RPL",
                "confidence": 0.85
            }
        }


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether the model is loaded and ready")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True
            }
        }


class TrainResponse(BaseModel):
    """Response model for training endpoint."""
    status: str = Field(..., description="Training status")
    message: str = Field(..., description="Status message")
    model_path: str = Field(..., description="Path to saved model")
    metrics: Dict[str, float] = Field(..., description="Training metrics")
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "message": "Model berhasil dilatih ulang",
                "model_path": "models/saved/decision_tree_model.pkl",
                "metrics": {
                    "accuracy": 0.85,
                    "precision_macro": 0.82,
                    "recall_macro": 0.80,
                    "f1_macro": 0.81
                }
            }
        }

