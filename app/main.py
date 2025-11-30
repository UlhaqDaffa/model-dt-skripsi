"""
FastAPI application for Decision Tree API.
Main entry point for the inference service.
"""
import logging
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from src.config import (
    MODELS_SAVED_DIR,
    MODEL_FILENAME,
    FEATURE_COLUMNS
)
from src.preprocessing import load_label_encoder
from src.train import train_model
from app.validation import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    TrainResponse
)
from app.rateLimit import setup_rate_limiting

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables for model and encoder
model = None
encoder = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    # Startup
    global model, encoder
    logger.info("Starting up Decision Tree API...")
    
    try:
        import pickle
        model_path = MODELS_SAVED_DIR / MODEL_FILENAME
        
        if model_path.exists():
            logger.info(f"Loading model from {model_path}")
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            logger.info("Model loaded successfully")
            
            encoder = load_label_encoder()
            logger.info("Label encoder loaded successfully")
        else:
            logger.warning(f"Model not found at {model_path}. Train the model first using: python src/train.py")
            model = None
            encoder = None
    except Exception as e:
        logger.error(f"Error loading model: {e}", exc_info=True)
        model = None
        encoder = None
    
    yield
    
    # Shutdown
    logger.info("Shutting down Decision Tree API...")


# Create FastAPI app
app = FastAPI(
    title="Decision Tree API - Research Topic Recommendation",
    description="API untuk prediksi area riset berdasarkan nilai mata kuliah menggunakan Decision Tree",
    version="1.0.0",
    lifespan=lifespan
)

# Setup CORS for Laravel integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup rate limiting
setup_rate_limiting(app)


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    Returns API status and whether model is loaded.
    """
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None and encoder is not None
    )


@app.post("/api/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Predict research area based on student grades.
    
    Args:
        request: PredictionRequest with grades (1-5 scale)
        
    Returns:
        PredictionResponse with kode_area and confidence
    """
    if model is None or encoder is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please train the model first or check logs."
        )
    
    try:
        # Map API field names to internal column names
        # API uses: algoritma, pemrograman, basis_data, kecerdasan_buatan
        # Internal uses: nilai_algoritma_struktur_data, nilai_pemrograman, nilai_basis_data, nilai_kecerdasan_buatan
        feature_mapping = {
            'algoritma': 'nilai_algoritma_struktur_data',
            'pemrograman': 'nilai_pemrograman',
            'basis_data': 'nilai_basis_data',
            'kecerdasan_buatan': 'nilai_kecerdasan_buatan'
        }
        
        # Create feature array in correct order
        features = np.array([[
            request.algoritma,
            request.pemrograman,
            request.basis_data,
            request.kecerdasan_buatan
        ]])
        
        # Make prediction
        prediction_encoded = model.predict(features)[0]
        prediction_proba = model.predict_proba(features)[0]
        
        # Decode prediction
        prediction = encoder.inverse_transform([prediction_encoded])[0]
        
        # Get confidence (probability of predicted class)
        confidence = float(prediction_proba[prediction_encoded])
        
        logger.info(
            f"Prediction: {prediction} (confidence: {confidence:.4f}) "
            f"for grades: A={request.algoritma}, P={request.pemrograman}, "
            f"DB={request.basis_data}, AI={request.kecerdasan_buatan}"
        )
        
        return PredictionResponse(
            kode_area=prediction,
            confidence=confidence
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/api/train", response_model=TrainResponse, tags=["Training"])
async def train():
    """
    Retrain the model with latest data.
    This endpoint can be used by admin to update the model.
    """
    try:
        logger.info("Training endpoint called - starting model training...")
        
        # Train model
        trained_model, trained_encoder, metrics = train_model()
        
        # Update global variables
        global model, encoder
        model = trained_model
        encoder = trained_encoder
        
        # Prepare response metrics (only key metrics)
        response_metrics = {
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"]
        }
        
        logger.info("Model training completed successfully")
        
        return TrainResponse(
            status="success",
            message="Model berhasil dilatih ulang",
            model_path=str(MODELS_SAVED_DIR / MODEL_FILENAME),
            metrics=response_metrics
        )
    
    except Exception as e:
        logger.error(f"Training error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"}
    )


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8001,
        reload=True
    )

