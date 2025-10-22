"""FastAPI application for price prediction service."""
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd

from api.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)
from src.model import PricePredictionModel
from src.config import MODEL_PATH, VECTORIZERS_PATH, LOG_LEVEL

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model instance
model: PricePredictionModel = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for the FastAPI app."""
    # Startup: Load model
    global model
    try:
        logger.info("Loading model...")
        if MODEL_PATH.exists() and VECTORIZERS_PATH.exists():
            model = PricePredictionModel.load(str(MODEL_PATH), str(VECTORIZERS_PATH))
            logger.info("Model loaded successfully")
        else:
            logger.warning(
                f"Model files not found. Please train the model first. "
                f"Looking for: {MODEL_PATH} and {VECTORIZERS_PATH}"
            )
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        model = None

    yield

    # Shutdown
    logger.info("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Mercari Price Prediction API",
    description="API for predicting product prices based on item details",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Mercari Price Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "batch_predict": "/predict/batch",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    model_loaded = model is not None and model.is_fitted

    response = {
        "status": "healthy" if model_loaded else "model_not_loaded",
        "model_loaded": model_loaded,
    }

    if model_loaded:
        try:
            response["model_info"] = model.get_model_info()
        except Exception as e:
            logger.error(f"Error getting model info: {e}")

    return response


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_price(request: PredictionRequest):
    """Predict price for a single item.

    Args:
        request: Product information

    Returns:
        Predicted price

    Raises:
        HTTPException: If model is not loaded or prediction fails
    """
    if model is None or not model.is_fitted:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please train the model first."
        )

    try:
        # Convert request to dict
        item_data = request.dict()

        # Make prediction
        predicted_price = model.predict(item_data)[0]

        return PredictionResponse(
            predicted_price=round(float(predicted_price), 2),
            confidence_interval=None
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_prices_batch(request: BatchPredictionRequest):
    """Predict prices for multiple items.

    Args:
        request: List of products

    Returns:
        List of predicted prices

    Raises:
        HTTPException: If model is not loaded or prediction fails
    """
    if model is None or not model.is_fitted:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Please train the model first."
        )

    try:
        # Convert requests to DataFrame
        items_data = [item.dict() for item in request.items]
        df = pd.DataFrame(items_data)

        # Make predictions
        predicted_prices = model.predict(df)

        # Create response
        predictions = [
            PredictionResponse(
                predicted_price=round(float(price), 2),
                confidence_interval=None
            )
            for price in predicted_prices
        ]

        return BatchPredictionResponse(predictions=predictions)

    except Exception as e:
        logger.error(f"Batch prediction error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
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
    import uvicorn
    from src.config import API_HOST, API_PORT

    uvicorn.run(
        "api.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
        log_level=LOG_LEVEL.lower()
    )
