"""Machine learning model for price prediction."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import pickle
from typing import Union, List
import logging

from src.preprocessing import preprocess_data
from src.feature_engineering import FeatureExtractor

logger = logging.getLogger(__name__)


class PricePredictionModel:
    """Price prediction model wrapper."""

    def __init__(self, alpha: float = 1.0):
        """Initialize the model.

        Args:
            alpha: Regularization strength for Ridge regression
        """
        self.model = Ridge(alpha=alpha, solver='auto')
        self.feature_extractor = FeatureExtractor()
        self.is_fitted = False

    def fit(self, data: pd.DataFrame) -> 'PricePredictionModel':
        """Train the model.

        Args:
            data: Raw training DataFrame with 'price' column

        Returns:
            Self
        """
        logger.info("Preprocessing training data...")
        processed_data = preprocess_data(data, is_training=True)

        logger.info("Extracting features...")
        X = self.feature_extractor.fit_transform(processed_data)

        # Apply log transformation to target
        y = np.log1p(processed_data['price'].values)

        logger.info(f"Training model on {X.shape[0]} samples with {X.shape[1]} features...")
        self.model.fit(X, y)
        self.is_fitted = True

        logger.info("Training completed successfully")
        return self

    def predict(self, data: Union[pd.DataFrame, dict]) -> np.ndarray:
        """Predict prices for new data.

        Args:
            data: DataFrame or dict with product information

        Returns:
            Array of predicted prices
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Convert dict to DataFrame if needed
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        logger.info("Preprocessing input data...")
        processed_data = preprocess_data(data, is_training=False)

        logger.info("Extracting features...")
        X = self.feature_extractor.transform(processed_data)

        logger.info("Making predictions...")
        # Predict log prices and convert back
        log_predictions = self.model.predict(X)
        predictions = np.expm1(log_predictions)

        # Ensure non-negative predictions
        predictions = np.maximum(predictions, 0)

        return predictions

    def save(self, model_path: str, vectorizers_path: str) -> None:
        """Save model and vectorizers to disk.

        Args:
            model_path: Path to save the model
            vectorizers_path: Path to save the vectorizers
        """
        logger.info(f"Saving model to {model_path}")
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        logger.info(f"Saving feature extractor to {vectorizers_path}")
        self.feature_extractor.save(vectorizers_path)

    @staticmethod
    def load(model_path: str, vectorizers_path: str) -> 'PricePredictionModel':
        """Load model and vectorizers from disk.

        Args:
            model_path: Path to the saved model
            vectorizers_path: Path to the saved vectorizers

        Returns:
            PricePredictionModel instance
        """
        logger.info(f"Loading model from {model_path}")
        instance = PricePredictionModel()

        with open(model_path, 'rb') as f:
            instance.model = pickle.load(f)

        logger.info(f"Loading feature extractor from {vectorizers_path}")
        instance.feature_extractor = FeatureExtractor.load(vectorizers_path)
        instance.is_fitted = True

        return instance

    def get_model_info(self) -> dict:
        """Get model information.

        Returns:
            Dictionary with model metadata
        """
        return {
            "model_type": "Ridge Regression",
            "alpha": self.model.alpha,
            "is_fitted": self.is_fitted,
            "features_count": self.model.coef_.shape[0] if self.is_fitted else 0
        }
