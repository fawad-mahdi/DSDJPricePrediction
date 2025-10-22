"""Script to train the price prediction model."""
import argparse
import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

from src.model import PricePredictionModel
from src.config import MODEL_PATH, VECTORIZERS_PATH, MODEL_DIR

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def calculate_rmsle(y_true, y_pred):
    """Calculate Root Mean Squared Logarithmic Error.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        RMSLE score
    """
    return np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))


def train_model(data_path: str, test_size: float = 0.2, sample_frac: float = 1.0):
    """Train the price prediction model.

    Args:
        data_path: Path to training data (TSV file)
        test_size: Fraction of data to use for testing
        sample_frac: Fraction of data to sample (for faster training)
    """
    logger.info(f"Loading data from {data_path}")

    try:
        # Load data
        df = pd.read_csv(data_path, sep='\t')
        logger.info(f"Loaded {len(df)} rows")

        # Sample data if requested
        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=42).reset_index(drop=True)
            logger.info(f"Sampled {len(df)} rows ({sample_frac*100:.1f}%)")

        # Split data
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
        logger.info(f"Train size: {len(train_df)}, Test size: {len(test_df)}")

        # Train model
        logger.info("Training model...")
        model = PricePredictionModel(alpha=1.0)
        model.fit(train_df)

        # Evaluate on test set
        logger.info("Evaluating model on test set...")
        test_predictions = model.predict(test_df)
        test_actual = test_df['price'].values

        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(test_actual, test_predictions))
        mae = mean_absolute_error(test_actual, test_predictions)
        rmsle = calculate_rmsle(test_actual, test_predictions)

        logger.info(f"Test RMSE: ${rmse:.2f}")
        logger.info(f"Test MAE: ${mae:.2f}")
        logger.info(f"Test RMSLE: {rmsle:.4f}")

        # Save model
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving model to {MODEL_PATH}")
        model.save(str(MODEL_PATH), str(VECTORIZERS_PATH))

        logger.info("Training completed successfully!")

        return model, {
            'rmse': rmse,
            'mae': mae,
            'rmsle': rmsle,
            'train_size': len(train_df),
            'test_size': len(test_df)
        }

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train price prediction model')
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to training data (TSV file)'
    )
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Fraction of data for testing (default: 0.2)'
    )
    parser.add_argument(
        '--sample',
        type=float,
        default=1.0,
        help='Fraction of data to sample for faster training (default: 1.0)'
    )

    args = parser.parse_args()

    # Validate inputs
    if not Path(args.data).exists():
        logger.error(f"Data file not found: {args.data}")
        sys.exit(1)

    if not 0 < args.test_size < 1:
        logger.error("test-size must be between 0 and 1")
        sys.exit(1)

    if not 0 < args.sample <= 1:
        logger.error("sample must be between 0 and 1")
        sys.exit(1)

    # Train model
    train_model(args.data, args.test_size, args.sample)


if __name__ == "__main__":
    main()
