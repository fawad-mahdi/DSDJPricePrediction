"""Feature engineering for price prediction."""
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import LabelBinarizer
from typing import Dict, Any
import pickle

from src.config import TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE, CV_MIN_DF


class FeatureExtractor:
    """Extract features from preprocessed data."""

    def __init__(self):
        """Initialize feature extractors."""
        self.cv_name = CountVectorizer(min_df=CV_MIN_DF)
        self.cv_category_main = CountVectorizer(min_df=CV_MIN_DF)
        self.cv_category_sub1 = CountVectorizer(min_df=CV_MIN_DF)
        self.cv_category_sub2 = CountVectorizer(min_df=CV_MIN_DF)
        self.lb_brand = LabelBinarizer(sparse_output=True)
        self.tv_description = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            ngram_range=TFIDF_NGRAM_RANGE,
            stop_words='english'
        )
        self.is_fitted = False

    def fit(self, data: pd.DataFrame) -> 'FeatureExtractor':
        """Fit all vectorizers on training data.

        Args:
            data: Preprocessed training DataFrame

        Returns:
            Self
        """
        self.cv_name.fit(data['name'])
        self.cv_category_main.fit(data['category_main'])
        self.cv_category_sub1.fit(data['category_sub1'])
        self.cv_category_sub2.fit(data['category_sub2'])
        self.lb_brand.fit(data['brand_name'])
        self.tv_description.fit(data['item_description'])
        self.is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> csr_matrix:
        """Transform data into feature matrix.

        Args:
            data: Preprocessed DataFrame

        Returns:
            Sparse feature matrix
        """
        if not self.is_fitted:
            raise ValueError("FeatureExtractor must be fitted before transform")

        # Transform text features
        X_name = self.cv_name.transform(data['name'])
        X_category_main = self.cv_category_main.transform(data['category_main'])
        X_category_sub1 = self.cv_category_sub1.transform(data['category_sub1'])
        X_category_sub2 = self.cv_category_sub2.transform(data['category_sub2'])
        X_brand = self.lb_brand.transform(data['brand_name'])
        X_description = self.tv_description.transform(data['item_description'])

        # Transform numeric features
        X_dummies = csr_matrix(
            pd.get_dummies(
                data[['item_condition_id', 'shipping']],
                sparse=True
            ).values
        )

        # Combine all features
        sparse_merge = hstack((
            X_dummies,
            X_description,
            X_brand,
            X_name,
            X_category_main,
            X_category_sub1,
            X_category_sub2
        )).tocsr()

        return sparse_merge

    def fit_transform(self, data: pd.DataFrame) -> csr_matrix:
        """Fit and transform in one step.

        Args:
            data: Preprocessed training DataFrame

        Returns:
            Sparse feature matrix
        """
        self.fit(data)
        return self.transform(data)

    def save(self, filepath: str) -> None:
        """Save feature extractor to disk.

        Args:
            filepath: Path to save the pickle file
        """
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath: str) -> 'FeatureExtractor':
        """Load feature extractor from disk.

        Args:
            filepath: Path to the pickle file

        Returns:
            FeatureExtractor instance
        """
        with open(filepath, 'rb') as f:
            return pickle.load(f)
