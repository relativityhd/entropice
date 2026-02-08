"""Machine learning components for model training and inference.

This package contains modules for machine learning workflows:

- dataset: Multi-source dataset assembly and feature engineering
- training: Model training with eSPA, XGBoost, Random Forest, KNN
- inference: Batch prediction pipeline for trained classifiers
"""

from . import dataset, inference, randomsearch

__all__ = ["dataset", "inference", "randomsearch"]
