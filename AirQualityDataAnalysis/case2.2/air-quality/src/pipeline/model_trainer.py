"""
Model training module for Air Quality ML Pipeline.

This module handles model training, comparison and evaluation.
Students need to complete the TODO sections.
"""

# src/pipeline/model_trainer.py

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression, Ridge, Lasso

# TODO Import additional models (Workshop 3)
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# TODO Import MLflow (Workshop 4)
# Add the necessary import statement
import mlflow

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import MODEL_TYPES, RANDOM_STATE, TARGET_COL, CITY_COL
from src.pipeline.evaluator import Evaluator
from src.utils.logger import get_logger



class ModelTrainer:
    """
    Model trainer for air quality prediction.
    
    Handles training of different regression models, model comparison,
    and model persistence.
    """
    
    def __init__(self):
        """Initialize the model trainer."""
        self.trained_models = {}
        self.evaluator = Evaluator()
        self.best_model = None
        self.best_model_name = None
    
    def create_model(self, model_type, **params):
        """
        Create a model instance of the specified type.
        
        Args:
            model_type: Type of model ('linear', ...)
            **params: Model-specific parameters
            
        Returns:
            Initialized model instance
        """
        if model_type not in MODEL_TYPES:
            raise ValueError(f"Unknown model type: {model_type}. Available: {MODEL_TYPES}")
        
        # Create model instance based on model_type
        if model_type == 'linear':
            model = LinearRegression(**params)
        # TODO Add XGBoost and LightGBM model creation (Workshop 3)
        elif model_type == 'xgboost':
            if XGBRegressor is None:
                raise ImportError("'xgboost' hasn't been installed.")
            default_params = {
                'objective': 'reg:squarederror',
                'random_state': RANDOM_STATE
            }
            final_params = {**default_params, **params}
            model = XGBRegressor(**final_params)

        elif model_type == 'lightgbm':
            if LGBMRegressor is None:
                raise ImportError("'lightgbm' hasn't been installed.")
            default_params = {
                'objective': 'regression',
                'random_state': RANDOM_STATE,
                'verbose': -1
            }
            final_params = {**default_params, **params}
            model = LGBMRegressor(**final_params)

        else:
            raise ValueError(f"Unknown model type: {model_type}. Available: {MODEL_TYPES}")
        
        return model
    
    def train_single_model(self, X, y, model_type='linear', **model_params):
        """
        Train a single model.
        
        Args:
            X: Feature matrix
            y: Target variable
            model_type: Type of model to train
            **model_params: Model-specific parameters
            
        Returns:
            Trained model instance
        """
        logger = get_logger()
        logger.substep(f"Training {model_type.title()} Model")

        model = self.create_model(model_type, **model_params)

        # TODO Add MLflow parameter logging (Workshop 4)
        # Check if MLflow run is active
        # Log: model_type, n_features, n_samples, and any model_params
        if mlflow.active_run():
            logger.info("MLflow run active. Logging parameters.")
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("n_features", X.shape[1])
            mlflow.log_param("n_samples", X.shape[0])
            # Log final para (including defaults)
            mlflow.log_params(model.get_params())
        
        # TODO Train the model
        try:
            model.fit(X, y)
        except Exception as e:
            logger.error(f"CRITICAL ERROR during training for {model_type}: {e}")
            raise e
        
        # TODO Store trained model
        self.trained_models[model_type] = model
        
        # TODO Calculate training score
        train_score = model.score(X, y)

        # Log training score to MLflow
        if mlflow.active_run():
            mlflow.log_metric("training_r2", train_score)

        # Logging
        with logger.indent():
            logger.model_info(f"Training R² score: {train_score:.4f}")
        
        logger.success(f"{model_type.title()} model training completed")

        return model
    
    
    def predict(self, model, X):
        """
        Make predictions using a trained model.
        
        Args:
            model: Trained model
            X: Feature matrix
            
        Returns:
            Predictions array
        """
        logger = get_logger()
        
        # TODO Make predictions using model
        try:
            predictions = model.predict(X)
        except Exception as e:
            logger.error(f"CRITICAL ERROR during prediction: {e}")
            raise e
        
        # Logging
        logger.success(f"Generated {len(predictions)} predictions")
        
        return predictions