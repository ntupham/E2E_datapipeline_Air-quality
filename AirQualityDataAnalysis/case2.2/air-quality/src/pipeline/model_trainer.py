# src/pipeline/model_trainer.py

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.pipeline.evaluator import Evaluator

from src.utils.config import (
    TARGET_COL, 
    MODEL_TYPES,            # <- MODEL_TYPES
    DEFAULT_PARAM_GRIDS,    # <- DEFAULT_PARAM_GRIDS
    RANDOM_STATE            # <- RANDOM_STATE
)

class ModelTrainer:
    """
    Handle the initialization, training, and prediction of the model.
    
    This class is responsible for:
    - Creating instances of the model.
    - Training the model on prepared data.
    - Storing trained models and related evaluators.
    """

    def __init__(self):
        """Initialize ModelTrainer."""
        print("Initializing ModelTrainer: ")
        self.trained_models = {}    # Dict to store trained models
        self.evaluators = {}        # Dict to store evaluator

    def create_model(self, model_type):
        """
        Factory method to create a model instance based on the type.
        """
        print(f"Creating model instance for: {model_type}")

        # Logic has been updated to match the config
        
        # DEFAULT_PARAM_GRIDS is used for *tuning*
        # This create_model function only creates *default* models.
        
        if model_type == 'linear':
            return LinearRegression()
        
        elif model_type == 'xgboost':
            if XGBRegressor is None:
                raise ImportError("'xgboost' hasn't been installed.")
            return XGBRegressor(random_state=RANDOM_STATE)
        
        elif model_type == 'lightgbm':
            if LGBMRegressor is None:
                raise ImportError("'lightgbm' hasn't been installed.")
            # Add verbose=-1 to disable LightGBM's default messages
            return LGBMRegressor(random_state=RANDOM_STATE, verbose=-1)
        
        else:
            raise ValueError(f"Model type not specified in config: {model_type}")

    def train_single_model(self, model, X_train, y_train):
        """
        Train a single model on the provided data.
        """
        
        model_name = type(model).__name__
        print(f"Starting training for: {model_name}")

        try:
            model.fit(X_train, y_train)
            print(f"Training COMPLETED for: {model_name}")
        except Exception as e:
            print(f"CRITICAL ERROR during training for {model_name}: {e}")
            raise e

        return model

    def predict(self, model, X_test):
        """
        Make predictions using a trained model.
        """
        print(f"Generating predictions with {type(model).__name__}")
        try:
            predictions = model.predict(X_test)
            return predictions
        except Exception as e:
            print(f"CRITICAL ERROR during prediction: {e}")
            raise e