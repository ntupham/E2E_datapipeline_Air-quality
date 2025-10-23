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

    def create_model(self, model_type, **params):
        """
        Create a model instance of the specified type.

        Factory method that instantiates different types of regression models
        with appropriate default configurations and custom parameters.

        Parameters
        ----------
        model_type : str
            Type of model ('linear', 'xgboost', 'lightgbm')
        **params : dict
            Model-specific parameters to override defaults

        Returns
        -------
        sklearn-compatible estimator
            Initialized model instance ready for training

        Raises
        ------
        ValueError
            If model_type is not supported
        ImportError
            If required libraries are not installed
        """
        print(f"Creating model instance for: {model_type} with params: {params}")

        if model_type == 'linear':
            # Pass any extra params directly to the constructor
            return LinearRegression(**params)

        elif model_type == 'xgboost':
            if XGBRegressor is None:
                raise ImportError("'xgboost' hasn't been installed.")
            # Define defaults as per the Tip
            default_params = {
                'objective': 'reg:squarederror',
                'random_state': RANDOM_STATE
            }
            # Update defaults with any provided params
            final_params = {**default_params, **params}
            print(f"  Final XGBoost params: {final_params}") # Optional: log final params
            return XGBRegressor(**final_params)

        elif model_type == 'lightgbm':
            if LGBMRegressor is None:
                raise ImportError("'lightgbm' hasn't been installed.")
            # Define defaults as per the Tip
            default_params = {
                'objective': 'regression',
                'random_state': RANDOM_STATE,
                'verbose': -1
            }
            # Update defaults with any provided params
            final_params = {**default_params, **params}
            print(f"  Final LightGBM params: {final_params}") # Optional: log final params
            return LGBMRegressor(**final_params)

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