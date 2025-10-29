"""
Model evaluation module for Air Quality ML Pipeline.

This module provides core evaluation functionality used by the package.
For detailed evaluation with visualizations, see utils.evaluation_utils.
"""

# src/pipeline/evaluator.py

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.base import clone

# TODO Import GridSearchCV for hyperparameter optimization (Workshop 3)
from sklearn.model_selection import GridSearchCV

# TODO Import MLflow (Workshop 4)
import mlflow

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import N_SPLITS, RANDOM_STATE
from src.utils.logger import get_logger, LogLevel


class Evaluator:
    """
    Core evaluator for air quality prediction models.
    
    This class handles basic model evaluation including cross-validation
    and metrics calculation used by the package components.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        pass
    
    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate comprehensive regression metrics.
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            
        Returns:
            Dictionary with calculated metrics
        """
        # TODO Calculate comprehensive regression metrics
        rmse = root_mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Create metrics dictionary
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        
        return metrics
    
    def cross_validate_model(self, model, X, y, groups=None):
        """
        Perform cross-validation using GroupKFold.
        
        This method uses GroupKFold to ensure entire cities are either in training 
        OR validation, never both, preventing data leakage.
        
        Args:
            model: Scikit-learn model to evaluate
            X: Feature matrix
            y: Target variable
            groups: Grouping variable for GroupKFold (e.g., cities)
            
        Returns:
            Dictionary with cross-validation results
        """
        logger = get_logger()
        logger.info(f"Cross-validating {model.__class__.__name__}...", LogLevel.NORMAL)
        
        # TODO Set up GroupKFold cross-validation
        # If groups provided, use GroupKFold with N_SPLITS and RANDOM_STATE
        # Else if no groups provided, use KFold with N_SPLITS, shuffle=True and RANDOM_STATE
        if groups is not None:
            logger.info(f"Using GroupKFold with N_SPLITS={N_SPLITS}", LogLevel.NORMAL)
            cv = GroupKFold(n_splits=N_SPLITS)
            cv_strategy_name = "GroupKFold"
            folds = cv.split(X, y, groups=groups)
        else:
            logger.warning(f"No 'groups' provided. Falling back to standard KFold.")
            cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
            cv_strategy_name = "KFold"
            folds = cv.split(X, y)
        
        fold_results = []

        # TODO Perform cross-validation enumerating folds
        for fold_num, (train_idx, val_idx) in enumerate(folds, 1):
            # Split data
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

            # Train model
            fold_model = clone(model)
            fold_model.fit(X_train, y_train)

            # Predict
            y_pred = fold_model.predict(X_val)
            
            # Calculate metrics and append to fold_results
            metrics = self.calculate_metrics(y_val, y_pred)
            fold_results.append(metrics)
            
            # Logging
            with logger.indent():
                logger.info(f"Fold {fold_num}/{N_SPLITS}: RMSE={metrics['rmse']:.3f}")
        
        # Aggregate results
        cv_results = {}
        # Enumerate metrics and calculate mean/std across folds
        for metric in fold_results[0].keys():
            values = [fold[metric] for fold in fold_results]
            cv_results[f'{metric}_mean'] = np.mean(values)
            cv_results[f'{metric}_std'] = np.std(values)
        
        # TODO Add MLflow cross-validation metrics logging (Workshop 4)
        # Log numeric metrics and string parameters separately  
        if mlflow.active_run():   
            logger.info("Logging cross-validation results to MLflow.")  
            # Log cross-validation results (metrics only - must be numeric)
            # Create a new dictionary with the 'cv_' prefix for metrics
            cv_metrics_to_log = {f"cv_{key}": value for key, value in cv_results.items()}

            # Add additional CV metadata (metrics only - must be numeric)
            cv_metrics_to_log["cv_n_splits_used"] = N_SPLITS
            cv_metrics_to_log["cv_n_samples"] = X.shape[0]

            # Log all numeric metrics at once
            mlflow.log_metrics(cv_metrics_to_log)
            
            # Log strategy as parameter (strings allowed in parameters)
            mlflow.log_param("cv_strategy", cv_strategy_name)

        # Logging
        if logger.level >= LogLevel.NORMAL:
            print(f"  Average: RMSE={cv_results['rmse_mean']:.3f}±{cv_results['rmse_std']:.3f}")
        
        return cv_results
    
    
    def hyperparameter_optimization_cv(self, model, param_grid, X, y, groups=None):
        """
        Perform hyperparameter optimization using GridSearchCV with geographic cross-validation.
        
        This method combines GridSearchCV with GroupKFold to ensure that entire cities
        are either in training OR validation during hyperparameter search, preventing data leakage.
        
        Args:
            model: Scikit-learn model to optimize
            param_grid: Dictionary of hyperparameters to search
            X: Feature matrix
            y: Target variable
            groups: Grouping variable for GroupKFold (e.g., cities)
            
        Returns:
            Tuple of (best_model, best_params, best_score)
        """
        logger = get_logger()
        logger.info(f"Optimizing hyperparameters for {model.__class__.__name__}...", LogLevel.NORMAL)
        
        # TODO Add hyperparameter optimization with geographic cross-validation (Workshop 3)
        # Set up cross-validation strategy
        if groups is not None:
            logger.info(f"Using GroupKFold with N_SPLITS={N_SPLITS}", LogLevel.NORMAL)
            cv_strategy = GroupKFold(n_splits=N_SPLITS)
        else:
            logger.warning(f"No 'groups' provided. Using standard KFold with N_SPLITS={N_SPLITS}.")
            cv_strategy = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        
        # Configure GridSearchCV with geographic cross-validation
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring='neg_root_mean_squared_error',
            cv=cv_strategy,
            n_jobs=-1,
            verbose=1
            # verbose=2
            # verbose=1: just want to know the overall progress and estimated time
            # verbose=2: want to see the results of each fold to assess the stability of the parameters
            # verbose=3: want to see exactly which parameters are being tested along with their immediate results.
        )
        
        # Fit GridSearchCV
        logger.info("Fitting GridSearchCV...")
        try:
            # (Logic fit thông minh từ Input 2)
            grid_search.fit(X, y, groups=groups)
        except Exception as e:
            logger.error(f"Error during GridSearchCV fitting: {e}")
            raise e
        
        # Extract results (GridSearchCV returns negative RMSE, convert to positive)
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_neg_rmse = grid_search.best_score_
        best_score = -best_neg_rmse
        
        # Logging
        logger.success(f"Best RMSE: {best_score:.3f}")
        if logger.level >= LogLevel.NORMAL:
            print(f"  Best parameters: {best_params}")
        
        return best_model, best_params, best_score