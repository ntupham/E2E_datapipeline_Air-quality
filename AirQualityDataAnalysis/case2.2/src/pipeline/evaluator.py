"""
Model evaluation module for Air Quality ML Pipeline.

This module provides core evaluation functionality used by the package.
For detailed evaluation with visualizations, see utils.evaluation_utils.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

# TODO Import GridSearchCV for hyperparameter optimization (Workshop 3)
import sklearn.model_selection as model_selection #for GridSearchCV

# TODO Import MLflow (Workshop 4)
import mlflow

from utils.config import N_SPLITS, RANDOM_STATE
from utils.logger import get_logger, LogLevel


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
    
    # def cross_validate_model(self, model, X, y, groups=None):
    #     """
    #     Perform cross-validation using GroupKFold.
        
    #     This method uses GroupKFold to ensure entire cities are either in training 
    #     OR validation, never both, preventing data leakage.
        
    #     Args:
    #         model: Scikit-learn model to evaluate
    #         X: Feature matrix
    #         y: Target variable
    #         groups: Grouping variable for GroupKFold (e.g., cities)
            
    #     Returns:
    #         Dictionary with cross-validation results
    #     """
    #     logger = get_logger()
    #     logger.info(f"Cross-validating {model.__class__.__name__}...", LogLevel.NORMAL)
        
    #     # TODO Set up GroupKFold cross-validation
    #     # If groups provided, use GroupKFold with N_SPLITS and RANDOM_STATE
    #     if groups is not None:
    #         cv = GroupKFold(n_splits=N_SPLITS)
    #     # Else if no groups provided, use KFold with N_SPLITS, shuffle=True and RANDOM_STATE
    #     else:
    #         from sklearn.model_selection import KFold
    #         cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    #     fold_results = []
    #     # TODO Perform cross-validation enumerating folds
    #         # Split data
    #     for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups)):
    #         # Train model
    #         X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    #         y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    #         model.fit(X_train, y_train)
    #         y_pred = model.predict(X_val)
    #         # Predict
    #         print(f"  Fold {fold + 1}/{N_SPLITS}")
    #         # Calculate metrics and append to fold_results
    #         metrics = self.calculate_metrics(y_val, y_pred)
    #         fold_results.append(metrics)
    #         # Logging
    #         if logger.level >= LogLevel.NORMAL:
    #             print(f"    RMSE={metrics['rmse']:.3f}, MAE={metrics['mae']:.3f}, R²={metrics['r2']:.3f}")
            
        
    #     # Aggregate results
    #     cv_results = {}
        
    #     # Enumerate metrics and calculate mean/std across folds
    #     for metric in fold_results[0].keys():
    #         values = [fold[metric] for fold in fold_results]
    #         cv_results[f'{metric}_mean'] = np.mean(values)
    #         cv_results[f'{metric}_std'] = np.std(values)
            
    #         # TODO Add MLflow cross-validation metrics logging (Workshop 4)       
    #         # Log cross-validation results (metrics only - must be numeric)
    #         # This is done inside the loop, once per metric
    #         mlflow.log_metric(f'cv_{metric}_mean', cv_results[f'{metric}_mean'])
    #         mlflow.log_metric(f'cv_{metric}_std', cv_results[f'{metric}_std'])
        
    #     # Log CV parameters ONCE after the metric loop is complete
        
    #     # Determine the strategy string
    #     strategy = 'GroupKFold' if groups is not None else 'KFold'
        
    #     # Log parameters (strings allowed)
    #     mlflow.log_param('cv_n_splits', N_SPLITS)
    #     mlflow.log_param('cv_strategy', strategy) 
        
    #     # Logging
    #     if logger.level >= LogLevel.NORMAL:
    #         print(f"  Average: RMSE={cv_results['rmse_mean']:.3f}±{cv_results['rmse_std']:.3f}")
        
    #     return cv_results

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
        
        # Determine the cross-validation strategy and strategy string
        strategy = 'GroupKFold' if groups is not None else 'KFold'
        
        # TODO Set up GroupKFold cross-validation
        from sklearn.model_selection import GroupKFold, KFold # Ensure imports are available
        
        if groups is not None:
            cv = GroupKFold(n_splits=N_SPLITS)
        else:
            cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

        fold_results = []
        
        # --- START: Core CV Logic (Always runs) ---
        # TODO Perform cross-validation enumerating folds
        # Split data
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups)):
            # Train model
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            # Predict
            print(f"  Fold {fold + 1}/{N_SPLITS}")
            # Calculate metrics and append to fold_results
            metrics = self.calculate_metrics(y_val, y_pred)
            fold_results.append(metrics)
            # Logging
            if logger.level >= LogLevel.NORMAL:
                print(f"    RMSE={metrics['rmse']:.3f}, MAE={metrics['mae']:.3f}, R²={metrics['r2']:.3f}")
        
        
        # Aggregate results
        cv_results = {}
        
        # Enumerate metrics and calculate mean/std across folds
        for metric in fold_results[0].keys():
            values = [fold[metric] for fold in fold_results]
            cv_results[f'{metric}_mean'] = np.mean(values)
            cv_results[f'{metric}_std'] = np.std(values)
        # --- END: Core CV Logic ---


        # --- START: Conditional MLflow Logic ---
        # Only log to MLflow if a parent run is active
        if mlflow.active_run():
            with mlflow.start_run(run_name=f"CV: {strategy}", nested=True) as run:
                
                # TODO Add MLflow cross-validation metrics logging (Workshop 4)       
                # Log the aggregated cross-validation results
                for metric in fold_results[0].keys():
                    mlflow.log_metric(f'cv_{metric}_mean', cv_results[f'{metric}_mean'])
                    mlflow.log_metric(f'cv_{metric}_std', cv_results[f'{metric}_std'])
                
                # Log CV parameters ONCE within this nested run
                mlflow.log_param('cv_n_splits', N_SPLITS)
                mlflow.log_param('cv_strategy', strategy) 
        # --- END: Conditional MLflow Logic ---

        # Logging (outside the nested run block)
        if logger.level >= LogLevel.NORMAL:
            print(f"  Average: RMSE={cv_results['rmse_mean']:.3f}±{cv_results['rmse_std']:.3f}")
    
        return cv_results
    
    
    def hyperparameter_optimization(self, model, param_grid, X, y, groups=None):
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
            cv = GroupKFold(n_splits=N_SPLITS)
        else:
            from sklearn.model_selection import KFold
            cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        
        # Configure GridSearchCV with geographic cross-validation
        from sklearn.model_selection import GridSearchCV
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring='neg_root_mean_squared_error',
            cv=GroupKFold(n_splits=4), # updated according to tutorial guide
            n_jobs=-1,
            verbose=1
        )
        # Fit GridSearchCV
        grid_search.fit(X, y, groups=groups)
        
        # Extract results (GridSearchCV returns negative RMSE, convert to positive)
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_score = -grid_search.best_score_ #for getting positive RMSE
        
        # Logging
        logger.success(f"Best RMSE: {best_score:.3f}")
        if logger.level >= LogLevel.NORMAL:
            print(f"  Best parameters: {best_params}")
        
        return best_model, best_params, best_score

