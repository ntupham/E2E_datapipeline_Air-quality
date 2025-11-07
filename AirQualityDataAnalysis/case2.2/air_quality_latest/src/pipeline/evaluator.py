import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, KFold, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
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
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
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
        Perform cross-validation using GroupKFold or KFold.
        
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
        
        # Determine the cross-validation strategy
        strategy = 'GroupKFold' if groups is not None else 'KFold'
        cv = GroupKFold(n_splits=N_SPLITS) if groups is not None else KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

        fold_results = []
        
        # Note: MLflow logging here might be redundant if run_pipeline.py
        # is already managing the main run. Disabling nested=True
        # or removing this logging might be needed if you see errors.
        # For now, we leave it as it was.
        with mlflow.start_run(run_name=f"CV: {strategy}", nested=True):
            # Log CV strategy as a parameter
            mlflow.log_param('cv_strategy', strategy)

            # Perform cross-validation
            for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups)):
                logger.info(f"Processing fold {fold + 1}/{N_SPLITS}...", LogLevel.NORMAL)

                # Split data
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                # Train and predict
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)

                # Calculate metrics
                metrics = self.calculate_metrics(y_val, y_pred)
                fold_results.append(metrics)

                # Log fold metrics
                logger.info(f"  Fold {fold + 1}: RMSE={metrics['rmse']:.3f}, MAE={metrics['mae']:.3f}, R²={metrics['r2']:.3f}")

            # Aggregate results into cv_metrics
            cv_metrics = {}
            for metric in fold_results[0].keys():
                values = [fold[metric] for fold in fold_results]
                
                cv_metrics[f'{metric}_mean'] = np.mean(values)
                cv_metrics[f'{metric}_std'] = np.std(values)

            # Log aggregated metrics to MLflow
            for metric_name, metric_value in cv_metrics.items():
                # We log to MLflow with the 'cv_' prefix to keep it clean in the UI
                mlflow.log_metric(f'cv_{metric_name}', metric_value)

            # Log metadata
            mlflow.log_param('cv_n_splits', N_SPLITS)
            mlflow.log_param('cv_sample_size', len(X))

        # Logging summary
        logger.info(f"Cross-validation completed. Average RMSE: {cv_metrics['rmse_mean']:.3f} ± {cv_metrics['rmse_std']:.3f}")

        return cv_metrics
    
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
            Tuple of (best_model, cv_results_dict)
        """
        logger = get_logger()
        logger.info(f"Optimizing hyperparameters for {model.__class__.__name__}...", LogLevel.NORMAL)
        
        # Set up cross-validation strategy
        cv = GroupKFold(n_splits=N_SPLITS) if groups is not None else KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        
        # Configure GridSearchCV with geographic cross-validation
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring='neg_root_mean_squared_error',
            cv=cv,
            n_jobs=-1,
            verbose=1,
            return_train_score=True # Added for complete results
        )
        # Fit GridSearchCV
        grid_search.fit(X, y, groups=groups)
        
        # Extract results (GridSearchCV returns negative RMSE, convert to positive)
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_score = -grid_search.best_score_  # Convert to positive RMSE
        
        # Log results to MLflow
        with mlflow.start_run(nested=True):
            mlflow.log_params(best_params)
            mlflow.log_metric('best_rmse', best_score)
        
        # Logging
        logger.success(f"Best RMSE: {best_score:.3f}")
        logger.info(f"Best parameters: {best_params}")
        
        # We return the full CV results from the grid search
        return best_model, grid_search.cv_results_