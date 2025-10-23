# src/pipeline/evaluator.py

import logging
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, GroupKFold, GridSearchCV
from sklearn.base import clone # Very important for cloning the model in cross-val

# Import config
try:
    # N_SPLITS and RANDOM_STATE are defined in your config file
    from src.utils.config import N_SPLITS, RANDOM_STATE 
except ImportError:
    # Fallback values if config is missing
    N_SPLITS = 5
    RANDOM_STATE = 42

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class Evaluator:
    """
    Handles model evaluation, metric calculation, and cross-validation.
    """

    def __init__(self):
        """Initialize the Evaluator."""
        # As described, no specific attributes needed
        pass

    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate regression metrics for model evaluation.
        
        Compute standard regression performance metrics to assess model 
        quality and prediction accuracy.
        
        Parameters
        ----------
        y_true : pandas.Series or numpy.ndarray
            True target values
        y_pred : pandas.Series or numpy.ndarray
            Predicted target values
        
        Returns
        -------
        dict
            Dictionary containing RMSE, MSE, MAE, and R² metrics
        """
        logging.info("Calculating metrics...")
        
        # Calculate metrics
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        metrics = {
            "rmse": rmse,
            "mse": mse,
            "mae": mae,
            "r2": r2
        }
        
        logging.info(f"Metrics calculated: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")
        return metrics

    def cross_validate_model(self, model, X, y, groups=None):
        """
        Perform cross-validation using GroupKFold.
        
        This method uses GroupKFold to ensure entire cities are either in training 
        OR validation, never both, preventing data leakage.
        
        Parameters
        ----------
        model : sklearn estimator
            Scikit-learn model to evaluate
        X : pandas.DataFrame or numpy.ndarray
            Feature matrix
        y : pandas.Series or numpy.ndarray
            Target variable
        groups : pandas.Series or numpy.ndarray, optional
            Grouping variable for GroupKFold (e.g., 'city')
        
        Returns
        -------
        dict
            Dictionary containing cross-validation results with mean and std metrics:
            - rmse_mean, rmse_std: Root Mean Square Error statistics
            - mae_mean, mae_std: Mean Absolute Error statistics  
            - r2_mean, r2_std: R-squared statistics
        """
        
        # 1. Initialize lists to store scores for each fold
        fold_rmses = []
        fold_maes = []
        fold_r2s = []

        # 2. Select KFold method (GroupKFold or standard KFold)
        if groups is not None:
            logging.info(f"Starting GroupKFold cross-validation with N_SPLITS={N_SPLITS} based on groups.")
            cv = GroupKFold(n_splits=N_SPLITS)
            # Get the indices for the folds
            folds = cv.split(X, y, groups=groups)
        else:
            logging.warning(f"No 'groups' provided. Falling back to standard KFold with N_SPLITS={N_SPLITS}.")
            cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
            folds = cv.split(X, y)

        # 3. Iterate over each fold
        # Need to convert to list to get len() for logging
        fold_list = list(folds) 
        n_folds = len(fold_list)

        for fold_num, (train_idx, val_idx) in enumerate(fold_list):
            logging.info(f"--- Starting Fold {fold_num + 1}/{n_folds} ---")
            
            # 4. Split data using .iloc (works for both pandas DF and Series)
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

            # 5. Clone the model to ensure a fresh train
            fold_model = clone(model)

            # 6. Train and predict
            fold_model.fit(X_train, y_train)
            y_pred = fold_model.predict(X_val)

            # 7. Calculate and store metrics
            # Call the helper function we created
            metrics = self.calculate_metrics(y_val, y_pred)
            
            fold_rmses.append(metrics['rmse'])
            fold_maes.append(metrics['mae'])
            fold_r2s.append(metrics['r2'])

        # 8. Calculate mean and standard deviation of results
        logging.info("Cross-validation finished. Calculating aggregate results.")
        
        results = {
            "rmse_mean": np.mean(fold_rmses),
            "rmse_std": np.std(fold_rmses),
            "mae_mean": np.mean(fold_maes),
            "mae_std": np.std(fold_maes),
            "r2_mean": np.mean(fold_r2s),
            "r2_std": np.std(fold_r2s),
        }

        logging.info(f"Cross-validation mean results: RMSE={results['rmse_mean']:.4f}, MAE={results['mae_mean']:.4f}, R2={results['r2_mean']:.4f}")
        
        return results
    
    # Phase 3.3. Hyperparameter Opt CV
    def hyperparameter_optimization_cv(self, model, param_grid, X, y, groups=None):
        """
        Perform hyperparameter optimization using GridSearchCV with geographic cross-validation.

        This method combines GridSearchCV with GroupKFold to ensure that entire cities
        are either in training OR validation during hyperparameter search, preventing data leakage.

        Parameters
        ----------
        model : sklearn estimator
            Scikit-learn model to optimize
        param_grid : dict
            Dictionary of hyperparameters to search over
        X : pandas.DataFrame
            Feature matrix
        y : pandas.Series
            Target variable
        groups : pandas.Series, optional
            Grouping variable for GroupKFold (e.g., cities)

        Returns
        -------
        tuple
            Tuple containing:
            - best_model : sklearn estimator
                Best model found during search
            - best_params : dict
                Best hyperparameters found
            - best_score : float
                Best positive RMSE score achieved

        Notes
        -----
        Uses 'neg_root_mean_squared_error' scoring which returns negative RMSE values.
        The method converts these back to positive values for interpretability.
        """
        model_name = type(model).__name__
        logging.info(f"Starting hyperparameter optimization for {model_name}...")
        logging.info(f"Parameter grid: {param_grid}")

        # 1. Select Cross-Validation Strategy based on groups
        if groups is not None:
            logging.info(f"Using GroupKFold with N_SPLITS={N_SPLITS} based on groups.")
            cv_strategy = GroupKFold(n_splits=N_SPLITS)
            # Note: groups argument for fit is needed when cv is GroupKFold instance
            fit_params = {'groups': groups}
        else:
            logging.warning(f"No 'groups' provided. Using standard KFold with N_SPLITS={N_SPLITS}.")
            cv_strategy = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
            fit_params = {} # No extra fit params needed for KFold

        # 2. Configure GridSearchCV
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring='neg_root_mean_squared_error', # Optimize for RMSE (negative)
            cv=cv_strategy, # Use the selected KFold strategy
            n_jobs=-1,      # Use all available CPU cores
            verbose=1       # Set verbosity (adjust as needed, e.g., 2 for more detail)
        )

        # 3. Fit GridSearchCV
        logging.info("Fitting GridSearchCV...")
        try:
            # Pass groups to fit method ONLY if using GroupKFold
            # GridSearchCV handles passing groups correctly if cv is an iterator or instance
            grid_search.fit(X, y, groups=groups)
        except Exception as e:
            logging.error(f"Error during GridSearchCV fitting: {e}")
            raise e

        # 4. Extract Results
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_neg_rmse = grid_search.best_score_ # Score is negative RMSE

        # 5. Convert score to positive RMSE
        best_score = -best_neg_rmse

        logging.info("Hyperparameter optimization complete.")
        logging.info(f"Best Parameters found: {best_params}")
        logging.info(f"Best RMSE score: {best_score:.4f}")

        # 6. Return results
        return best_model, best_params, best_score