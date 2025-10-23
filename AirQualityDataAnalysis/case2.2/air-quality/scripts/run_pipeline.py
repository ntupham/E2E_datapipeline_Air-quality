# scripts/run_pipeline.py

import argparse
import logging
import sys
import os
import pandas as pd

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.pipeline.data_processor import DataProcessor
from src.pipeline.feature_engineer import FeatureEngineer
from src.pipeline.model_trainer import ModelTrainer
from src.pipeline.evaluator import Evaluator
from src.utils.config import (
    TRAIN_FILE, TEST_FILE, 
    ID_COL, TARGET_COL, DATE_COL, CITY_COL, COUNTRY_COL, LATITUDE_COL, LONGITUDE_COL,
    MISSING_THRESHOLD,
    N_SPLITS,
    TEMPORAL_FEATURES,
    N_FEATURES_SELECTKBEST,
    N_FEATURES_RFE,
    MODEL_TYPES,
    DEFAULT_PARAM_GRIDS,
    RANDOM_STATE
)

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main(args):
    """Main function of pipeline"""
    
    # Handle log level
    if args.log_level == "verbose":
        logger.setLevel(logging.INFO)
    else:
        log_level_upper = args.log_level.upper()
        if hasattr(logging, log_level_upper):
            logger.setLevel(getattr(logging, log_level_upper))
        else:
            logger.warning(f"Invalid log level: {args.log_level}. Defaulting to INFO.")
            logger.setLevel(logging.INFO)

    logger.info(f"Starting pipeline with arguments: {args}")

    # --- STEP 1: Data Loading and Preprocessing ---
    logger.info("Starting Step 1: Data Loading and Preprocessing")
    
    data_processor = DataProcessor()
    raw_train_df, raw_test_df = data_processor.load_data()
    train_df_processed, test_df_processed = data_processor.handle_missing_values(raw_train_df, raw_test_df)
    train_df_processed, test_df_processed = data_processor.drop_high_missing_columns(train_df_processed, test_df_processed)
    
    logger.info(f"Data processing complete. Train shape: {train_df_processed.shape}, Test shape: {test_df_processed.shape}")
    logger.info("===== Step 1 Complete =====")


    # --- STEP 2: Feature Engineering ---
    logger.info("Starting Step 2: Feature Engineering")
    
    feature_engineer = FeatureEngineer()
    # Extract temporal features
    train_df_processed = feature_engineer.extract_temporal_features(train_df_processed, date_col=DATE_COL)
    test_df_processed = feature_engineer.extract_temporal_features(test_df_processed, date_col=DATE_COL)
    # Extract geographic features
    train_df_processed = feature_engineer.extract_geographic_features(train_df_processed)
    test_df_processed = feature_engineer.extract_geographic_features(test_df_processed)
    # Encode categorical features
    train_df_processed, test_df_processed, feature_cols_all = feature_engineer.encode_categorical_features(
        train_df_processed, test_df_processed
    )
    # `feature_cols_all` is the list of ALL features (will be used for Step 4)
    
    logger.info(f"Feature engineering complete. Total features: {len(feature_cols_all)}")
    logger.info("===== Step 2 Complete =====")


    # --- STEP 3: Feature Selection ---
    logger.info("Starting Step 3: Feature Selection")
    
    logger.info(f"Running feature selection... (Targeting {args.n_features} features)")
    # Prepre for X and y
    y_train_full = train_df_processed[TARGET_COL]
    X_train_full = train_df_processed[feature_cols_all]

    # Get X_test WITH ALL FEATURES
    X_test_full = test_df_processed[feature_cols_all]

    logger.info("Imputing remaining NaNs in numerical features with 0.")

    # Fillna = 0 for both train and test to ensure RFE and predict works well
    X_train_full = X_train_full.fillna(0)
    X_test_full = X_test_full.fillna(0)
    
    # dropna for y_train
    valid_indices = y_train_full.dropna().index
    X_train_clean = X_train_full.loc[valid_indices]
    y_train_clean = y_train_full.loc[valid_indices]
    
    logger.info(f"Training/Selection data shape after dropping NaNs: {X_train_clean.shape}")
    
    # Select features for (RFE)
    X_train_selected, selected_features, _ = feature_engineer.select_features_rfe(
        X_train_clean, y_train_clean, n_features=args.n_features
    )
    
    # Get X_test with only the selected features
    X_test_selected = X_test_full[selected_features]
    
    logger.info(f"Feature selection complete. Selected {len(selected_features)} features.")
    logger.info("===== Step 3 Complete =====")


    # --- STEP 4: CROSS-VALIDATION / OPTIMIZATION ---
    # MODIFIED: This step now handles both standard CV and optimization

    logger.info("Starting Step 4: Model Evaluation/Optimization")

    model_trainer_eval = ModelTrainer()
    evaluator_eval = Evaluator()

    logger.info(f"Creating base model instance for '{args.model}'.")
    base_model_instance = model_trainer_eval.create_model(args.model)

    # Prepare data (same as before: use data from Step 2, handle NaNs)
    logger.info("Preparing data for evaluation/optimization (using all engineered features)...")
    X_cv_opt = X_train_clean # Data cleaned in Step 3
    y_cv_opt = y_train_clean # Data cleaned in Step 3
    groups_cv_opt = train_df_processed.loc[valid_indices, CITY_COL]

    best_params_from_tune = {} # Store best params if tuning is done

    # --- Conditional Logic Starts Here ---
    if args.optimize:
        logger.info(f"Hyperparameter optimization requested for model '{args.model}'.")

        # Retrieve parameter grid from config
        param_grid = DEFAULT_PARAM_GRIDS.get(args.model, {}) 

        if param_grid:
            logger.info(f"Using parameter grid: {param_grid}")

            # Run hyperparameter optimization using the Evaluator method
            try:
                best_model, best_params, best_score = evaluator_eval.hyperparameter_optimization_cv(
                    model=base_model_instance,
                    param_grid=param_grid,
                    X=X_cv_opt,
                    y=y_cv_opt,
                    groups=groups_cv_opt
                ) #

                logger.info("--- Hyperparameter Optimization Results ---")
                logger.info(f"Best Model Type: {type(best_model).__name__}")
                logger.info(f"Best Parameters: {best_params}")
                logger.info(f"Best Cross-Validated RMSE: {best_score:.4f}")

                best_params_from_tune = best_params # Save for Step 5

            except Exception as e:
                logger.error(f"Hyperparameter optimization failed: {e}. Falling back to standard cross-validation.", exc_info=True)
                # Fallback logic: Run standard CV if optimization fails
                cv_results = evaluator_eval.cross_validate_model(
                    model=base_model_instance,
                    X=X_cv_opt,
                    y=y_cv_opt,
                    groups=groups_cv_opt
                ) #
                logger.warning("--- Standard Cross-Validation Results (Fallback) ---")
                logger.info(f"Model: {type(base_model_instance).__name__}")
                logger.info(f"Mean RMSE: {cv_results['rmse_mean']:.4f} (Std: {cv_results['rmse_std']:.4f})")

        else:
            # No parameter grid found in config
            logger.warning(f"No parameter grid found for model '{args.model}' in config. Skipping optimization.")
            logger.warning("Performing standard cross-validation instead.")
            cv_results = evaluator_eval.cross_validate_model(
                model=base_model_instance,
                X=X_cv_opt,
                y=y_cv_opt,
                groups=groups_cv_opt
            ) #
            logger.info("--- Standard Cross-Validation Results ---")
            logger.info(f"Model: {type(base_model_instance).__name__}")
            logger.info(f"Mean RMSE: {cv_results['rmse_mean']:.4f} (Std: {cv_results['rmse_std']:.4f})")

    else:
        # Optimization not requested, run standard cross-validation
        logger.info("Standard cross-validation requested (no --optimize flag).")
        cv_results = evaluator_eval.cross_validate_model(
            model=base_model_instance,
            X=X_cv_opt,
            y=y_cv_opt,
            groups=groups_cv_opt
        ) #
        logger.info("--- Standard Cross-Validation Results ---")
        logger.info(f"Model: {type(base_model_instance).__name__}")
        logger.info(f"Mean RMSE: {cv_results['rmse_mean']:.4f} (Std: {cv_results['rmse_std']:.4f})")
        logger.info(f"Mean MAE:  {cv_results['mae_mean']:.4f} (Std: {cv_results['mae_std']:.4f})")
        logger.info(f"Mean R2:   {cv_results['r2_mean']:.4f} (Std: {cv_results['r2_std']:.4f})")

    logger.info("===== Step 4 Complete =====")

    # === INSERT BETWEEN STEP 4 and STEP 5 ===
    # --- STEP 4.5: OPTIONAL Hyperparameter Optimization ---
    best_params = {} # Start with empty dict
    if args.tune:
        logger.info("Starting Step 4.5: Hyperparameter Optimization")

        # Check if a parameter grid exists for the selected model
        if args.model in DEFAULT_PARAM_GRIDS:
            param_grid = DEFAULT_PARAM_GRIDS[args.model]
            logger.info(f"Using parameter grid for '{args.model}': {param_grid}")

            # Re-use the evaluator and data prepared for CV
            best_model_tuned, best_params_found, best_score_tuned = evaluator_eval.hyperparameter_optimization_cv(
                model=base_model_instance, # Use the base model instance created for CV
                param_grid=param_grid,
                X=X_cv_opt,
                y=y_cv_opt,
                groups=groups_cv_opt
            )
            logger.info(f"Optimization complete. Best Params: {best_params_found}, Best RMSE: {best_score_tuned:.4f}")
            best_params = best_params_found # Store the best params for Step 5

        else:
            logger.warning(f"No parameter grid found for model '{args.model}' in config. Skipping tuning.")

        logger.info("===== Step 4.5 Complete =====")
    else:
        logger.info("Skipping hyperparameter optimization (use --tune flag to enable).")

    
    # --- STEP 5: Final Model Training and Prediction
    logger.info("Starting Step 5: Final Model Training and Prediction")
    
    # Use the best parameters found during tuning (if --optimize was used)
    # If not, best_params_from_tune will be empty {}, creating a default model.
    logger.info(f"Creating final model ({args.model}) with parameters: {best_params_from_tune}") 

    final_model_trainer = ModelTrainer()
    final_model = final_model_trainer.create_model(args.model, **best_params_from_tune) # <-- Use params here

    logger.info(f"Training final model on {len(selected_features)} selected features...")
    final_model_trainer.train_single_model(final_model, X_train_selected, y_train_clean) # Use cleaned data
    logger.info("Final model training complete.")
    
    # Make predictions on the test set (X_test_selected from Step 3)
    logger.info("Generating predictions on test set...")
    predictions = final_model_trainer.predict(final_model, X_test_selected)
    
    # Create file submission
    submission_df = pd.DataFrame({'id': raw_test_df['id'], TARGET_COL: predictions})
    submission_path = os.path.join(project_root, 'submission.csv')
    submission_df.to_csv(submission_path, index=False)
    
    logger.info(f"Submission file created at: {submission_path}")
    logger.info("===== Step 5 Complete =====")
    logger.info("Pipeline execution complete.")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Air Quality ML Pipeline")
    parser.add_argument(
        "--model", 
        type=str, 
        default="linear", 
        choices=["linear", "xgboost", "lightgbm"], # From config
        help="Model to train"
    )
    parser.add_argument(
        "--n-features", 
        type=int, 
        default=15, 
        help="Number of features to select"
    )
    parser.add_argument(
        "--log-level", 
        type=str, 
        default="info", 
        choices=["debug", "info", "verbose", "warning", "error", "critical"], 
        help="Logging level"
    )
    # Phase 3.3. Hyperparameters Optimization
    parser.add_argument(
        "--tune",
        action="store_true", # Makes it a boolean flag
        help="Run hyperparameter optimization before final training."
    )
    # Phase 3.4. Pipeline Integration
    parser.add_argument(
        "--optimize",
        action="store_true", # Makes it a boolean flag (True if present, False otherwise)
        help="Perform hyperparameter optimization using GridSearchCV."
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = parse_args()
        main(args)
    except Exception as e:
        logger.error(f"Pipeline failed with an uncaught exception: {e}", exc_info=True)
        sys.exit(1)