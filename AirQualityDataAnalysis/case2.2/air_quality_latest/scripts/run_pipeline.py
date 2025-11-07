#!/usr/bin/env python3
"""
Simple Air Quality ML Pipeline with Inline MLflow Integration

This pipeline includes MLflow logging directly in the main workflow without
utility functions, making it easy for students to understand.
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import os
import contextlib # Used for conditional MLflow run

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pipeline import DataProcessor, FeatureEngineer, ModelTrainer
from pipeline.evaluator import Evaluator
from utils.config import MODEL_TYPES

from utils.logger import get_logger, set_log_level, log_level_from_string, LogLevel
from utils.utils import format_time_elapsed

# TODO Import parameter grids for optimization (Workshop 3)
parameter_grids = {
    'linear': {},
    'random_forest': {
        'n_estimators': [50, 100],
        'max_depth': [None, 10, 20]
    },
    'svm': {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf']
    }
}

# TODO Import MLflow (Workshop 4)
import mlflow
from mlflow.models import infer_signature


# Define a "do-nothing" mock object for when MLflow is disabled
class MockMlflow:
    """A mock object that mimics MLflow functionality but does nothing."""
    def __init__(self):
        # Mock the 'sklearn' submodule
        self.sklearn = self.MockSklearn()
        self.run_id = "MLFLOW_DISABLED"

    def log_param(self, *args, **kwargs):
        pass

    def log_metric(self, *args, **kwargs):
        pass
    
    def set_tag(self, *args, **kwargs):
        pass
    
    class MockSklearn:
        def log_model(self, *args, **kwargs):
            pass

def run_pipeline(args):
    """
    Run the complete air quality prediction pipeline with inline MLflow integration.
    """
    start_time = time.time()
    logger = get_logger()

    # TODO Add MLflow setup and run start (Workshop 4)
    
    # Conditionally use real mlflow or the mock object
    if args.mlflow:
        mlflow_tracker = mlflow  # Use the real mlflow module
        # Configuration MLflow simple
        mlflow.set_tracking_uri("file://" + os.path.abspath("mlruns"))
        mlflow.set_experiment("Air Quality Prediction Pipeline")
    else:
        mlflow_tracker = MockMlflow() # Use the mock object that does nothing
        
    # Create descriptive run name
    run_name = f"{args.model}_features{args.n_features}_{args.method}"
    
    # Use a conditional context manager
    if args.mlflow:
        run_context = mlflow.start_run(run_name=run_name)
    else:
        run_context = contextlib.nullcontext()

    # The 'with' block wraps the entire pipeline
    with run_context as run:
        
        if args.mlflow:
            mlflow_tracker.run_id = run.info.run_id
            with logger.indent():
                logger.info(f"MLflow Run ID: {mlflow_tracker.run_id}")
            
            # Set tags for Dataset and Model columns in MLflow UI
            # Dataset tags (for Dataset column)
            mlflow_tracker.set_tag("dataset", "Air Quality UCI")
            # Model tags (for Model column)
            mlflow_tracker.set_tag("model_type", args.model)
            # Pipeline tags
            mlflow_tracker.set_tag("feature_selection_method", args.method)

        # Log pipeline configuration parameters
        mlflow_tracker.log_param("model_type", args.model)
        mlflow_tracker.log_param("n_features", args.n_features)
        mlflow_tracker.log_param("feature_selection_method", args.method)
    
        try:
            # Pipeline header with configuration
            logger.header("AIR QUALITY ML PIPELINE")
            
            # This 'with' block was misplaced in the original 'except'
            with logger.indent():
                logger.info(f"Model: {args.model}")
                logger.info(f"Features: {args.n_features}")
                logger.info(f"Selection method: {args.method}")
                logger.info(f"Optimization: {'Enabled' if args.optimize else 'Disabled'}")
                logger.info(f"MLflow tracking: {'Enabled' if args.mlflow else 'Disabled'}")
                if args.mlflow:
                    logger.info("Final model will be retrained on all data and registered in MLflow")

            # Initialize components
            processor = DataProcessor()
            engineer = FeatureEngineer()
            trainer = ModelTrainer()

            # Step 1: Data Loading and Preprocessing
            logger.step("Data Loading and Preprocessing", 1)
            with logger.timer("Data loading and preprocessing"):
                train_data, test_data = processor.load_and_preprocess()

            # TODO Add MLflow dataset logging (Workshop 4)
            with logger.indent():
                # Log dataset inline (no separate function)
                logger.data_info(f"Train data shape: {train_data.shape}")
                logger.data_info(f"Test data shape: {test_data.shape}")
                
                # Log dataset metrics
                mlflow_tracker.log_metric("train_rows", train_data.shape[0])
                mlflow_tracker.log_metric("train_columns", train_data.shape[1])
                mlflow_tracker.log_metric("test_rows", test_data.shape[0])
                mlflow_tracker.log_metric("test_columns", test_data.shape[1])

            # Step 2: Feature Engineering
            logger.step("Feature Engineering", 2)
            with logger.timer("Feature engineering"):
                train_features, test_features = engineer.extract_all_features(train_data, test_data)

            with logger.indent():
                logger.data_info(f"Original features: {train_data.shape[1]}")
                logger.feature_info(f"Features after engineering: {train_features.shape[1]}")

            # Step 3: Feature Selection
            logger.step("Feature Selection", 3)
            with logger.timer("Feature selection"):
                selected_features = engineer.select_best_features(
                    train_features, 
                    method=args.method, 
                    n_features=args.n_features
                )

            logger.feature_info(f"Selected {len(selected_features)} features")

            # TODO Add MLflow feature selection logging (Workshop 4)
            with logger.indent():
                # We just log additional pipeline-specific info
                mlflow_tracker.log_param("selected_features_count", len(selected_features))

            # Step 4: Cross-Validation Evaluation
            logger.step("Cross-Validation Evaluation", 4)

            # Initialize evaluator
            evaluator = Evaluator()

            # TODO Create model for cross-validation
            model = trainer.create_model(args.model)

            # TODO Prepare data X, y, and groups for cross-validation
            X = train_features[selected_features]
            y = train_data['pm2_5']
            groups = train_data['city']
            cv_results = {} # Initialize results dictionary

            if not args.optimize:
                with logger.timer("Cross-validation"):
                    # TODO Standard cross-validation using Evaluator
                    cv_results = evaluator.cross_validate_model(
                        model, X, y, groups=groups
                    )
            else:
                # TODO Add hyperparameter optimization logic (Workshop 3)
                with logger.timer("Hyperparameter optimization with cross-validation"):
                    # Get parameter grid for the model
                    param_grid = parameter_grids.get(args.model, {})
                    
                    # If no grid is defined, use default parameters
                    if not param_grid:
                        logger.warning(f"No parameter grid defined for model '{args.model}'. Using default parameters.")
                        cv_results = evaluator.cross_validate_model(
                            model, X, y, groups=groups
                        )
                    else:
                        # If grid is defined, perform optimization        
                        logger.info(f"Performing hyperparameter optimization for model '{args.model}'")
                        # Perform hyperparameter optimization
                        best_model, cv_results_opt = evaluator.hyperparameter_optimization(
                            model, X, y, param_grid, groups=groups
                        )
                        
                        # Add MLflow hyperparameter optimization logging (Workshop 4)
                        with logger.indent():
                            for param_name, param_value in best_model.get_params().items():
                                # Only log params that were in the grid
                                if param_name in param_grid or any(p.startswith(f"{param_name}__") for p in param_grid):
                                    mlflow_tracker.log_param(f"best_{param_name}", param_value)
                            logger.info(f"Best hyperparameters logged to MLflow")
                        
                        # Use optimized model for final evaluation
                        model = best_model
                        
                        # Quick evaluation to get full cv_results format
                        cv_results = evaluator.cross_validate_model(
                            model, X, y, groups=groups
                        )

            # Extract results for compatibility
            mean_rmse = cv_results['rmse_mean']
            std_rmse = cv_results['rmse_std']
            mean_r2 = cv_results['r2_mean']
            std_r2 = cv_results['r2_std']

            # TODO Add MLflow model and results logging (Workshop 4)
            with logger.indent():
                # Log cross-validation results
                mlflow_tracker.log_metric("cv_rmse_mean", mean_rmse)
                mlflow_tracker.log_metric("cv_rmse_std", std_rmse)
                mlflow_tracker.log_metric("cv_r2_mean", mean_r2)
                mlflow_tracker.log_metric("cv_r2_std", std_r2)
                logger.info("Cross-validation results logged to MLflow")
                
                # Log the trained model (for Model column)
                with logger.timer("Logging model to MLflow"):
                    # Step 1: Prepare clean data for MLflow (avoid warnings)
                    clean_X = X[selected_features].dropna().astype(np.float64)
                    # Remove rows with missing values and convert to float64
                    clean_y = y.loc[clean_X.index].astype(np.float64)

                    # Step 2: Create MLflow model signature using clean data
                    signature = infer_signature(clean_X, clean_y)
                    # The signature describes input/output format for the model

                    # Step 3: Create descriptive model name (appears in Model column)
                    model_name_registered = f"{args.model}_features{args.n_features}_{args.method}"

                    # Step 4: Prepare input example for MLflow documentation
                    input_example = clean_X.head(5)
                    # This shows users what kind of data the model expects
                    
                    # Log model to MLflow
                    mlflow_tracker.sklearn.log_model(
                        sk_model=model,
                        artifact_path="model", # CV-trained model
                        signature=signature,
                        input_example=input_example,
                        registered_model_name=model_name_registered
                    )
                    logger.info(f"Model logged to MLflow with name '{model_name_registered}'")
                    
                    # TODO Step 5: Save Model (Workshop 4)
                    logger.step("Final Model Training and Logging", 5)
                    with logger.timer("Final model training and logging"):
                    
                            # Retrain final model on all training data (best practice)
                            final_model = trainer.create_model(args.model)
                            final_model.fit(X, y)
            
                    # Log the final model to MLflow
                    with logger.indent():
                        # Prepare clean data for MLflow model signature
                        clean_X = X[selected_features].dropna().astype(np.float64)
                        clean_y = y.loc[clean_X.index].astype(np.float64)
                        signature = infer_signature(clean_X, clean_y)
                        
                        # Create model name for MLflow
                        model_name_registered = f"{args.model}_features{args.n_features}_{args.method}"
                        input_example = clean_X.head(5)
                        
                        # Log final model to MLflow
                        mlflow_tracker.sklearn.log_model(
                            sk_model=final_model,
                            artifact_path="final_model", # Different path
                            signature=signature,
                            input_example=input_example,
                            registered_model_name=model_name_registered
                        )
                        logger.info(f"Final model retrained and logged to MLflow as 'final_model'")

            # Prepare results for summary
            model_name = args.model
            cv_results_dict = {
                'rmse_mean': mean_rmse,
                'rmse_std': std_rmse,
                'r2_mean': mean_r2,
                'r2_std': std_r2
            }

            results = {
                'model_type': args.model,
                'cv_results': cv_results_dict,
                'selected_features': selected_features
            }

            # Step 6: Results Summary
            logger.step("Results Summary", 6)

            end_time = time.time()
            execution_time_sec = end_time - start_time # For MLflow
            execution_time = format_time_elapsed(start_time, end_time) # For display

            summary = {
                'Model': model_name,
                'RMSE': f"{cv_results_dict.get('rmse_mean', 'N/A'):.3f}",
                'R²': f"{cv_results_dict.get('r2_mean', 'N/A'):.3f}",
                'Features': len(selected_features),
                'Selection Method': args.method,
                'Optimized': args.optimize,
                'Execution Time': execution_time
            }

            logger.results_summary(summary)

            # TODO Add MLflow final results logging (Workshop 4)
            mlflow_tracker.log_metric("final_execution_time_sec", execution_time_sec)
            mlflow_tracker.log_metric("final_rmse_mean", cv_results_dict.get('rmse_mean', 0))
            mlflow_tracker.log_metric("final_r2_mean", cv_results_dict.get('r2_mean', 0))

            logger.pipeline_complete(execution_time_sec)
            
            # Tag the run as a success
            mlflow_tracker.set_tag("status", "SUCCESS")

            return {
                'results': results,
                'summary': summary,
                'selected_features': selected_features,
                'execution_time': execution_time
            }
            
        except Exception as e:
            logger.error(f"An error occurred: {e}")
            # Log failure details to MLflow
            mlflow_tracker.set_tag("status", "FAILED")
            mlflow_tracker.log_param("error_message", str(e))
            raise # Re-raise the exception after logging

    # TODO End MLflow run (Workshop 4)
    # The 'with run_context' block handles ending the MLflow run automatically.


def parse_arguments():
    """Parse command line arguments."""
    
    parser = argparse.ArgumentParser(
        description="Run Air Quality ML Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--model', type=str, default='linear',
        choices=MODEL_TYPES,
        help='Model type to train'
    )
    
    parser.add_argument(
        '--n-features', type=int, default=15,
        help='Number of features to select'
    )
    
    parser.add_argument(
        '--method', type=str, default='selectkbest',
        choices=['selectkbest', 'rfe'],
        help='Feature selection method'
    )
    
    parser.add_argument(
        '--optimize', action='store_true',
        help='Enable hyperparameter optimization using GridSearchCV'
    )
    
    parser.add_argument(
        '--compare', action='store_true',
        help='Compare multiple models instead of training single model'
    )
     
    parser.add_argument(
        '--verbose', action='store_true',
        help='Enable verbose output (deprecated, use --log-level verbose)'
    )
    
    parser.add_argument(
        '--log-level', type=str, default='normal',
        choices=['silent', 'normal', 'verbose'],
        help='Logging level: silent (no output), normal (main steps), verbose (all details)'
    )

    # TODO Add MLflow tracking argument --mlflow (Workshop 4)
    parser.add_argument(
        '--mlflow', action='store_true',
        help='Enable MLflow tracking and model logging'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    
    try:
        # Parse arguments
        args = parse_arguments()
        
        # Configure logging level
        if args.verbose:
            # Support legacy --verbose flag
            log_level = LogLevel.VERBOSE
        else:
            log_level = log_level_from_string(args.log_level)
        
        set_log_level(log_level)
        
        # Run pipeline
        run_pipeline(args)
        
        return 0
        
    except KeyboardInterrupt:
        print("\n⚠️  Pipeline interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())