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
from sklearn.base import clone

# Add src to path
# sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.pipeline import DataProcessor, FeatureEngineer, ModelTrainer
from src.pipeline.evaluator import Evaluator
from src.utils.config import MODEL_TYPES

from src.utils.config import TARGET_COL, CITY_COL
from src.utils.logger import get_logger, set_log_level, log_level_from_string, LogLevel
from src.utils.utils import format_time_elapsed

# TODO Import parameter grids for optimization (Workshop 3)
from src.utils.config import DEFAULT_PARAM_GRIDS

# TODO Import MLflow (Workshop 4)
import mlflow
from mlflow.models import infer_signature


def run_pipeline(args):
    """
    Run the complete air quality prediction pipeline with inline MLflow integration.
    """
    start_time = time.time()
    logger = get_logger()

    # TODO Add MLflow setup and run start (Workshop 4)
    if args.mlflow:
        # Configuration MLflow simple
        mlflow.set_tracking_uri("file://" + str(Path.cwd() / "mlruns"))
        mlflow.set_experiment("AirQuality ML Pipeline")

        
        # Create descriptive run name
        opt_str = "optimize" if args.optimize else "cv"
        run_name = f"{args.model}_{args.method}_f{args.n_features}_{opt_str}_{int(time.time())}"

        # Start to run
        mlflow.start_run(run_name=run_name)
        
        # Set tags for Dataset and Model columns in MLflow UI
        with logger.indent():
            # Dataset tags (for Dataset column)
            mlflow.set_tag("mlflow.data.context", "training")
            # Model tags (for Model column)
            mlflow.set_tag("mlflow.runName", run_name)
            # Pipeline tags
            mlflow.set_tag("pipeline.version", "1.0")
        # Log pipeline configuration parameters
        mlflow.log_params(vars(args))
    
    try:
        # Pipeline header with configuration
        logger.header("AIR QUALITY ML PIPELINE")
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
        if args.mlflow:
            # Log dataset inline (no separate function)
            train_input = mlflow.data.from_pandas(
                train_data, 
                source=processor.train_path, # (Suppose processor saving path)
                name="raw_training_data"
            )
            mlflow.log_input(train_input, context="data_loading")

            # Log dataset metrics
            mlflow.log_metrics({
                "dataset_train_rows": train_data.shape[0],
                "dataset_train_cols": train_data.shape[1],
                "dataset_test_rows": test_data.shape[0],
                "dataset_test_cols": test_data.shape[1],
            })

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
        if args.mlflow:
            # Note: engineer.select_best_features() already logs MLflow parameters
            # We just log additional pipeline-specific info with different parameter names
            # Log artifact
            features_path = "selected_features.txt"
            with open(features_path, 'w') as f:
                f.write("\n".join(selected_features))
            mlflow.log_artifact(features_path, artifact_path="features")

        # Step 4: Cross-Validation Evaluation
        logger = get_logger()
        logger.step("Cross-Validation Evaluation", 4)

        # Initialize evaluator
        evaluator = Evaluator()

        # TODO Create model for cross-validation
        base_model_instance = trainer.create_model(args.model)

        # TODO Prepare data X, y, and groups for cross-validation
        logger = get_logger()
        logger.info("Preparing data for CV/Optimization (dropping NaNs, filling 0s)")
        X_full = train_features[selected_features]
        y_full = train_features[TARGET_COL]
        groups_full = train_features[CITY_COL]

        valid_indices = y_full.dropna().index
        X_clean = X_full.loc[valid_indices].fillna(0) # FillNa(0) for features
        y_clean = y_full.loc[valid_indices]
        groups_clean = groups_full.loc[valid_indices]
        logger.info(f"Data shape for training: {X_clean.shape}")

        best_params = {}

        if not args.optimize:
            with logger.timer("Cross-validation"):
                # TODO Standard cross-validation using Evaluator
                logger.info("Standard cross-validation requested (no --optimize flag).")
                cv_results = evaluator.cross_validate_model(
                    model=base_model_instance,
                    X=X_clean,
                    y=y_clean,
                    groups=groups_clean
                )
                best_model = base_model_instance

                # Fit the base model on clean data so it can be logged with a signature
                logger.info("Fitting base model (no-optimize) for logging...")
                best_model.fit(X_clean, y_clean)

        # TODO Add hyperparameter optimization logic (Workshop 3)
        else:
            logger.info(f"Hyperparameter optimization requested for model '{args.model}'.")
            # Get parameter grid for the model
            param_grid = DEFAULT_PARAM_GRIDS.get(args.model, {})
            # If no grid is defined, use default parameters
            if not param_grid:
                logger.warning(f"No parameter grid found for '{args.model}'. Running standard CV.")
                cv_results = evaluator.cross_validate_model(
                    model=base_model_instance,
                    X=X_clean,
                    y=y_clean,
                    groups=groups_clean
                )
                best_model = base_model_instance
            # If grid is defined, perform optimization  
            else:
                with logger.timer("Hyperparameter optimization (GridSearchCV)"):
                    logger.info(f"Using parameter grid: {param_grid}")      
                # Perform hyperparameter optimization
                best_model, best_params, best_score = evaluator.hyperparameter_optimization_cv(
                        model=base_model_instance,
                        param_grid=param_grid,
                        X=X_clean,
                        y=y_clean,
                        groups=groups_clean
                    )
                    # Add MLflow hyperparameter optimization logging (Workshop 4)
                if args.mlflow:
                    logger.info("Logging best parameters to MLflow.")
                    mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
                    mlflow.log_metric("best_cv_rmse", best_score)
                    # Use optimized model for final evaluation
                    # Quick evaluation to get full cv_results format
                logger.info("Re-running CV with best parameters to get full metrics...")
                cv_results = evaluator.cross_validate_model(
                    model=best_model,
                    X=X_clean,
                    y=y_clean,
                    groups=groups_clean
                )

        # Extract results for compatibility
        mean_rmse = cv_results['rmse_mean']
        std_rmse = cv_results['rmse_std']
        mean_r2 = cv_results['r2_mean']
        std_r2 = cv_results['r2_std']

        # TODO Add MLflow model and results logging (Workshop 4)
        if args.mlflow:
            # Log cross-validation results
            logger.info("Logging CV metrics to MLflow.")
            mlflow.log_metrics(cv_results)

            # Log best params found (if any)
            if best_params: # Only log if optimization occurred
             mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})

            # Log the trained model (for Model column)
            logger.info("Logging best model found during CV/Optimization to MLflow...")
            # Step 1: Prepare clean data for MLflow (avoid warnings)
            # Remove rows with missing values and convert to float64
            X_clean
            # Step 2: Create MLflow model signature using clean data
            # The signature describes input/output format for the model
            # Need predictions from the best_model on the clean data
            try:
                predictions_for_signature = best_model.predict(X_clean)
                signature = infer_signature(X_clean, predictions_for_signature)
            except Exception as e:
                logger.warning(f"Could not infer signature: {e}. Logging model without signature.")
                signature = None

            # Step 3: Create descriptive model name (appears in Model column)
            model_artifact_name = f"{args.model}-cv-best"

            # Step 4: Prepare input example for MLflow documentation
            # This shows users what kind of data the model expects
            input_example = X_clean.head(5)
                    
            # Log model to MLflow
            # Log the model obtained from CV or Optimization step
            cv_model_info = mlflow.sklearn.log_model(
                sk_model=best_model,
                name=model_artifact_name, # Use specific name for this version
                signature=signature,
                input_example=input_example
            )
                    
            # Register model in MLflow Model Registry
            # Often, only the final retrained model is registered, but you can register this too.
            cv_model_registry_name = f"aq_{args.model}_cv" # Distinguish from final model
            logger.info(f"Registering CV best model as: {cv_model_registry_name}")
            try:
                mlflow.register_model(
                    model_uri=cv_model_info.model_uri,
                    name=cv_model_registry_name
                )
                logger.success("CV best model logged and registered.")
            except Exception as e:
                logger.warning(f"Failed to register CV model: {e}")
                            
                

        # TODO Step 5: Save Model (Workshop 4)
        logger.step("Final Model Training & MLflow Logging", 5)
        with logger.timer("Final model training and logging"):    
            # Retrain final model on all training data (best practice)
            logger.info("Retraining final model on all clean training data...")
            # 'best_model' is optimized model (or base model if not optimized)
            final_model = clone(best_model)
            final_model.fit(X_clean, y_clean)
            logger.success("Final model retrained.")
            # Log the final model to MLflow
            if args.mlflow:
                logger.info("Logging final model to MLflow...")
                # Prepare clean data for MLflow model signature
                X_clean
                # Create model name for MLflow
                model_name_mlflow = f"{args.model}-final-pipeline"
                # Create signature
                signature = infer_signature(X_clean, final_model.predict(X_clean))
                # Create input example
                input_example = X_clean.head(5)
                # Log final model to MLflow
                model_info = mlflow.sklearn.log_model(
                    sk_model=final_model,
                    name=model_name_mlflow,
                    signature=signature,
                    input_example=input_example
                )
                # Register model in MLflow Model Registry
                model_registry_name = f"aq_{args.model}"
                logger.info(f"Registering model as: {model_registry_name}")
                mlflow.register_model(
                    model_uri=model_info.model_uri,
                    name=model_registry_name
                )
                logger.success("Model logged and registered in MLflow.")
                
                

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
        execution_time = format_time_elapsed(start_time, end_time)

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
        if args.mlflow:
            summary_path = "pipeline_summary.txt"
            with open(summary_path, 'w') as f:
                for key, value in summary.items():
                    f.write(f"{key}: {value}\n")
            mlflow.log_artifact(summary_path, artifact_path="summary")
            
            mlflow.log_metric("final_execution_time_sec", end_time - start_time)

        logger.pipeline_complete(end_time - start_time)

        return {
            'results': results,
            'summary': summary,
            'selected_features': selected_features,
            'execution_time': execution_time
        }
    finally:
    # TODO End MLflow run (Workshop 4)
        # Ensure the MLflow run is stopped even if errors occur
        if args.mlflow and mlflow.active_run():
            logger.info("Ending MLflow run.")
            mlflow.end_run()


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
        help='Enable MLflow tracking'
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