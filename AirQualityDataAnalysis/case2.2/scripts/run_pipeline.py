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
from lark import logger
import numpy as np
import pandas as pd
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from pipeline import DataProcessor, FeatureEngineer, ModelTrainer
from pipeline.evaluator import Evaluator
from utils.config import MODEL_TYPES, MODEL_TYPE_NAMES

from utils.logger import get_logger, set_log_level, log_level_from_string, LogLevel
from utils.utils import format_time_elapsed

# TODO Import parameter grids for optimization (Workshop 3)
from utils.config import DEFAULT_PARAM_GRIDS

# TODO Import MLflow (Workshop 4)
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


def run_pipeline(args):
    """
    Run the complete air quality prediction pipeline with inline MLflow integration.
    """
    start_time = time.time()
    logger = get_logger()

    if args.mlflow and not MLFLOW_AVAILABLE:
        logger.warning("MLflow requested but not installed. Install with: pip install mlflow")
        logger.info("Continuing without MLflow tracking...")
        args.mlflow = False

    # TODO Add MLflow setup and run start (Workshop 4)
    if args.mlflow:

        # Configuration MLflow simple
        mlflow.set_tracking_uri("file://" + str(Path.cwd() / "mlruns"))
        mlflow.set_experiment("AirQuality_ML_Pipeline_Experiment")

        # Create descriptive run name
        run_name = f"{args.model}_feat{args.n_features}_{args.method}{'_opt' if args.optimize else ''}_{int(time.time())}"
        
        # Set tags for Dataset and Model columns in MLflow UI
        mlflow.start_run(run_name=run_name, tags={
            # Dataset tags (for Dataset column)
            "dataset": "air_quality",
            # Model tags (for Model column)
            "model": args.model,
            "model_type": MODEL_TYPE_NAMES[args.model],
            "model_version": "v1.0",
            # Pipeline tags
            "pipeline": "air_quality_pipeline"
        })

        # Log pipeline configuration parameters
        mlflow.log_param("model", args.model)
        mlflow.log_param("n_features", args.n_features)
        mlflow.log_param("method", args.method)
        mlflow.log_param("optimize", args.optimize)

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
            mlflow.log_param("train_data_shape", train_data.shape)
            mlflow.log_param("test_data_shape", test_data.shape)
            mlflow.log_param("train_data_columns", list(train_data.columns))
            mlflow.log_param("test_data_columns", list(test_data.columns))

            # Log dataset metrics
            mlflow.log_metric("train_data_size", train_data.memory_usage().sum())
            mlflow.log_metric("test_data_size", test_data.memory_usage().sum())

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
            mlflow.log_param("selected_features", len(selected_features))
            # We just log additional pipeline-specific info with different parameter names

        # Step 4: Cross-Validation Evaluation
        logger.step("Cross-Validation Evaluation", 4)

        # Initialize evaluator
        evaluator = Evaluator()

        # TODO Create model for cross-validation
        model = trainer.create_model(args.model)

        # TODO Prepare data X, y, and groups for cross-validation
        X = train_features[selected_features]
        y = train_data['pm2_5']
        groups = train_data['city'] if 'city' in train_data.columns else None

        if not args.optimize:
            with logger.timer("Cross-validation"):
                # TODO Standard cross-validation using Evaluator
                cv_results = evaluator.cross_validate_model(
                    model, X, y, groups=groups
                )

        # TODO Add hyperparameter optimization logic (Workshop 3)
        else:
            # Get parameter grid for the model
            param_grid = DEFAULT_PARAM_GRIDS.get(args.model, {})
            # If no grid is defined, use default parameters
            if not param_grid:
                logger.warning(f"No parameter grid defined for model '{args.model}'. Skipping optimization.")
                with logger.timer("Cross-validation without optimization"):
                    cv_results = evaluator.cross_validate_model(
                        model, X, y, groups=groups
                    )

            # If grid is defined, perform optimization
            else:

                # Perform hyperparameter optimization
                best_model, best_params, best_score = evaluator.hyperparameter_optimization_cv(
                    model, param_grid, X, y, groups=groups
                )

                # Add MLflow hyperparameter optimization logging (Workshop 4)
                if args.mlflow:
                    mlflow.log_param("best_params", best_params)
                    mlflow.log_metric("best_score", best_score)

                    # Use evaluator.n_splits if available, otherwise fall back to 5
                    mlflow.log_param("n_splits", getattr(evaluator, "n_splits", 5))

                # Use optimized model for final evaluation
                model = best_model 

                # Quick evaluation to get full cv_results format
                with logger.timer("Cross-validation with optimization"):
                    cv_results = evaluator.cross_validate_model(
                        model, X, y, groups=groups
                    )

        # Extract results for compatibility
        mean_rmse = cv_results['rmse_mean']
        std_rmse = cv_results['rmse_std']
        mean_r2 = cv_results['r2_mean']
        std_r2 = cv_results['r2_std']

        # TODO Add MLflow model and results logging (Workshop 4)
        if args.mlflow:

            # Log cross-validation results
            mlflow.log_metrics({
                "cv_rmse_mean": mean_rmse,
                "cv_rmse_std": std_rmse,
                "cv_r2_mean": mean_r2,
                "cv_r2_std": std_r2
            })

            # Log the trained model (for Model column)
            mlflow.sklearn.log_model(model, "model")

            # Step 1: Prepare clean data for MLflow (avoid warnings)
            # Remove rows with missing values and convert to float64
            clean_data = X.dropna().astype(np.float64)

            # Step 2: Create MLflow model signature using clean data
            # The signature describes input/output format for the model
            sample_predictions = model.predict(clean_data.iloc[:5])
            signature = mlflow.models.infer_signature(
                clean_data.iloc[:5], 
                sample_predictions
            )
            # Step 3: Create descriptive model name (appears in Model column)
            model_name = f"{args.model}_{args.method}_{args.n_features}"

            # Step 4: Prepare input example for MLflow documentation
            # This shows users what kind of data the model expects
            model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
            
            # Register model in MLflow Model Registry
            mlflow.register_model(model_uri, model_name)

        # TODO Step 5: Save Model (Workshop 4)
        if args.mlflow:
            
            # Retrain final model on all training data (best practice)
            final_model = trainer.create_model(args.model)

            # Log the final model to MLflow
            if args.optimize and 'best_params' in locals():
                final_model.set_params(**best_params)
                
            final_model.fit(X, y)

            # Prepare clean data for MLflow model signature
            clean_data = X.dropna().astype(np.float64)
            sample_predictions = final_model.predict(clean_data.iloc[:5])
            signature = mlflow.models.infer_signature(
                clean_data.iloc[:5],
                sample_predictions
            )

            # Create model name for MLflow
            model_name_final = f"{args.model}_{args.method}_{args.n_features}_final"

            # Log final model to MLflow
            mlflow.sklearn.log_model(
                final_model, 
                "final_model",
                signature=signature,
                input_example=clean_data.iloc[0].to_dict()
            )
            
            # Register model in MLflow Model Registry
            model_uri_final = f"runs:/{mlflow.active_run().info.run_id}/final_model"
            mlflow.register_model(model_uri_final, model_name_final)
            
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
            # Log final summary metrics
            mlflow.log_metrics({
                "final_rmse": cv_results_dict.get('rmse_mean', np.nan),
                "final_r2": cv_results_dict.get('r2_mean', np.nan),
                "n_selected_features": len(selected_features),
                "execution_time_sec": end_time - start_time
            })

        logger.pipeline_complete(end_time - start_time)

        return {
            'results': results,
            'summary': summary,
            'selected_features': selected_features,
            'execution_time': execution_time
        }
    # TODO End MLflow run (Workshop 4)
    finally:
        if args.mlflow:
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
        help='Enable MLflow tracking for the pipeline'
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
