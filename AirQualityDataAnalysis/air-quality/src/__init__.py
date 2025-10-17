"""
This file has been restructured into two main components:

1. Pipeline: Core machine learning pipeline components
   - DataProcessor: Data loading and preprocessing
   - FeatureEngineer: Feature extraction and selection
   - ModelTrainer: Model training and comparison
   - Evaluator: Core model evaluation

2. Utils: Utilities and configuration
   - config: Configuration constants and settings
   - utils: General utility functions
   - evaluation_utils: Detailed evaluation functions with visualizations
"""

# Import main pipeline classes for backward compatibility
from src.pipeline import DataProcessor
# , FeatureEngineer, ModelTrainer, Evaluator

# __all__ = [
#     'DataProcessor',
#     'FeatureEngineer', 
#     'ModelTrainer',
#     'Evaluator'
# ]
