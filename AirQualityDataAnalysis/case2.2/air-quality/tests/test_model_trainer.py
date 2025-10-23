# tests/test_model_trainer.py

import pytest
import pandas as pd
import numpy as np
import sys
import os
from sklearn.linear_model import LinearRegression

# 1. Check if xgboost and lightgbm are installed
try:
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor
    MODELS_AVAILABLE = True
except ImportError:
    MODELS_AVAILABLE = False
    print("Warning: xgboost or lightgbm is not installed. Skipping related tests.")

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.pipeline.model_trainer import ModelTrainer
from src.utils.config import MODEL_TYPES, RANDOM_STATE 


class Test_ModelTrainer:
    """Test suite for ModelTrainer."""

    def test_init(self):
        """Test ModelTrainer_init."""
        print("\n Starting to test: __init__()")
        trainer = ModelTrainer()
        
        assert isinstance(trainer.trained_models, dict), "trained_models must be a dict"
        assert len(trainer.trained_models) == 0, "trained_models must be empty when initialized"
        assert isinstance(trainer.evaluators, dict), "evaluators must be a dict"
        assert len(trainer.evaluators) == 0, "evaluators must be empty when initialized"
        
        print("TEST SUCCESSFUL: __init__() works well")

    def test_create_model_linear(self):
        """Test for creat_model."""
        print("\n Starting to test: create_model('linear')")
        trainer = ModelTrainer()
        model = trainer.create_model('linear')
        
        assert isinstance(model, LinearRegression)
        assert hasattr(model, 'fit'), "The model must have 'fit' method"
        assert hasattr(model, 'predict'), "The model must have 'predict' method"
        
        print("TEST SUCCESSFUL: create_model('linear') works well")

    # Skip this test if packages haven't been installed
    @pytest.mark.skipif(not MODELS_AVAILABLE, reason="xgboost or lightgbm hasn't been installed")
    def test_create_model_tree_models(self):
        """Test creat_model_tree-base."""
        print("\n Starting to test: create_model('xgboost', 'lightgbm')")
        trainer = ModelTrainer()
        
        if 'xgboost' in MODEL_TYPES:
            print("Testing xgboost creation...")
            model_xgb = trainer.create_model('xgboost')
            assert isinstance(model_xgb, XGBRegressor)
            assert model_xgb.random_state == RANDOM_STATE   # Check if the config has been implemented

        if 'lightgbm' in MODEL_TYPES:
            print("Testing lightgbm creation...")
            model_lgbm = trainer.create_model('lightgbm')
            assert isinstance(model_lgbm, LGBMRegressor)
            assert model_lgbm.random_state == RANDOM_STATE  # Check if the config has been implemented

        
        print("TEST SUCCESSFUL: create_model(tree_models) works well")

    def test_create_model_invalid_type(self):
        """Test create_model_invalid."""
        print("\n Starting to test: create_model('invalid')")
        trainer = ModelTrainer()
        
        # Expecting a ValueError with a specific error message
        with pytest.raises(ValueError, match="Model type not specified"):
            trainer.create_model('invalid_model_type')
            
        print("TEST SUCCESSFUL: create_model(invalid) works well")

    def test_train_single_model(self, sample_X_y):
        """
        Check the train_single_model function (the function you just implemented).
        This test checks whether the function actually trains the model that is passed in.
        """
        print("\n Starting to test: train_single_model()")
        trainer = ModelTrainer()
        X_train, y_train = sample_X_y
        
        # 1. Create a model (not yet trained)
        model_instance = LinearRegression()
        
        # 2. It is asserted that it has not been trained (does not have the 'coef_' attribute)
        assert not hasattr(model_instance, 'coef_') 
        
        # 3. Training model
        trained_model = trainer.train_single_model(model_instance, X_train, y_train)
        
        # 4. Assertion
        # - The function returns the exact instance that was passed in
        assert trained_model is model_instance 
        
        # - That instance has NOW been trained (has the attribute 'coef_')
        assert hasattr(trained_model, 'coef_')
        assert hasattr(trained_model, 'intercept_')
        
        # - This function does NOT save anything to self.trained_models
        assert len(trainer.trained_models) == 0
        
        print("TEST SUCCESSFUL: train_single_model() works well")

    def test_predict(self, sample_X_y):
        """Test predict."""
        print("\n Starting to test: predict()")
        trainer = ModelTrainer()
        X_data, y_data = sample_X_y

        # 1. A pre-trained model is needed for testing
        model = trainer.create_model('linear')
        trained_model = trainer.train_single_model(model, X_data, y_data)
        
        # 2. Test predict
        predictions = trainer.predict(trained_model, X_data)
        
        # 3. Assertion
        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == len(X_data), "The number of predictions must match the number of inputs"
        assert predictions.dtype in [np.float64, np.float32], "The prediction must be a real number"
        assert len(np.unique(predictions)) > 1, "All predictions should not be exactly the same"
        
        print("TEST SUCCESSFUL: predict() works well")

def run_model_trainer_tests():
    """
    Function to run all ModelTrainer tests programmatically.
    """
    import pytest
    
    result = pytest.main([__file__, "-v", "--tb=short"])
    
    if result == 0:
        print("All ModelTrainer tests passed!")
        return True
    else:
        print("Some ModelTrainer tests failed!")
        return False


if __name__ == "__main__":
    run_model_trainer_tests()