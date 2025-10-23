# tests/test_evaluator.py

import pytest
import pandas as pd
import numpy as np
import sys
import os
from sklearn.linear_model import LinearRegression

# 1. Guide Python to find the project's root directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 2. Import the class to be tested
from src.pipeline.evaluator import Evaluator
from src.utils.config import N_SPLITS # Needed to check fold count

# 3. Rename class to match the file
class Test_Evaluator:
    """Test suite for the Evaluator class."""

    def test_calculate_metrics(self):
        """
        Test that `calculate_metrics` computes all metrics correctly
        for both a perfect fit and a simple error case.
        """
        print("\n Starting to test: calculate_metrics()")
        evaluator = Evaluator()
        
        # --- Test Case 1: Perfect Fit ---
        y_true_perfect = np.array([10, 20, 30])
        y_pred_perfect = np.array([10, 20, 30])
        
        metrics_perfect = evaluator.calculate_metrics(y_true_perfect, y_pred_perfect)
        
        print("Checking perfect fit metrics...")
        assert isinstance(metrics_perfect, dict)
        assert metrics_perfect['rmse'] == 0.0
        assert metrics_perfect['mse'] == 0.0
        assert metrics_perfect['mae'] == 0.0
        assert metrics_perfect['r2'] == 1.0

        # --- Test Case 2: Simple Error ---
        y_true_simple = np.array([10, 20, 30, 40])
        y_pred_simple = np.array([11, 19, 31, 39])
        # Errors: [-1, 1, -1, 1]
        # Abs Errors: [1, 1, 1, 1] -> MAE = 1.0
        # Sq Errors: [1, 1, 1, 1] -> MSE = 1.0
        # RMSE = sqrt(1.0) = 1.0
        # R2 = 1 - (4 / 500) = 0.992 (TSS = 500, RSS = 4)
        
        metrics_simple = evaluator.calculate_metrics(y_true_simple, y_pred_simple)
        
        print("Checking simple error metrics...")
        assert isinstance(metrics_simple, dict)
        assert metrics_simple['mae'] == pytest.approx(1.0)
        assert metrics_simple['mse'] == pytest.approx(1.0)
        assert metrics_simple['rmse'] == pytest.approx(1.0)
        assert metrics_simple['r2'] == pytest.approx(0.992)
        
        print("TEST SUCCESSFUL: calculate_metrics() works well.")

    def test_cross_validate_model_no_groups(self, sample_X_y):
        """
        Test `cross_validate_model` when NO groups are provided.
        It should fall back to standard KFold and return a valid results dict.
        """
        print("\n Starting to test: cross_validate_model (no groups)")
        evaluator = Evaluator()
        X, y = sample_X_y
        model = LinearRegression()

        # Action: Run cross-validation without 'groups'
        results = evaluator.cross_validate_model(model, X, y, groups=None)

        # Assertion: Check the structure of the returned results
        print("Checking results dictionary structure...")
        assert isinstance(results, dict)
        
        expected_keys = [
            "rmse_mean", "rmse_std",
            "mae_mean", "mae_std",
            "r2_mean", "r2_std"
        ]
        
        for key in expected_keys:
            assert key in results, f"Missing key '{key}' in results"
            assert isinstance(results[key], (float, np.float64)), f"Key '{key}' is not a float"
        
        # Check for realistic metrics (error > 0, r2 < 1)
        assert results['rmse_mean'] > 0 
        assert results['r2_mean'] < 1.0 
        
        print("TEST SUCCESSFUL: cross_validate_model (no groups) works well.")

    def test_cross_validate_model_with_groups(self, sample_X_y):
        """
        Test `cross_validate_model` when groups ARE provided.
        It must use GroupKFold and return a valid results dict.
        """
        print("\n Starting to test: cross_validate_model (with groups)")
        evaluator = Evaluator()
        X, y = sample_X_y
        model = LinearRegression()

        # Setup: Create a mock 'groups' array
        # (Since the 'sample_X_y' fixture already dropped string columns)
        # We create 4 groups (A, B, C, D) and repeat them
        n_samples = len(y)
        groups_array = np.tile(['GroupA', 'GroupB', 'GroupC', 'GroupD'], n_samples // 4 + 1)[:n_samples]
        # Important: The group Series must share the same index as X and y
        groups_series = pd.Series(groups_array, index=y.index) 

        # Action: Run cross-validation WITH 'groups'
        results = evaluator.cross_validate_model(model, X, y, groups=groups_series)

        # Assertion: Check structure (same as the test above)
        print("Checking results dictionary structure...")
        assert isinstance(results, dict)
        
        expected_keys = [
            "rmse_mean", "rmse_std",
            "mae_mean", "mae_std",
            "r2_mean", "r2_std"
        ]
        
        for key in expected_keys:
            assert key in results, f"Missing key '{key}' in results"
            assert isinstance(results[key], (float, np.float64)), f"Key '{key}' is not a float"
        
        print("TEST SUCCESSFUL: cross_validate_model (with groups) works well.")


def run_evaluator_tests():
    """
    Function to run all Evaluator tests programmatically.
    """
    import pytest
    
    # Run tests from this file
    result = pytest.main([__file__, "-v", "--tb=short"])
    
    if result == 0:
        print("All Evaluator tests passed!")
        return True
    else:
        print("Some Evaluator tests failed!")
        return False


if __name__ == "__main__":
    run_evaluator_tests()