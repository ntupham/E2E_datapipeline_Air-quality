# tests/test_data_processor.py

import argparse
import sys
import os
import pytest
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.linear_model import LinearRegression

# 1. Guide Python to find the project's root directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 2. Import FeatureEngineer
from src.pipeline.feature_engineer import FeatureEngineer
from src.utils.config import TEMPORAL_FEATURES, N_FEATURES_SELECTKBEST, N_FEATURES_RFE, DATE_COL, LATITUDE_COL, LONGITUDE_COL, TARGET_COL

class Test_FeatureEngineer:

    """FeatureEngineer technical validation testing."""

    def test_extract_temporal_features(self, base_sample_data):
        """Testing for extracting temporal features"""

        print("\n Starting to test: extract_temporal_features()")

        # 1. SETUP
        engineer = FeatureEngineer()
        # Create a copy to check for immutability
        input_df = base_sample_data.copy()

        # 2. ACTION
        df_out = engineer.extract_temporal_features(input_df, date_col=DATE_COL)

        # 3. Define expected new columns based on the implementation
        expected_new_cols = [
            'year', 'month', 'day', 'dayofweek', 'quarter', 'dayofyear',
            'month_sin', 'month_cos', 
            'dayofweek_sin', 'dayofweek_cos',
            'dayofyear_sin', 'dayofyear_cos'
        ]

        # 4. ASSERTION
        # 4.1. Checking all new columns
        print("Checking if all new columns were created: ")
        for col in expected_new_cols:
            assert col in df_out.columns, f"Column '{col}' is missing from the output"

        # 4.2. Checking if original DataFrame is immutable
        print("Checking if original DataFrame is immutable: ")
        for col in expected_new_cols:
            assert col not in input_df.columns, f"Original DataFrame was modified (column '{col}' was added)"

        # 4.3. Checking if DATE_COL column is as datetime
        print(f"Checking if '{DATE_COL}' column is as type datetime: ")
        assert pd.api.types.is_datetime64_any_dtype(df_out[DATE_COL]), f"Column '{DATE_COL}' is not datetime type"

        # 4.4. Checking values for the first row
        print("Checking values for the first row: ")

        # Get the first date from data before conversion
        # Convert it to datetime for calculation
        first_date = pd.to_datetime(input_df[DATE_COL].iloc[0])

        # First row from processed data
        first_row_out = df_out.iloc[0]

        # Expected values
        exp_year = first_date.year
        exp_month = first_date.month
        exp_day = first_date.day
        exp_dayofweek = first_date.dayofweek # Monday=0, Sunday=6
        exp_quarter = first_date.quarter
        exp_dayofyear = first_date.dayofyear

        exp_month_sin = np.sin(2 * np.pi * exp_month / 12)
        exp_month_cos = np.cos(2 * np.pi * exp_month / 12)
        exp_dayofweek_sin = np.sin(2 * np.pi * exp_dayofweek / 7)
        exp_dayofweek_cos = np.cos(2 * np.pi * exp_dayofweek / 7)
        exp_dayofyear_sin = np.sin(2 * np.pi * exp_dayofyear / 365) 
        exp_dayofyear_cos = np.cos(2 * np.pi * exp_dayofyear / 365)

        # Asserting values (using pytest.approx for floating-point numbers)
        assert first_row_out['year'] == exp_year
        assert first_row_out['month'] == exp_month
        assert first_row_out['day'] == exp_day
        assert first_row_out['dayofweek'] == exp_dayofweek
        assert first_row_out['quarter'] == exp_quarter
        assert first_row_out['dayofyear'] == exp_dayofyear

        assert first_row_out['month_sin'] == pytest.approx(exp_month_sin)
        assert first_row_out['month_cos'] == pytest.approx(exp_month_cos)
        assert first_row_out['dayofweek_sin'] == pytest.approx(exp_dayofweek_sin)
        assert first_row_out['dayofweek_cos'] == pytest.approx(exp_dayofweek_cos)
        assert first_row_out['dayofyear_sin'] == pytest.approx(exp_dayofyear_sin)
        assert first_row_out['dayofyear_cos'] == pytest.approx(exp_dayofyear_cos)

        print("TEST SUCESSFULL: extract_temporal_features() works well on the extracting temporal features.")

    def test_extract_geographic_features(self, base_sample_data):
        """Testing for extractring geographical features"""

        print("\n Starting to test: extract_geographic_features()")

        # 1. SETUP
        engineer = FeatureEngineer()
        input_df = base_sample_data.copy()
        precision = 6

        # 2. ACTION
        df_out = engineer.extract_geographic_features(input_df)

        # 3. ASSERTION
        # 3.1 Checking if 'location' column was created
        print("Checking if 'location' column was created: ")
        assert 'location' in df_out.columns, "Column 'location' is missing"

        # 3.2 Checking if original DataFrame is immutable
        print("Checking if original dataframe is immutable: ")
        assert 'location' not in input_df.columns, "Original dataframe was modified"

        # 3.3 Checking 'location' datatype
        print("Checking if 'location'datatype is as object/string: ")
        assert df_out['location'].dtype == 'object', "Column 'location' should be object/string type"

        # 3.4 Checking specific values
        print("Checking specific values for correctness: ")

        # 1st Row
        # Manually calculate the expected value for the 1st row
        lat_r1 = round(input_df[LATITUDE_COL].iloc[0], precision)
        long_r1 = round(input_df[LONGITUDE_COL].iloc[0], precision)
        # Use f-strings to create a string, exactly like the function logic
        expected_loc_r1 = f"{lat_r1}_{long_r1}" 
        
        # Actual value
        actual_loc_r1 = df_out['location'].iloc[0]
        assert actual_loc_r1 == expected_loc_r1, f"First row expected '{expected_loc_r1}' but got '{actual_loc_r1}'"

        # 2nd Row
        # Manually calculate the expected value for the 2nd row
        lat_r2 = round(input_df[LATITUDE_COL].iloc[1], precision)
        long_r2 = round(input_df[LONGITUDE_COL].iloc[1], precision)
        expected_loc_r2 = f"{lat_r2}_{long_r2}"
        
        # Actual value
        actual_loc_r2 = df_out['location'].iloc[1]
        assert actual_loc_r2 == expected_loc_r2, f"Second row expected '{expected_loc_r2}' but got '{actual_loc_r2}'"
        
        print("TEST SUCESSFULL: extract_geographic_features() works well on extracting geographic features.")

    def test_encode_categorical_features(self, sample_train_test_data):
        """
        Testing for encoding categorical features.
        This test checks NaN handling, unseen label handling, and feature list creation.
        """
        print("\n Starting to test: encode_categorical_features()")

        # 1. SETUP
        # Fixture 'sample_train_test_data' loaded from conftest.py
        engineer = FeatureEngineer()
        train_df, test_df = sample_train_test_data
        
        # Copy df to check immutability and add test cases
        train_input = train_df.copy()
        test_input = test_df.copy()
        
        # Take the categorical columns from conftest
        # Based on the function logic, it will encode all object/category columns
        # except DATE_COL and TARGET_COL
        # From conftest.py: 'id', 'city', 'country' are object columns.
        cols_to_encode = ['id', 'city', 'country']
        
        # Test case 1: Add NaN to test the 'MISSING' logic
        train_input.loc[0, 'city'] = np.nan
        
        # Test case 2: Add a new label in the test dataset (unseen label)
        test_input.loc[0, 'city'] = 'City_NEW'
        
        nan_placeholder = 'MISSING'

        # 2. ACTION
        train_enc, test_enc, feature_cols = engineer.encode_categorical_features(train_input, test_input)

        # 3. ASSERTION
        
        # 3.1. Checking return types
        print("Checking return types: ")
        assert isinstance(train_enc, pd.DataFrame)
        assert isinstance(test_enc, pd.DataFrame)
        assert isinstance(feature_cols, list)

        # 3.2. Checking immutability
        print("Checking immutability: ")
        assert pd.api.types.is_string_dtype(train_df['city']), "Original train_df was modified"
        assert pd.api.types.is_string_dtype(test_df['city']), "Original test_df was modified"
        assert pd.api.types.is_numeric_dtype(train_enc['city']), "Encoded train_enc is not numeric"
        assert pd.api.types.is_numeric_dtype(test_enc['city']), "Encoded test_enc is not numeric"

        # 3.3. Checking stored LabelEncoders
        print("Checking stored LabelEncoders: ")
        assert set(engineer.label_encoders.keys()) == set(cols_to_encode)

        # 3.4. Checking NaN and Unseen Label handling
        print("Checking NaN and Unseen Label handling: ")
        city_le = engineer.label_encoders['city']
        
        # Both 'MISSING' (from NaN) and 'City_NEW' (from test) must be included in the encoder
        assert nan_placeholder in city_le.classes_
        assert 'City_NEW' in city_le.classes_

        # Checking the encoded value for NaN
        nan_encoded_val = city_le.transform([nan_placeholder])[0]
        assert train_enc.loc[0, 'city'] == nan_encoded_val

        # Checking the encoded value for Unseen Label
        new_label_encoded_val = city_le.transform(['City_NEW'])[0]
        assert test_enc.loc[0, 'city'] == new_label_encoded_val

        # 3.5. Checking final feature_cols list
        print("Checking final feature_cols list: ")
        
        # Select all numerical cols from conftest
        expected_numeric_cols = ['feature1', 'feature2', 'feature3', 'site_latitude', 'site_longitude']
        # Add encoded cols
        expected_features = set(expected_numeric_cols + cols_to_encode)
        
        assert set(feature_cols) == expected_features
        assert set(engineer.feature_columns) == expected_features
        
        # Ensure TARGET_COL not in final feature_cols
        assert TARGET_COL not in feature_cols
        
        print("TEST SUCESSFULL: encode_categorical_features() works well.")

    def test_select_features_selectkbest(self, sample_X_y):
        """
        Testing for SelectKBest feature selection.
        This test uses the 'sample_X_y' fixture which provides clean, numeric data.
        """
        print("\n Starting to test: select_features_selectkbest()")

        # 1.SETUP
        engineer = FeatureEngineer()

        # Fixture 'sample_X_y' of (X_train, y_train) dropped na [.dropna()]
        X_train, y_train = sample_X_y

        # Simulate the state after running encode_categorical_features
        # select_k_best requires set self.feature_columns
        # The column names of X_train from the 'sample_X_y' fixture are the feature_columns
        original_feature_names = X_train.columns.tolist()
        engineer.feature_columns = original_feature_names
        
        n_total_features = len(original_feature_names) # (from conftest.py)

        # Suppose N_FEATURES_SELECTKBEST, we test with k=5)
        # We will pass k=5 into the function
        # Why k = 5? --> k can be other values, must be < 15 --> it works just for testing
        # As in our fuction and utils, we setup k = 15 for running the pipeline of this ML model in the reality
        k_to_select = 5

        # Ensure k < total features just for testing
        assert k_to_select < n_total_features, "Test setup error: k must be less than total features"

        # 2. ACTION
        # k=5
        # Use N_FEATURES_SELECTKBEST if it is set in the config, but the rounding logic is still the same.
        # Test the function logic with k=5.
        X_selected, selected_names, all_scores = engineer.select_features_selectkbest(
            X_train, y_train, k = k_to_select
        )

        # 3. ASSERTION
        print("Checking return types and shapes: ")
        assert isinstance(X_selected, np.ndarray)
        assert isinstance(selected_names, np.ndarray)
        assert isinstance(all_scores, np.ndarray)

        # Checking for dimension
        assert X_selected.shape[0] == X_train.shape[0]  # Number of rows
        assert X_selected.shape[1] == k_to_select       # Only k cols selected
        assert len(selected_names) == k_to_select       # k selcted_names
        assert len(all_scores) == n_total_features      # all_scores of total_features

        print("Checking stored state: ")
        # Checking stored state of features_engineer
        assert isinstance(engineer.feature_selector, SelectKBest)
        assert engineer.feature_selector.k == k_to_select   # k was saved
        assert len(engineer.selected_features) == k_to_select
        assert np.array_equal(engineer.selected_features, selected_names)   # Must be equal


        print("Checking content: ")
        # Check if the selected names are valid
        for name in selected_names:
            assert name in original_feature_names, f"The name '{name}' is not in the original list"
        
        # Check scores
        assert not np.isnan(all_scores).any(), "There must be no NA in the score"
        assert not np.isinf(all_scores).any(), "There must be no Inf in the score"

        print("TEST SUCESSFULL: select_features_selectkbest() works well.")

    def test_select_features_rfe(self, sample_X_y):
        """
        Testing for RFE feature selection.
        This test uses the 'sample_X_y' fixture which provides clean, numeric data.
        """
        print("\n Starting to test: select_features_rfe()")
        
        # 1. SETUP
        engineer = FeatureEngineer()
        
        # Fixture 'sample_X_y' of (X_train, y_train) dropped na [.dropna()]
        X_train, y_train = sample_X_y
        
        # Simulate the state after running encode_categorical_features
        original_feature_names = X_train.columns.tolist()
        engineer.feature_columns = original_feature_names
        
        n_total_features = len(original_feature_names)
        
        # Select 'n' for testing
        n_to_select = 5 
        assert n_to_select < n_total_features, "Test setup error: n must be less than total features"

        # 2. ACTION
        # Pass n_features=5 to override the default value (15) and config
        X_selected, selected_names, feature_rankings = engineer.select_features_rfe(
            X_train, y_train, n_features=n_to_select
        )

        # 3. ASSERTION
        print("Checking return types and shapes...")
        assert isinstance(X_selected, np.ndarray)
        assert isinstance(selected_names, np.ndarray)
        assert isinstance(feature_rankings, np.ndarray)

        # Checking for dimensions
        assert X_selected.shape[0] == X_train.shape[0]      # Number of rows
        assert X_selected.shape[1] == n_to_select           # n cols selected
        assert len(selected_names) == n_to_select           # n features' names
        assert len(feature_rankings) == n_total_features    # Ranking for ALL features

        print("Checking stored state: ")
        # Check the stored state
        assert isinstance(engineer.feature_selector, RFE)
        assert engineer.feature_selector.n_features_to_select == n_to_select
        assert len(engineer.selected_features) == n_to_select
        assert np.array_equal(engineer.selected_features, selected_names)

        print("Checking content (rankings): ")
        # Check ranking content
        # Selected features must have rank = 1
        # Features not selected must have rank > 1
        assert (feature_rankings == 1).sum() == n_to_select
        assert feature_rankings.min() == 1
        
        # Check if the selected names are valid
        for name in selected_names:
            assert name in original_feature_names, f"The name '{name}' is not in the original list"
        
        assert not np.isnan(feature_rankings).any(), "There must be no NA in the score"

        print("TEST SUCESSFULL: select_features_rfe() works well.")

def run_feature_engineer_tests():
    """
    Function to run all FeatureEngineer tests programmatically.
    """
    import pytest
    
    result = pytest.main([__file__, "-v", "--tb=short"])
    
    if result == 0:
        print("All FeatureEngineer tests passed!")
        return True
    else:
        print("Some FeatureEngineer tests failed!")
        return False


if __name__ == "__main__":
    run_feature_engineer_tests()