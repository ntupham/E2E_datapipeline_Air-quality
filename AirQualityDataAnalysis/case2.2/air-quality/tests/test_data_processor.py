# tests/test_data_processor.py

import argparse
import sys
import os
import pytest
import pandas as pd
import numpy as np

# 1. Guide Python to find the project's root directory
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 2. Import DataProcessor
from src.pipeline.data_processor import DataProcessor
from src.utils.config import TARGET_COL, CITY_COL, DATE_COL
from src.utils.config import MISSING_THRESHOLD, N_SPLITS

class Test_DataProcessor:

    """DataProcessor technical validation testing."""
    
    @pytest.fixture
    def processor(self):
        """Returns a standard DataProcessor instance for logic testing."""
        return DataProcessor()

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        # Create realistic sample data
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        cities = ['CityA', 'CityB', 'CityC', 'CityD']
        
        data = []
        for i, date in enumerate(dates):
            for city in cities:
                data.append({
                    'id': f'id_{len(data):06d}_{city.lower()}',
                    'date': date,
                    'city': city,
                    'pm2_5': np.random.normal(25, 10),
                    'feature1': np.random.normal(0, 1),
                    'feature2': np.random.normal(10, 5),
                    'site_latitude': np.random.uniform(-10, 10),
                    'site_longitude': np.random.uniform(-10, 10),
                    'country': f'Country_{city[-1]}'
                })
        
        df = pd.DataFrame(data)
        
        # Introduce some missing values for testing
        df.loc[0:10, 'feature1'] = np.nan
        df.loc[50:60, 'feature2'] = np.nan
        df.loc[5:8, 'pm2_5'] = np.nan # This is TARGET_COL
        
        # Introduce high missing column
        df['high_missing_feat'] = np.nan
        df.loc[0:10, 'high_missing_feat'] = 1 # Less than threshold
        
        return df
    
    @pytest.fixture
    def processor_with_data(self, sample_data, tmp_path, monkeypatch):
        """Create DataProcessor with sample data files."""
        
        # Create temporary data files
        train_data = sample_data.iloc[:300].copy()
        test_data = sample_data.iloc[300:].copy()
        
        # Remove target from test data (realistic scenario)
        if TARGET_COL in test_data.columns:
            test_data = test_data.drop(columns=[TARGET_COL])
        
        # Save to temporary files
        train_path = tmp_path / "train.csv"
        test_path = tmp_path / "test.csv"
        
        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)
        
        # Patch the config module properly using monkeypatch
        monkeypatch.setattr('src.utils.config.DATA_PATH', str(tmp_path))
        monkeypatch.setattr('src.utils.config.TRAIN_DATA', "train.csv")
        monkeypatch.setattr('src.utils.config.TEST_DATA', "test.csv")
        
        # Create processor after patching
        processor = DataProcessor()
        return processor

    def test_data_loader(self, processor_with_data):
        """Testing for load_data."""
        print("\n Starting to test: load_data()")

        # Recall method and save results
        # This uses the 'processor_with_data' fixture which has patched paths
        train_df, test_df = processor_with_data.load_data()
        
        # Checking 1st conditions
        print("Checking returned resluts")
        assert train_df is not None, "Train DataFrame cannot be None."
        assert isinstance(train_df, pd.DataFrame), "Train data must be DataFrame."
        assert not train_df.empty, "Train DataFrame cannot contain nothing."
        
        assert test_df is not None, "Test DataFrame cannot be None."
        assert isinstance(test_df, pd.DataFrame), "Test data must be DataFrame."
        
        print("TEST SUCESSFULL: load_data() functions well.")

    def test_forward_back_fill(self, processor, sample_data):
        """Testing for forward_back_fill."""
        print("\n Starting to test forward_back_fill()")
        
        # Prerequisite: Get data from fixture
        train_df = sample_data.copy()
        
        # The columns needed to be filled in are missing (use vars from the config)
        cols_to_fill = [TARGET_COL] 

        # Record the number of missing values BEFORE processing
        nan_before = train_df[cols_to_fill].isnull().sum().sum()
        print(f"The number of missing values in column '{TARGET_COL}' BEFORE processing: {nan_before}")
        
        # Method needed to test (using the 'processor' fixture)
        filled_df = processor.forward_back_fill(train_df, cols_to_fill, CITY_COL, DATE_COL)
        
        # Record the number of missing values AFTER processing
        nan_after = filled_df[cols_to_fill].isnull().sum().sum()
        print(f"The number of missing values AFTER processing: {nan_after}")

        # Checking results
        assert nan_after == 0, "There are still missing values after running forward_back_fill."
        if nan_before > 0:
            assert nan_before > nan_after, "The number of missing values has not decreased."

        print("TEST SUCESSFULL: forward_back_fill() functions well.")
    
    def test_handle_missing_values(self, processor, sample_data):
        """Testing for handle_missing_values."""
        print("\n Starting to test: handle_missing_values()")

        # Prerequisite: Create independent data for this test
        train_df = sample_data.iloc[:300].copy()
        test_df = sample_data.iloc[300:].copy()
        if TARGET_COL in test_df.columns:
            test_df = test_df.drop(columns=[TARGET_COL])
        
        # Keep a copy of the original test_df for comparison
        original_test_df = test_df.copy()

        # Testing method
        processed_train, processed_test = processor.handle_missing_values(
            train_df.copy(), test_df.copy() # Using .copy() to avoid impact on raw data for other tests
        )

        # TRAINING DATA
        print("Checking on Training Dataset")
        train_nans = processed_train[TARGET_COL].isnull().sum()
        assert train_nans == 0, f"There are {train_nans} missing values in the column '{TARGET_COL}' of training data."
        
        # TESTING DATA
        print("Checking on Testing Data")
        # Just need to ensure we have the non-error Testing df
        assert isinstance(processed_test, pd.DataFrame), "The result returned for the test set is not a DataFrame."
        # Since no column was processed, it must be identical to the original version.
        assert processed_test.equals(original_test_df), "The testing data has been changed unexpectedly."

        print("TEST SUCESSFUL: handle_missing_values() functions well for both train and test data.")
        
    def test_drop_high_missing_columns(self, processor, sample_data):
        """
        Testing drop_high_missing_columns() method
        """
        print("\n Starting to test drop_high_missing_columns()")

        # Prerequisite: Create data for this test
        train_df = sample_data.copy()
        test_df = sample_data.iloc[300:].copy()
        if TARGET_COL in test_df.columns:
            test_df = test_df.drop(columns=[TARGET_COL])
        
        # Calculate missing_ratios
        missing_ratios = train_df.isnull().sum() / len(train_df)
        expected_cols_to_drop = missing_ratios[missing_ratios > MISSING_THRESHOLD].index.tolist()
        
        # Our sample data should have 'high_missing_feat' as the one to drop
        assert 'high_missing_feat' in expected_cols_to_drop, "Test setup error: 'high_missing_feat' was not high missing"

        print(f"Based on training dataset, expected dropped columns (threshold > {MISSING_THRESHOLD*100}%): {expected_cols_to_drop or 'No column'}")
        
        initial_train_cols = set(train_df.columns)
        initial_test_cols = set(test_df.columns)

        # 2. Testing method
        cleaned_train, cleaned_test = processor.drop_high_missing_columns(
            train_df.copy(), test_df.copy()
        )
        
        # 3. VERIFICATION
        print("Checking on processed DataFrame")
        final_train_cols = set(cleaned_train.columns)
        final_test_cols = set(cleaned_test.columns)

        # dropped cols in training dataset
        dropped_train_cols = initial_train_cols - final_train_cols
        
        # Comparing reality vs expectation
        assert set(expected_cols_to_drop) == dropped_train_cols, "Removed columns don't matching with the expectation"
        
        # Ensure others related columns removed
        expected_dropped_in_test = set(expected_cols_to_drop) - {TARGET_COL}
        dropped_test_cols = initial_test_cols - final_test_cols
        assert expected_dropped_in_test == dropped_test_cols, "Testing data does not match with training data"

        print("TEST SUCESSFULL: drop_high_missing_columns() functions well on the loaded data.")

    def test_create_geographic_fold(self, processor, sample_data):
        """
        Testing create_geographic_fold method
        """
        print("\n Starting to test create_geographic_folds()")
        
        # 1. SETUP
        train_df = sample_data.copy()

        # 2. EXECUTION
        folder_df = processor.create_geographic_folds(train_df)

        # 3. VERIFICATION
        print("Checking result ...")

        # 3.1. 'fold' column created
        assert 'fold' in folder_df.columns, "Column 'fold' is not created"

        # 3.2. Not missing any rows
        assert (folder_df['fold'] == -1).sum() == 0, "At least 1 missing row"

        # 3.3. Exact fold number
        fold_count = folder_df['fold'].nunique()
        assert fold_count == N_SPLITS, f"The number of folds in reality ({fold_count}) is not matched with {N_SPLITS})"

        # 3.4. Ensure each fold just contains 1 specific city
        city_fold_counts = folder_df.groupby(CITY_COL)['fold'].nunique()
        assert (city_fold_counts == 1).all(), "Logic error: 1 city is splitted for at least 2 folds"

        print("TEST SUCESSFULL: create_geographic_folds() works well.")

def run_dataprocessor_tests():
    """
    Function to run all DataProcessor tests programmatically.
    Useful for quick validation during development.
    """
    import pytest
    
    # Run tests with verbose output
    result = pytest.main([__file__, "-v", "--tb=short"])
    
    if result == 0:
        print("All DataProcessor tests passed!")
        return True
    else:
        print("Some DataProcessor tests failed!")
        return False


if __name__ == "__main__":
    # Allow running tests directly
    run_dataprocessor_tests()