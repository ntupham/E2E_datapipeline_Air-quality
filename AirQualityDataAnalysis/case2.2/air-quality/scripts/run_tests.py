# # scripts/run_tests.py

# import argparse
# import sys
# import os
# import pandas as pd
# import numpy as np

# # 1. Guide Python to find the project's root directory - importing from 'src' and 'utils'
# project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.insert(0, project_root)

# # 2. Import DataProcessor from src/pipeline/data_processor
# from src.pipeline.data_processor import DataProcessor
# from src.utils.config import TARGET_COL, CITY_COL, DATE_COL
# from src.utils.config import MISSING_THRESHOLD, N_SPLITS

# class Test_Runner:
#     def __init__(self):
#         """Init Test Runner"""
#         print("Init Test")
#         self.processor = DataProcessor()
#         self.train_df = None
#         self.test_df = None

#     def test_data_loader(self):
#         """Testing for load_data."""
#         print("\n Starting to test: load_data()")
#         try:
#             # Recall method and save results into instance of test class
#             self.train_df, self.test_df = self.processor.load_data()
            
#             # Checking 1st conditions
#             print("Checking returned resluts")
#             assert self.train_df is not None, "Train DataFrame cannot be None."
#             assert isinstance(self.train_df, pd.DataFrame), "Train data must be DataFrame."
#             assert not self.train_df.empty, "Train DataFrame cannot contain nothing."
            
#             assert self.test_df is not None, "Test DataFrame cannot be None."
#             assert isinstance(self.test_df, pd.DataFrame), "Test data must be DataFrame."
            
#             print("TEST SUCESSFULL: load_data() functions well.")
            
#         except Exception as e:
#             print(f"TEST FAILED: Errors occur - {e}")
#             import traceback
#             traceback.print_exc()

#     def test_forward_back_fill(self):
#         """Testing for forward_back_fill."""
#         print("\n Starting to test forward_back_fill()")
#         try:
#             # Prerequisite: The data must be loaded in advance
#             assert self.train_df is not None, "Data has not been loaded. You need to run test_data_loader() first."
            
#             # The columns needed to be filled in are missing (use vars from the config)
#             cols_to_fill = [TARGET_COL] 

#             # Record the number of missing values BEFORE processing
#             nan_before = self.train_df[cols_to_fill].isnull().sum().sum()
#             print(f"The number of missing values in column '{TARGET_COL}' BEFORE processing: {nan_before}")
            
#             # Method needed to test
#             filled_df = self.processor.forward_back_fill(self.train_df, cols_to_fill, CITY_COL, DATE_COL)
            
#             # Record the number of missing values AFTER processing
#             nan_after = filled_df[cols_to_fill].isnull().sum().sum()
#             print(f"The number of missing values AFTER processing: {nan_after}")

#             # Checking results
#             assert nan_after == 0, "There are still missing values after running forward_back_fill."
#             if nan_before > 0:
#                 assert nan_before > nan_after, "The number of missing values has not decreased."

#             print("TEST SUCESSFULL: forward_back_fill() functions well.")
            
#         except Exception as e:
#             print(f"TEST FAILED: Errors occur - {e}")
#             import traceback
#             traceback.print_exc()
    
#     def test_handle_missing_values(self):
#         """Testing for handle_missing_values."""
#         print("\n Starting to test: handle_missing_values()")
#         try:
#             # Prerequisite: The data must be loaded
#             assert self.train_df is not None, "Training Data has not been loaded."
#             assert self.test_df is not None, "Testing Data has not been loaded."
            
#             # Testing method
#             processed_train, processed_test = self.processor.handle_missing_values(
#                 self.train_df.copy(), self.test_df.copy() # Using .copy() to avoid impact on raw data for other tests
#             )

#             # TRAINING DATA
#             print("Checking on Training Dataset")
#             train_nans = processed_train[TARGET_COL].isnull().sum()
#             assert train_nans == 0, f"There are {train_nans} missing values in the column '{TARGET_COL}' of training data."
            
#             # TESTING DATA
#             print("Checking on Testing Data")
#             # Just need to ensure we have the non-error Testing df
#             assert isinstance(processed_test, pd.DataFrame), "The result returned for the test set is not a DataFrame."
#             # Since no column was processed, it must be identical to the original version.
#             assert processed_test.equals(self.test_df), "The testing data has been changed unexpectedly."

#             print("TEST SUCESSFUL: handle_missing_values() functions well for both train and test data.")
            
#         except Exception as e:
#             print(f"TEST FAILED: Errors occured - {e}")
#             import traceback
#             traceback.print_exc()

#     def test_drop_high_missing_columns(self):
#         """
#         Testing drop_high_missing_columns() method
#         """
#         print("\n Starting to test drop_high_missing_columns()")
#         try:
#             # Prerequisite: The data must be loaded
#             assert self.train_df is not None, "Training Data has not been loaded."
            
#             # Calculate missing_ratios
#             missing_ratios = self.train_df.isnull().sum() / len(self.train_df)
#             expected_cols_to_drop = missing_ratios[missing_ratios > MISSING_THRESHOLD].index.tolist()
            
#             print(f"Based on training dataset, expected dropped columns (threshold > {MISSING_THRESHOLD*100}%): {expected_cols_to_drop or 'No column'}")
            
#             initial_train_cols = set(self.train_df.columns)
#             initial_test_cols = set(self.test_df.columns)

#             # 2. Testing method
#             cleaned_train, cleaned_test = self.processor.drop_high_missing_columns(
#                 self.train_df.copy(), self.test_df.copy()
#             )
            
#             # 3. VERIFICATION
#             print("Checking on processed DataFrame")
#             final_train_cols = set(cleaned_train.columns)
#             final_test_cols = set(cleaned_test.columns)

#             # dropped cols in training dataset
#             dropped_train_cols = initial_train_cols - final_train_cols
            
#             # Comparing reality vs expectation
#             assert set(expected_cols_to_drop) == dropped_train_cols, "Removed columns don't matching with the expectation"
            
#             # Ensure others related columns removed
#             expected_dropped_in_test = set(expected_cols_to_drop) - {TARGET_COL}
#             dropped_test_cols = initial_test_cols - final_test_cols
#             assert expected_dropped_in_test == dropped_test_cols, "Testing data does not match with training dtaaa"

#             print("TEST SUCESSFULL: drop_high_missing_columns() functions well on the loaded data.")

#         except Exception as e:
#             print(f"TEST FAILED: Errors occured - {e}")
#             import traceback
#             traceback.print_exc()

#     def test_create_geographic_fold(self):
#         """
#         Testing create_geographic_fold method
#         """
#         try:
#             # 1. SETUP
#             assert self.train_df is not None, "Training Data has not been loaded."

#             # 2. EXECUTION
#             folder_df = self.processor.create_geographic_folds(self.train_df.copy())

#             # 3. VERIFICATION
#             print("Checking result ...")

#             # 3.1. 'fold' column created
#             assert 'fold' in folder_df.columns, "Column 'fold' is not created"

#             # 3.2. Not missing any rows
#             assert (folder_df['fold'] == -1).sum() == 0, "At least 1 missing row"

#             # 3.3. Exact fold number
#             fold_count = folder_df['fold'].nunique()
#             assert fold_count == N_SPLITS, f"The number of folds in reality ({fold_count}) is not matched with {N_SPLITS})"

#             # 3.4. Ensure each fold just contains 1 specific city
#             city_fold_counts = folder_df.groupby(CITY_COL)['fold'].nunique()
#             assert (city_fold_counts == 1).all(), "Logic error: 1 city is splitted for at least 2 folds"

#             print("TEST SUCESSFULL: create_geographic_fold() works well.")

        
#         except Exception as e:
#             print(f"TEST FAILED: Errors occured - {e}")
#             import traceback
#             traceback.print_exc()


# def main():
#     """
#     The main function to read parameters from the command line and the corresponding test function.
#     """
#     parser = argparse.ArgumentParser(description = "Run tests for specific modules.")
#     parser.add_argument("--module", type=str, required=True, help="Module to be tested")
#     args = parser.parse_args()

#     if args.module == "data_processor":
#         tester = Test_Runner()

#         tester.test_data_loader()
#         tester.test_forward_back_fill()
#         tester.test_handle_missing_values()
#         tester.test_handle_missing_values()
#         tester.test_create_geographic_fold()

#     else:
#         print(f"No test cases found for the module: '{args.module}'")

# # Run main
# if __name__ == "__main__":
#     main()