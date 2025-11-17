"""
Data preprocessing module for Air Quality ML Pipeline.

This module handles data loading, cleaning, and preprocessing.
Handles time-series data with geographical groupings properly.
"""

import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer  

from utils.config import DATA_PATH, TRAIN_FILE, TEST_FILE, MISSING_THRESHOLD
from utils.config import N_SPLITS, TARGET_COL, CITY_COL, DATE_COL
from utils.logger import get_logger


class DataProcessor:
    """
    Data processor for air quality datasets.
    
    Handles loading, cleaning, and preprocessing of air quality data
    with special attention to temporal and geographic characteristics.
    """
    
    def __init__(self):
        """Initialize the data processor."""
        self.train_data = None
        self.test_data = None
    
    def load_data(self):
        """
        Load training and test datasets from CSV files.
        
        Returns:
            Tuple of (train_df, test_df)
        """
        logger = get_logger()
        logger.substep("Loading Data")
        
        # TODO Load training and test data using DATA_PATH and file names defined in config
        self.train_data = pd.read_csv(f"{DATA_PATH}/{TRAIN_FILE}")
        self.test_data = pd.read_csv(f"{DATA_PATH}/{TEST_FILE}")
        
        # Logging
        with logger.indent():
            logger.dataframe_info(self.train_data, "Training data")
            logger.dataframe_info(self.test_data, "Test data")
        
        logger.success("Data loading completed")
        return self.train_data.copy(), self.test_data.copy()
    
    def forward_back_fill(self, df, cols, group_col, date_col):
        """
        Fill missing values using forward and backward fill within each group.
        
        For time-series data, uses temporal relationships within geographic groups.

        Parameters:
        - df: DataFrame to process
        - cols: List of columns to fill
        - group_col: Column to group by (e.g., 'city')
        - date_col: Date column for sorting

        Returns:
        - DataFrame with missing values filled
        """
        logger = get_logger()
        logger.info(f"Applying grouped forward/backward fill to {len(cols)} columns...")
        
        # TODO Sort by group and date to ensure proper temporal order
        df = df.sort_values(by=[group_col, date_col])

        # TODO Apply forward fill then backward fill for each col within each group
        for col in cols:
            if col in sorted_df.columns: # Safety check
                sorted_df[col] = sorted_df.groupby(group_col)[col].ffill().bfill()

        return sorted_df
    
    def handle_missing_values(self, train_df, test_df):
        """
        Handle missing values using a robust 2-step process.
        
        1. Temporal Fill: Uses ffill/bfill grouped by city.
        2. Global Fill: Uses SimpleImputer for any remaining NaNs.
        
        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame
            
        Returns:
            Tuple of (train_processed, test_processed)
        """
        logger = get_logger()
        logger.substep("Handling Missing Values")

        logger.info(f"Train columns: {train_df.columns.tolist()}")
        logger.info(f"Test columns: {test_df.columns.tolist()}")

        # TODO Check initial missing values
        initial_missing_train = train_df.isnull().sum().sum()
        initial_missing_test = test_df.isnull().sum().sum()

        # TODO Make copies to avoid modifying originals
        train = train_df.copy()
        test = test_df.copy()

        exclude_cols = [CITY_COL, DATE_COL]
        
        # Get numeric columns for train and test separately
        train_numeric_cols = train.select_dtypes(include=['float64', 'int64']).columns.tolist()
        train_numeric_cols = [col for col in train_numeric_cols if col not in exclude_cols]
        
        test_numeric_cols = test.select_dtypes(include=['float64', 'int64']).columns.tolist()
        test_numeric_cols = [col for col in test_numeric_cols if col not in exclude_cols]
        
        # --- Step 1: Temporal (Grouped) Imputation ---
        # Define columns to fill (all except keys)
        cols_to_fill_train = train.columns.difference([CITY_COL, DATE_COL, 'folds', TARGET_COL]).tolist()
        cols_to_fill_test = test.columns.difference([CITY_COL, DATE_COL]).tolist()
        
        # Also fill the target column in train, but separately
        if TARGET_COL in train.columns:
            train = self.forward_back_fill(train, [TARGET_COL], CITY_COL, DATE_COL)

        logger.info("Applying Step 1: Grouped ffill/bfill...")
        train = self.forward_back_fill(train, cols_to_fill_train, CITY_COL, DATE_COL)
        test = self.forward_back_fill(test, cols_to_fill_test, CITY_COL, DATE_COL)

        # --- Step 2: Global "Catch-all" Imputation ---
        logger.info("Applying Step 2: Global median imputation for remaining NaNs...")
        
        # Define numeric features to impute (all numeric columns except target/folds)
        numeric_features = train.select_dtypes(include=np.number).columns.difference([TARGET_COL, 'folds']).tolist()
        
        # Ensure test features match train features
        numeric_features_test = [col for col in numeric_features if col in test.columns]

        # Create and fit imputer ONLY on training data
        imputer = SimpleImputer(strategy="median")
        imputer.fit(train[numeric_features])
        
        # Transform train and test
        train[numeric_features] = imputer.transform(train[numeric_features])
        test[numeric_features_test] = imputer.transform(test[numeric_features_test])
        
        # TODO Check remaining missing values
        final_missing_train = train.isnull().sum().sum()
        final_missing_test = test.isnull().sum().sum()

        # Logging
        with logger.indent():
            logger.info(f"Remaining missing values - Train: {final_missing_train}, Test: {final_missing_test}")
        
        if final_missing_train > 0 or final_missing_test > 0:
            logger.warning("Some missing values remain after imputation")
        else:
            logger.success("All missing values successfully handled")
        
        return train, test
    
    def drop_high_missing_columns(self, train_df, test_df):
        """
        Drop columns with more than MISSING_THRESHOLD proportion of missing data.
        
        Analyzes missing data patterns in training set and applies the same
        column drops to both training and test sets.
        
        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame
            
        Returns:
            Tuple of (train_cleaned, test_cleaned)
        """
        logger = get_logger()
        logger.substep("Dropping High Missing Columns")
        
        # TODO Find columns to drop based on training data
        threshold = MISSING_THRESHOLD
        drop_cols = train_df.isnull().mean()[train_df.isnull().mean() > threshold].index.tolist()

        if len(drop_cols) > 0:
            # Logging
            with logger.indent():
                logger.info(f"Dropping {len(drop_cols)} columns with >{threshold*100}% missing data:")
                for col in drop_cols:
                    missing_pct = (train_df[col].isnull().sum() / len(train_df)) * 100
                    logger.info(f"  - {col}: {missing_pct:.1f}% missing")

            # TODO Drop from both datasets
            train = train_df.drop(columns=drop_cols)
            test = test_df.drop(columns=drop_cols, errors='ignore') # errors='ignore' is robust
            
        else:
            # TODO Copy original data if no columns to drop in order to maintain consistency with drop logic
            train = train_df.copy()
            test = test_df.copy()

            # Logging
            logger.success("No columns exceed missing data threshold")


        with logger.indent():
            logger.data_info(f"Remaining columns in train: {train.shape[1]}")
            logger.data_info(f"Remaining columns in test: {test.shape[1]}")
        
        return train, test
    
    def create_geographic_folds(self, df):
        """
        Create cross-validation folds based on geographic grouping.
        
        Uses GroupKFold to ensure entire cities are in training OR validation,
        never both, preventing data leakage.
        
        Args:
            df: DataFrame with city column
            
        Returns:
            DataFrame with 'folds' column added
        """
        logger = get_logger()
        logger.substep("Creating Geographic Folds")
        
        if CITY_COL not in df.columns:
            raise ValueError(f"City column '{CITY_COL}' not found in data")
        
        # TODO Copy the DataFrame to avoid modifying the original
        df_with_folds = df.copy()
        
        # TODO Create city-based folds using GroupKFold and N_SPLITS configured in utils/config.py
        gkf = GroupKFold(n_splits=N_SPLITS)
        
        # Initialize folds column
        df_with_folds['folds'] = -1

        for fold, (train_idx, val_idx) in enumerate(gkf.split(df_with_folds, groups=df_with_folds[CITY_COL]), 1):
            df_with_folds.loc[val_idx, 'folds'] = fold

        # Convert to integer type for easier handling
        df_with_folds['folds'] = df_with_folds['folds'].astype(int)
        
        # Logging
        with logger.indent():
            logger.info("Fold distribution by city:")
            fold_dist = df_with_folds.groupby(['folds', CITY_COL]).size().reset_index(name='count')
            for fold in sorted(df_with_folds['folds'].unique()):
                cities = fold_dist[fold_dist['folds'] == fold][CITY_COL].tolist()
                total_samples = fold_dist[fold_dist['folds'] == fold]['count'].sum()
                logger.info(f"  Fold {fold}: {cities} ({total_samples} samples)")
        
        logger.success("Geographic folds created")
        return df_with_folds
    
    def preprocess_data(self, handle_missing=True, drop_high_missing=True, create_folds=True):
        """
        Complete preprocessing pipeline for air quality data.
        
        Args:
            handle_missing: Whether to handle missing values
            drop_high_missing: Whether to drop high missing columns
            create_folds: Whether to create CV folds (training data only)
            
        Returns:
            Tuple of (processed_train_df, processed_test_df)
        """
        if self.train_data is None or self.test_data is None:
            raise ValueError("Data must be loaded first. Call load_data()")
        
        logger = get_logger()
        logger.substep("Starting preprocessing pipeline...")
        
        # Work with copies
        train_processed = self.train_data.copy()
        test_processed = self.test_data.copy()
        
        # Step 1: Drop high missing columns
        if drop_high_missing:
            train_processed, test_processed = self.drop_high_missing_columns(train_processed, test_processed)
        
        # Step 2: Handle missing values
        if handle_missing:
            train_processed, test_processed = self.handle_missing_values(train_processed, test_processed)
        
        # Step 3: Create folds (training data only)
        if create_folds:
            train_processed = self.create_geographic_folds(train_processed)
        
        # Logging
        logger.success("Preprocessing pipeline completed")
        
        return train_processed, test_processed
    
    def load_and_preprocess(self, **preprocessing_kwargs):
        """
        Convenience method to load and preprocess data in one step.
        
        Args:
            **preprocessing_kwargs: Arguments for preprocess_data()
            
        Returns:
            Tuple of (processed_train_df, processed_test_df)
        """
        self.load_data()
        return self.preprocess_data(**preprocessing_kwargs)