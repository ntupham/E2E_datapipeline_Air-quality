"""
Feature engineering module for Air Quality ML Pipeline.

This module handles feature extraction and selection.
Students need to complete the TODO sections.
"""

# src/pipeline/feature_engineer.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.linear_model import LinearRegression

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import (
    TEMPORAL_FEATURES, N_FEATURES_SELECTKBEST, N_FEATURES_RFE,
    DATE_COL, LATITUDE_COL, LONGITUDE_COL, TARGET_COL
)
from utils.logger import get_logger, LogLevel

# TODO Import MLflow (Workshop 4)
import mlflow

class FeatureEngineer:
    """
    Feature engineer for air quality prediction.
    
    Handles temporal feature extraction, geographic feature creation,
    categorical encoding, and feature selection.
    """
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.feature_columns = None
        self.label_encoders = {}
        self.feature_selector = None
        self.selected_features = None
    
    def extract_temporal_features(self, df):
        """
        Extract temporal features from datetime column.
        
        Air quality varies with seasonal changes, weekly patterns,
        and daily cycles. These features help models understand when
        pollution levels are typically higher or lower.
        
        Args:
            df: DataFrame with date column
            
        Returns:
            DataFrame with additional temporal features
        """
        logger = get_logger()
        logger.substep("Extracting Temporal Features")
        
        # TODO Copy the DataFrame into df_features to avoid modifying the original
        df_features = df.copy()
        
        # TODO Ensure the date column is datetime type for proper extraction
        try:
            df_features[DATE_COL] = pd.to_datetime(df_features[DATE_COL])
        except KeyError:
            logger.error(f"Date column '{DATE_COL}' not found in DataFrame.")
            raise
        except Exception as e:
            logger.error(f"Error converting date column: {e}")
            raise

        # TODO Extract basic temporal components that affect air quality
        df_features['year'] = df_features[DATE_COL].dt.year
        df_features['month'] = df_features[DATE_COL].dt.month
        df_features['week'] = df_features[DATE_COL].dt.isocalendar().week
        df_features['day'] = df_features[DATE_COL].dt.day
        df_features['dayofweek'] = df_features[DATE_COL].dt.dayofweek
        df_features['quarter'] = df_features[DATE_COL].dt.quarter
        df_features['dayofyear'] = df_features[DATE_COL].dt.dayofyear

        # Logging
        logger.success("Temporal features extracted")

        return df_features
    
    def extract_geographic_features(self, df):
        """
        Extract geographic features from coordinate data.
        
        Different monitoring locations have unique pollution characteristics
        based on their surroundings. This creates location identifiers to
        help models learn location-specific patterns.
        
        Args:
            df: DataFrame with latitude and longitude columns
            
        Returns:
            DataFrame with additional geographic features
        """
        logger = get_logger()
        logger.substep("Extracting Geographic Features")
        
        # TODO Copy the DataFrame into df_features to avoid modifying the original
        df_features = df.copy()
        
        # TODO Create a unique location identifier by combining coordinates
        # This allows the model to learn location-specific patterns
        try:
            precision = 6
            lat_str = df_features[LATITUDE_COL].round(precision).astype(str)
            long_str = df_features[LONGITUDE_COL].round(precision).astype(str)
            df_features['location'] = lat_str + '_' + long_str
        except KeyError as e:
            logger.error(f"Missing coordinate column: {e}. Needed {LATITUDE_COL}, {LONGITUDE_COL}")
            raise

        # Logging
        n_locations = df_features['location'].nunique()
        logger.success(f"Created location identifiers for {n_locations} unique locations")
        
        return df_features
    
    def encode_categorical_features(self, train_df, test_df, categorical_columns=None):
        """
        Encode categorical features for machine learning models.
        
        Machine learning algorithms require numerical inputs. This converts
        categorical variables to numerical format while ensuring consistency
        between training and test datasets.
        
        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame  
            categorical_columns: List of columns to encode (auto-detect if None)
            
        Returns:
            Tuple of (encoded_train_df, encoded_test_df)
        """
        logger = get_logger()
        logger.substep("Encoding Categorical Features")
        
        # TODO Combine datasets to ensure consistent encoding across train/test
        # This prevents issues where test set has categories not seen in training
        train_encoded = train_df.copy()
        test_encoded = test_df.copy()

        # TODO Initialize label encoder for consistent categorical-to-numerical conversion
        self.label_encoders = {}
        nan_placeholder = 'MISSING'

        # TODO Identify categorical columns that need encoding
        # These are high-cardinality categories (many unique values)
        if categorical_columns is None:
            categorical_cols = train_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
            # Exclude cols not feature
            cols_to_exclude = [DATE_COL, TARGET_COL, 'id'] 
            categorical_cols = [col for col in categorical_cols if col not in cols_to_exclude and col in test_encoded.columns]
        else:
            categorical_cols = categorical_columns

        if not categorical_cols:
            logger.info("No categorical features found or specified to encode.")
            return train_encoded, test_encoded
        
        with logger.indent():
            logger.info(f"Found categorical features to encode: {categorical_cols}")

        # TODO Apply label encoding: convert each unique category to a unique integer
        for col in categorical_cols:
            # Solving NA
            train_encoded[col] = train_encoded[col].fillna(nan_placeholder)
            test_encoded[col] = test_encoded[col].fillna(nan_placeholder)

        # TODO Split back into separate train and test datasets
        all_categories = pd.concat([train_encoded[col], test_encoded[col]]).unique()

        le = LabelEncoder()
        le.fit(all_categories)

        train_encoded[col] = le.transform(train_encoded[col])
        test_encoded[col] = le.transform(test_encoded[col])
        self.label_encoders[col] = le
        
        # Logging
        logger.success("Categorical encoding completed")

        return train_encoded, test_encoded
    
    def select_features_selectkbest(self, X, y, k=15):
        """
        Select features using SelectKBest with f_regression.
        
        Args:
            X: Feature matrix
            y: Target variable
            k: Number of features to select
            
        Returns:
            List of selected feature names
        """
        logger = get_logger()
        logger.substep("Feature Selection - SelectKBest")

        feature_names = np.array(X.columns)
        n_features_available = len(feature_names)

        actual_k = k
        if k == 15 and N_FEATURES_SELECTKBEST is not None:
            actual_k = N_FEATURES_SELECTKBEST
            with logger.indent():
                logger.info(f"Using k={actual_k} from config (N_FEATURES_SELECTKBEST).")

        if actual_k > n_features_available:
            logger.warning(f"k={actual_k} > available features ({n_features_available}). Using k={n_features_available}.")
            actual_k = n_features_available
        
        logger = get_logger()
        logger.info("Imputing remaining NaNs with 0 before SelectKBest fit.")
        X_imputed = X.fillna(0)

        # TODO Initialize and fit the selector
        selector_kbest = SelectKBest(score_func=f_regression, k=actual_k)
        try:
            selector_kbest.fit(X_imputed, y)
        except ValueError as e:
            logger.error(f"CRITICAL ERROR fitting SelectKBest: {e}")
            logger.error("Ensure data is cleaned (no NaN/Inf) before feature selection.")
            raise e

        # TODO Get selected feature names and their scores
        scores = selector_kbest.scores_
        selected_mask = selector_kbest.get_support()
        selected_features_kbest = feature_names[selected_mask]

        # TODO Create a summary DataFrame for selected features only
        selected_df = pd.DataFrame({
            'Feature': feature_names,
            'Score': scores
        }).sort_values(by='Score', ascending=False)
        selected_df = selected_df[selected_df['Feature'].isin(selected_features_kbest)]

        # Logging
        logger.info(f"Top {k} features selected by SelectKBest:", LogLevel.NORMAL)
        if logger.level >= LogLevel.NORMAL:
            print(selected_df)
        
        # Store selector and features
        self.feature_selector = selector_kbest
        self.selected_features = selected_features_kbest.tolist()
        
        return selected_features_kbest.tolist()
    
    def select_features_rfe(self, X, y, rfe_features=15):
        """
        Select features using Recursive Feature Elimination.
        
        Args:
            X: Feature matrix
            y: Target variable
            rfe_features: Number of features to select
            
        Returns:
            List of selected feature names
        """
        logger = get_logger()
        logger.substep("Feature Selection - RFE")

        feature_names = np.array(X.columns)
        n_features_available = len(feature_names)

        actual_n = rfe_features
        if rfe_features == 15 and N_FEATURES_RFE is not None:
            actual_n = N_FEATURES_RFE
            with logger.indent():
                logger.info(f"Using n_features={actual_n} from config (N_FEATURES_RFE).")

        if actual_n > n_features_available:
            logger.warning(f"n_features={actual_n} > available features ({n_features_available}). Using n={n_features_available}.")
            actual_n = n_features_available

        logger = get_logger()
        logger.info("Imputing remaining NaNs with 0 before RFE fit.")
        X_imputed = X.fillna(0)
        
        # TODO Initialize RFE with LinearRegression as the estimator
        estimator = LinearRegression()
        selector_rfe = RFE(estimator, n_features_to_select=actual_n, step=1)

        # TODO Fit RFE and transform features
        try:
            selector_rfe.fit(X_imputed, y)
        except ValueError as e:
            logger.error(f"CRITICAL ERROR fitting RFE: {e}")
            logger.error("Ensure data is cleaned (no NaN/Inf) before feature selection.")
            raise e

        # TODO Get selected features and their rankings
        selected_mask = selector_rfe.support_
        selected_features_rfe = feature_names[selected_mask]

        # Logging
        logger.info(f"Top {rfe_features} features selected by RFE:", LogLevel.NORMAL)
        if logger.level >= LogLevel.NORMAL:
            rfe_df = pd.DataFrame({
                'Feature': selected_features_rfe,
                'Coefficient': selector_rfe.estimator_.coef_
            }).sort_values('Coefficient', key=abs, ascending=False)
            print(rfe_df)
        
        # Store selector and features in instance variables
        self.feature_selector = selector_rfe
        self.selected_features = selected_features_rfe.tolist()
        
        return selected_features_rfe.tolist()
    
    def get_feature_columns(self, df, exclude_target=True, exclude_metadata=True):
        """
        Get list of columns that can be used as features.
        
        Args:
            df: DataFrame to analyze
            exclude_target: Whether to exclude target column
            exclude_metadata: Whether to exclude metadata columns
            
        Returns:
            List of feature column names
        """
        # Start with all columns
        feature_cols = df.columns.tolist()
        
        # Columns to exclude
        exclude_cols = []
        
        # Exclude target column if exclude_target is True and TARGET_COL is defined
        if exclude_target and TARGET_COL in feature_cols:
            exclude_cols.append(TARGET_COL)
        
        # Exclude metadata columns if exclude_metadata is True
        # Metadata columns are those that do not contribute to the model
        # but are useful for understanding the data context
        if exclude_metadata:
            # Common metadata columns to exclude (but keep date as it's encoded as feature)
            # metadata_cols = ['id', 'folds', 'site_id', 'country', 'city', 'site_latitude', 'site_longitude']
            metadata_cols = ['id', 'folds', 'site_id', 'country', 'city', 
                             'site_latitude', 'site_longitude', 'location', 'date']
            exclude_cols.extend([col for col in metadata_cols if col in feature_cols])
        
        # Remove excluded columns
        feature_cols = [col for col in feature_cols if col not in exclude_cols]
        
        # Store features in instance variables
        self.feature_columns = feature_cols
        return feature_cols
    
    def extract_all_features(self, train_df, test_df):
        """
        Extract all features from train and test data.
        
        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame
            
        Returns:
            Tuple of (train_with_features, test_with_features)
        """
        logger = get_logger()
        logger.info("Extracting all features...")
        
        # Extract temporal features
        train_features = self.extract_temporal_features(train_df)
        test_features = self.extract_temporal_features(test_df)
        
        # Extract geographic features
        train_features = self.extract_geographic_features(train_features)
        test_features = self.extract_geographic_features(test_features)
        
        # Encode categorical features
        train_features, test_features = self.encode_categorical_features(
            train_features, test_features
        )
        
        # Logging
        logger.success("All features extracted")
        
        return train_features, test_features
    
    def select_best_features(self, train_df, method='selectkbest', n_features=None):
        """
        Select the best features using specified method.
        
        Args:
            train_df: Training DataFrame with features and target
            method: 'selectkbest' or 'rfe'
            n_features: Number of features to select
            
        Returns:
            List of selected feature names
        """
        logger = get_logger()
        # Get feature columns
        feature_cols = self.get_feature_columns(train_df)
        
        X = train_df[feature_cols]
        y = train_df[TARGET_COL]

        # TODO Add MLflow feature selection logging (Workshop 4)  
        if mlflow.active_run():
            logger.info("Logging feature selection parameters to MLflow.")      
            # Log feature selection parameters
            # Log the selection method and configuration
            mlflow.log_param("feature_selection_method", method)
            mlflow.log_param("feature_selection_n_requested", n_features)
            mlflow.log_param("feature_selection_n_available", X.shape[1]) # Total features before selection
            mlflow.log_param("feature_selection_target_column", TARGET_COL)
        
        if method == 'selectkbest':
            return self.select_features_selectkbest(X, y, n_features)
        elif method == 'rfe':
            return self.select_features_rfe(X, y, n_features)
        else:
            raise ValueError(f"Unknown selection method: {method}")