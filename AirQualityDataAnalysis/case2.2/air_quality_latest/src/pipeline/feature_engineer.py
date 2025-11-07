"""
Feature engineering module for Air Quality ML Pipeline.

This module handles feature extraction and selection.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer

import mlflow

from utils.config import (
    TEMPORAL_FEATURES, N_FEATURES_SELECTKBEST, N_FEATURES_RFE,
    DATE_COL, LATITUDE_COL, LONGITUDE_COL, TARGET_COL
)
from utils.logger import get_logger, LogLevel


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
        """
        logger = get_logger()
        logger.substep("Extracting Temporal Features")
        
        # Copy the DataFrame into df_features to avoid modifying the original
        df_features = df.copy()
        
        # Ensure the date column is datetime type for proper extraction
        df_features[DATE_COL] = pd.to_datetime(df_features[DATE_COL])

        # Extract basic temporal components that affect air quality
        df_features['year'] = df_features[DATE_COL].dt.year
        df_features['month'] = df_features[DATE_COL].dt.month
        df_features['day'] = df_features[DATE_COL].dt.day
        df_features['dayofweek'] = df_features[DATE_COL].dt.dayofweek
        df_features['quarter'] = df_features[DATE_COL].dt.quarter
        df_features['week'] = df_features[DATE_COL].dt.isocalendar().week

        # Logging
        logger.success("Temporal features extracted")

        return df_features

    def get_feature_columns(self, df):
        """
        Get the list of feature columns from the DataFrame.

        Args:
            df: Input DataFrame

        Returns:
            List of feature column names
        """
        logger = get_logger()
        logger.substep("Identifying feature columns")

        # Exclude non-feature columns
        non_feature_columns = [DATE_COL, LATITUDE_COL, LONGITUDE_COL, TARGET_COL]
        feature_columns = [col for col in df.columns if col not in non_feature_columns]

        # Logging
        logger.info(f"Identified {len(feature_columns)} feature columns")
        return feature_columns
    
    def extract_geographic_features(self, df):
        """
        Extract geographic features from coordinate data.
        """
        logger = get_logger()
        logger.substep("Extracting Geographic Features")
        
        # Copy the DataFrame into df_features to avoid modifying the original
        df_features = df.copy()
        
        # Create a unique location identifier by combining coordinates
        df_features['location'] = (
            df_features[LATITUDE_COL].astype(str) + "_" +
            df_features[LONGITUDE_COL].astype(str)
        )   
        
        # Logging
        n_locations = df_features['location'].nunique()
        logger.success(f"Created location identifiers for {n_locations} unique locations")
        
        return df_features
    
    def encode_categorical_features(self, train_df, test_df, categorical_columns=None):
        """
        Encode categorical features for machine learning models.
        """
        logger = get_logger()
        logger.substep("Encoding Categorical Features")
        
        # Combine datasets to ensure consistent encoding across train/test
        combined = pd.concat([train_df, test_df], keys=['train', 'test'])

        # Initialize label encoders for consistent categorical-to-numerical conversion
        if categorical_columns is None:
            categorical_columns = combined.select_dtypes(include=['object', 'category']).columns.tolist()

        for col in categorical_columns:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                combined[col] = self.label_encoders[col].fit_transform(combined[col].astype(str))
            else:
                combined[col] = self.label_encoders[col].transform(combined[col].astype(str))

        # Split back into separate train and test datasets
        train_encoded = combined.xs('train')
        test_encoded = combined.xs('test')
        
        # Logging
        logger.success("Categorical encoding completed")

        return train_encoded, test_encoded
    

    def select_features_selectkbest(self, X, y, k=N_FEATURES_SELECTKBEST):
        """
        Select features using SelectKBest with f_regression.
        """
        logger = get_logger()
        logger.substep("Feature Selection - SelectKBest")
        
        # Handle missing values by imputing with the mean
        imputer = SimpleImputer(strategy='mean')
        X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

        # Initialize and fit the selector
        selector_kbest = SelectKBest(score_func=f_regression, k=k)
        selector_kbest.fit(X_imputed, y)

        # Get selected feature names and their scores
        selected_features_kbest = X.columns[selector_kbest.get_support()]
        scores = selector_kbest.scores_[selector_kbest.get_support()]

        # Create a summary DataFrame for selected features only
        selected_df = pd.DataFrame({
            'Feature': selected_features_kbest,
            'Score': scores
        }).sort_values('Score', ascending=False)

        # Logging
        logger.info(f"Top {k} features selected by SelectKBest:", LogLevel.NORMAL)
        if logger.level >= LogLevel.NORMAL:
            print(selected_df)
        
        # Store selector and features
        self.feature_selector = selector_kbest
        self.selected_features = selected_features_kbest.tolist()
        
        return selected_features_kbest.tolist()
    
    def select_features_rfe(self, X, y, rfe_features=N_FEATURES_RFE):
        """
        Select features using Recursive Feature Elimination.
        """
        logger = get_logger()
        logger.substep("Feature Selection - RFE")
        
        # Initialize RFE with LinearRegression as the estimator
        estimator = LinearRegression()
        selector_rfe = RFE(estimator=estimator, n_features_to_select=rfe_features)
        selector_rfe.fit(X, y)

        # Get selected features and their rankings
        selected_features_rfe = X.columns[selector_rfe.support_]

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
        """
        # Get feature columns
        feature_cols = self.get_feature_columns(train_df)
        
        X = train_df[feature_cols]
        y = train_df[TARGET_COL]

        # Log feature selection parameters
        with mlflow.start_run(nested=True):
            mlflow.log_param('feature_selection_method', method)
            mlflow.log_param('n_features', n_features or (N_FEATURES_SELECTKBEST if method == 'selectkbest' else N_FEATURES_RFE))
        
        if method == 'selectkbest':
            return self.select_features_selectkbest(X, y, n_features)
        elif method == 'rfe':
            return self.select_features_rfe(X, y, n_features)
        else:
            raise ValueError(f"Unknown selection method: {method}")
