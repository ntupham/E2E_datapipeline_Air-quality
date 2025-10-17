"""
DataProcessor Implementation for the Air Quality ML Pipeline
This file:
- Handles all data-related operations (loading, cleaning, preprocessing)
- Ensures temporal and geographic consistency throughout the preprocessing pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold

from utils.config import (
    DATA_PATH, TRAIN_DATA, TEST_DATA, MISSING_THRESHOLD, N_SPLITS, TARGET_COL, CITY_COL, DATE_COL
)

from utils.logger import get_logger

class DataProcessor:
    """
    This part handles loading, cleaning, and preprocessing of air quality data
    with the attention to times-series and geographical characteristics.
    """

    def __init__(self):
        """Initialize the data processor"""
        self.train_data = None
        self.test_data = None
        self.logger = get_logger(__name__)

    def load_data(self):
        """
        Load training and test datasets from CSV files.
        
        Load air quality datasets from configured file paths and store them
        as instance attributes for further processing.
        
        Parameters
        ----------
        None
        
        Returns
        -------
        tuple
            Tuple of (train_df, test_df) DataFrames
        """
        # Create the path to data
        train_path = f"{TRAIN_DATA}"
        test_path = f"{TEST_DATA}"
        self.logger.info(f"Loading train data from: {train_path}")
        self.train_data = pd.read_csv(train_path)
        
        self.logger.info(f"Loading train data from: {test_path}")
        self.test_data = pd.read_csv(test_path)
        
        self.logger.info("Data loaded successfully.")
        
        # Save data into the characteristics of class and return
        return self.train_data, self.test_data