"""
This file contains all configuration constants used throughout the pipeline.
"""

from pathlib import Path

# =============================================================================
# PROJECT PATHS
# =============================================================================

# Base project directory (automatically detected)
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data"

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# File names
TRAIN_DATA = "train.csv"
TEST_DATA = "test.csv"

# Column names
ID_COL = "id"
TARGET_COL = "pm2_5"
DATE_COL = "date"
CITY_COL = "city"
COUNTRY_COL = "country"
LATITUDE_COL = "site_latitude"
LONGITUDE_COL = "site_longitude"

# =============================================================================
# PREPROCESSING CONFIGURATION
# =============================================================================

# Missing data threshold (drop columns with more than X% missing)
MISSING_THRESHOLD = 0.7

# Cross-validation splits
N_SPLITS = 4