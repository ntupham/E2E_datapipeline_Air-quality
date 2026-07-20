# Air Quality ML Pipeline

A machine learning pipeline for air quality prediction using time-series data with geographic features.

## Overview

The goal of the project is to predict PM2.5 air pollution levels for cities across Africa using the authentic PM2.5 measurements (SO2, NO2, CO, O3, aerosol indices), cloud parameters, temporal patterns and geospatial features.
The project implements Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn; and support advanced models: XGBoost and LightGBM.

## Dataset Description

- Data source and Collection period: 
    + Satellite atmospheric data collected from multiples locations from cities acorss Africa.
    + Period: 01/01/2023 - 26/02/2024
- Number of records and features:
    + Training set: 8071 records, 80 features
    + Test set: 2783 records, 79 features (the model predicts the last missing feature: PM2.5)
- Key variables:
    + Target Variable:
        * **pm2_5**: PM2.5 concentration (µg/m³)
    + Temporal Features: These features capture seasonal, weekly, and daily pollution cycles.
        * date
        * hour
    + Geographical Features: These variables help the model recognize pollution characteristics by geographic location.
        * **site_latitude, site_longitude**: Station coordinates.
        * **site_id**: Station ID.
        * **country, city**: Country & city in Africa.
    + Atmospheric Features: From satellite sensors:
        * **Sulphur dioxide** (SO2): 10 variables
        * **Carbon monoxide** (CO): 8 variables
        * **Nitrogen dioxide** (NO2): 13 variables
        * **Ozone** (O3): 10 variables
        * **Formaldehyde** (HCHO): 9 variables
        Including column density, slant density, cloud fraction, sensor angles, and solar angles. 
    + Aerosol Features: Indicate the level of atmospheric dust other than PM2.5 (UV dust, aerosol layer height, etc.)
        * **uvaerosollayerheight_sensor/solar_zenith/azimuth_angle**: UV aerosol index  
        * **uvaerosollayerheight_aerosol_height / pressure / optical_depth**
    + Cloud Condition Features: Clouds affect atmospheric measurements and may be related to meteorological behavior.
        * cloud_cloud_fraction
        * cloud_cloud_top_pressure / height
        * cloud_cloud_base_pressure / height
        * cloud_cloud_optical_depth
        * cloud_surface_albedo
        * cloud_sensor_, cloud_solar_
- Data Quality notes: 
    + **1. Variables with very high data missing rates (~95%)**: Variables in the **UV Aerosol Layer Height** set have a data missing rate of **94.71%**, including:
        * Solar zenith/azimuth angle
        * Sensor zenith/azimuth angle
        * Aerosol optical depth
        * Aerosol pressure
        * Aerosol height
    --> **Treatment Method:** This variable set is nearly unusable for analysis and should be removed.

    + **2. Variables with high average data missing rates (60–62%)**: Variables related to **Nitrogen Dioxide (NO₂)** and **Sulphur Dioxide (SO₂)** have data missing rates of approximately **61%**, including:
        * NO₂ column density (tropospheric/stratospheric/slant)
        * Cloud fraction
        * Sensor & solar angles
        * SO₂ column density at different levels
        * SO₂ cloud fraction
    + **3. Group of variables with moderate data loss (45–50%)**: Variables in the **Formaldehyde (HCHO)** set are missing approximately **48.5%** of data, including:
        * Tropospheric HCHO column density
        * Cloud fraction
        * Sensor/solar geometry
    + **4. Group of variables with low average data missing (~45%)**: Variables in the **Carbon Monoxide (CO)** group are missing approximately **45%**, including:
        * CO column density
        * Cloud height
        * H2O column density
        * Sensor/solar angles
    + **5. Variables with low data missing (~38%)**:
        * **Cloud parameters** (cloud top/base pressure/height, cloud fraction, albedo, etc.).
    + **6. Nearly complete variable set (1–2% missing)**: The **Ozone (O₃)** variables have a very low missing rate (1.39%), including:
        * O3 column density (AMF, slant)
        * Cloud fraction
        * Sensor/solar angles
    + **7. Most complete variable group (≈ 0% missing)**
        * Variables belonging to the **UV Aerosol Index** are only missing **0.06%**, nearly complete.
    --> **Treatment Method:** This variable set is treated by imputation.

## Project Structure

```bash
airqualitydataanalysis/
|
├── case2.2/
│   ├── mlruns/
|   |   
│   ├── notebooks/
|   |     └── air_quality.ipynb 
|   |
|   ├── scripts/
|   |     ├── crypto_utils.py
|   |     ├── run_pipeline.py
|   |     └── run_tests.py
|   |
|   ├── src/
|   |   ├── pipeline
|   |   |   ├── __init__.py
|   |   |   ├── data_processor.py
|   |   |   ├── evaluator.py
|   |   |   ├── feature_engineer.py
|   |   |   └── model_trainer.py
|   |   |
|   |   ├── utils
|   |   |   ├── __init__.py
|   |   |   ├── config.py
|   |   |   ├── evaluation_utils.py
|   |   |   ├── logger.py
|   |   |   └── utils.py
|   |   |
|   |   └── __intit__.py
|   |
|   ├── tests/
|   |   ├── __init__.py
|   |   ├── conftest.py
|   |   ├── test_data_processor.py
|   |   ├── test_evaluator.py
|   |   ├── test_feature_engineer.py
|   |   └── test_model_trainer.py
|   |
|   ├── venv/
|   |   ├── bin/
|   |   ├── lib / python3.11 / site-packages
|   |   ├── lib64 / python3.11 / site-packages
|   |   └── pyvenv.cfg
|   ├── .gitignore
|   ├── instructor_public_key.pem
|   ├── pyproject.toml
|   ├── README.md
|   ├── test_proof.json
|   ├── test_results.json
└── └── uv.lock
```

## Installation

```bash
# Extract the project files
cd air_quality

# Install dependencies and package with uv
uv sync --extra dev

# Verify installation
uv run python scripts/run_tests.py --quick
```

## Usage

### Basic Pipeline

```bash
# Run basic pipeline
uv run python scripts/run_pipeline.py

# Different feature selection methods
uv run python scripts/run_pipeline.py --model linear --method rfe --n-features 15
```

### Advanced Models
Implementing support advance models for advanced algorithms and optimization

#### XGBoost Integration
Gradient boosting framework optimized for speed and performance

```bash
uv run python scripts/run_pipeline.py --model xgboost
```
#### LightGBM Integration
Microsoft’s efficient gradient boosting framework

```bash
uv run python scripts/run_pipeline.py --model lightgbm
```
#### GridSearchCV with Geographic Folds
Hyperparameter Optimization by implementing Systematic hyperparameter search that respects city boundaries

```bash
# Optimization functionality  
uv run python scripts/run_pipeline.py --model xgboost --optimize
uv run python scripts/run_pipeline.py --model lightgbm --optimize
```

### MLflow Experiment Tracking
To track all experiments:

```bash
mlflow ui
```


## Key Findings

- Key patterns discovered in the data: Clear daily and weekly pollution cycles were observed.
- Most important features for prediction:
    + Geographic features significantly improve prediction accuracy due to differences of micro-environment features.
    + Gas pollutants NO2, SO2, HCHO and O3 show strong correlations with PM2.5.
    + Cloud-related variables influence sensor measurement quality, affecting model performance.
- Model performance comparisons: Tree-based models (XGBoost/LightGBM) outperform linear approaches, especially with many non-linear features.
- Business insights and recommendations: 

    + **Deployment and Model Selection**
        * Model Selection Insight: The **LightGBM** model with **SelectKBest** method delivering the predicted result of the air quality PM2.5 as 27.823 µg/m³ (moderate category according to WHO Air Quality Guidelines) represents the best result achieved across all models test, showing superior [RMSE, R²] compared to others.
        
        * Deployment Decision: It is recommended to start the Phase 1 of Deployment. The model is stable and sufficient in performance in generating public caution statements.

        * Actionable Recommendation: Considering to intergrate the model to the air quality alert system of cities across Africa as the team works in the next phase after the deployment to automate the caution statements if any. 

    + **Business Interpretation**
        * As the WHO Air Quality Guidelines (PM2.5), it is known the air quality is evaluated as:
            + Good: 0-12 µg/m³
            + Moderate: 12-35 µg/m³
            + Unhealthy: 35-55 µg/m³
            + Very Unhealthy: 55+ µg/m³

        * Air Quality: At the moment, the air quality after implementing our methodologies is 27.823 µg/m³ (the best result), inidicating that the air quality is as the moderate level.
        * Air Quality Index (AQI): According to AQI Technical Assistance Document, at this level of PM2.5, the air quality is considered acceptable, with the AQI = 51-100. However, the results indicate that this situation may impact on the moderate health concern for a very small number of people who are sensitive to to consider reducing prolonged or heavy exertion.
        * Business Interpratation Recommendation: The primary **recommendation**:
            + Alert some cautionary statements targeting to the most the most vulnerable individuals who are unusually sensitive people requiring to consider reducing prolonged or heavy exertion.
            + For the general population, the results suggest that there are no specific cautionary statements since the Moderate category spans AQI 51–100. Besides, educating the public that the ultimate goal is to reach the Good air quality level is also recomended.

## Model Performance

[Document your model results:
- Performance metrics (RMSE, MAE, R²)
- Cross-validation results
- Feature importance rankings
- Comparison between different models]

- Performance metrics:
    In this project, we evaluate 3 different models: **Linear Regression**, **XGBoost** and **LightGBM**. All of them are trained using a **4-fold Geographic Cross-Validation** to ensure the implementing model works well across locations.

    Here are **key metrics**:
    * RMSE (Root Mean Squared Error): Lower is better
    * MAE (Mean Absolute Error): Lower is better
    * R² Score: Higher is better (indicating variance explained)
    
    | Model | Configuration | RMSE | MAE | CV $R^2$ | Train $R^2$ | Execution Time |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | **Linear Regression** | Baseline | 34.988 | 12.670 | -1.976 | 0.186 | ~2.2s |
    | **XGBoost** | Default | 31.660 | 14.467 | -0.502 | **0.960** | ~2.7s |
    | **LightGBM** | Default | 28.511 | 16.306 | -0.051 | N/A | ~0.9s |
    | **LightGBM** | **Optimized** | **27.823** | **14.442** | **0.072** | N/A | ~90m |

    As we can see, 
    * **LightGBM (Optimized)** is the only model to achieve a positive average **CV $R^2$ = 0.072** and the lowest **RMSE = 27.823**, demonstrating the best performance among the tested models.
    * **XGBoost** faces overfitting. While **Train $R^2$ = $0.960$** (almost perfect), the results on the validation set are very poor (**CV $R^2$ is negative**). This indicates that the model is memorizing the training data rather than learning general patterns.
    * **Linear Regression** performed the worst, indicating that the relationship between the emission variables and PM2.5 is complex and nonlinear, which the linear model cannot capture.

- Cross-validation results and Stability
    * Cross-validation results show significant performance variation across folds, particularly between Fold 3:
        * Folds 1, 2, and 4: RMSE is stably within the range [19.0 - 25.0]. 
        * Fold 3 (Anomaly): RMSE surged above 50.0 across all models (Linear: 51.1, XGBoost: 56.3, LightGBM: 52.6). 

    * Detailed analysis of Fold 3 on the best model (LightGBM Optimized): 
        * Fold 1: $RMSE=13.685$, $R^2=0.090$
        * Fold 2: $RMSE=25.065$, $R^2=-0.007$
        * Fold 3: $RMSE=52.603$, $R^2=0.008$ (The cause of the decrease in average performance)
        * Fold 4: $RMSE=19.939$, $R^2=0.198$

    * The significant difference in Fold 3 shows that the data at the geographic location or time period in this Fold has a very different distribution compared to the rest.

- Feature importance rankings

    Based on `SelectKBest` (f_regression) scoring, we have the ranking table of feature importance:

    | Rank | Feature Name | Importance Score | Description |
    | :---: | :--- | :--- | :--- |
    | 1 | `carbonmonoxide_co_column_number_density` | **1543.5** | Strongest chemical predictor |
    | 2 | `nitrogendioxide_tropospheric_no2_column_number...` | 790.6 | NO2 in the troposphere |
    | 3 | `nitrogendioxide_no2_column_number_density` | 783.3 | Total NO2 density |
    | 4 | `nitrogendioxide_no2_slant_column_number_density` | 639.1 | NO2 slant measurement |
    | 5 | `location` | 545.9 | Geographic identifier |

## Methodology

### **1. Data processing**
Purpose: To ensure data quality and prevent information leakage in a geographically distributed air-quality dataset.

- **Data Loading**: Training and testing datasets are loaded using configure paths. Basic dataset informations was logged including shape, column types, missing values.

- **Handling Missing Value**
    + Data are sorted by city and date to preserve temporal order.
    + A forward fill followed by backward fill (ffill --> bfill) is applied to all numeric columns, ensuring temporal consistency within each geographic group.
    + Missing values are processed for individual city seperatedly to avoid using information across unrelated locations.
    + Remaining missing values are checked after imputation.

- **Dropping High-Missing-Rate Columns**
    + The missing threshold (70%) is defined.
    + Columns are evaluated only on the training set to avoid target leakage.
    + Dropped columns are removed from both train and test datasets to maintain alignment.

- **Geographic Cross-Validation Folds**: To prevent data leakage between cities and to evaluate spatial generalisation, geographic cross-validation was implemented as following:
    + GroupKFold is used, with each fold containing entire one city.
    + A 'folds' column was added to the training set for subsequent model training and evaluation.

### **2. Feature engineering**
Purpose: To capture the multi-dimensional behavior of air quality.
- **Temporal Feature Extraction**: From the temporal features, the following components were engineered to help capture seasonal, weekly, and diurnal pollution patterns:
    + Year, month, quarter
    + ISO week number
    + Day of month, day of week
    + Hour of day

- **Geographic Feature Construction**: To let model learn site-specific pollution behaviors without relying on raw coordinates.
    + A unique location identifier is generated by latitude and longitude.

- **Categorical Encoding**: To make sure consistent categorical representation across train and test sets:
    + Both sets are concatenated before encoding.
    + 'LabelEncoder' is applied to string/object columns.

- **Feature Selection**: Two methods are implemented in this project:
    + **SelectKBest (f_regression)** using statistical tests to identify features with the strongest linear relationships to the target variable.
    + **Recursive Feature Elimination (RFE)** using a linear model to take a different approach by iteratively training models and eliminating the least important features based on model coefficients.
    + Both methods are finally logged with MLflow, including scores, selected features, and cross-validation performance. The purpose is to keep only the most informative features and reduce dimensionality, improve performance and training efficiency.

### **3. Model selection**
- **Baseline Model**: Linear Regression, providing a simple and interpretable benchmark.

- **Advanced Tree-Based Models**
    + **XGBoost** Regressor: able to capture nonlinear patterns and complex feature interactions.
    + **LightGBM** Regressor: able to optimize for speed and high-dimensional data.

- **Parameter Logging (MLflow)**
    + During training:
        * Model type
        * Number of samples/features
        * Hyperparameters
    are automatically logged for experimental tracking and reproducibility.

### **4. Evaluation**

- **Cross-Validation Strategy**: To assess model generalization across different cities correctly:
    + **GroupKFold** is implemented with cities as the grouping variable.

- **Metrics**: Each fold is evaluated using:
    + RMSE (primary metric)
    + R²
    The final performance is reported as mean ± std (standard deviation) across folds.

- **Hyperparameter Optimization**
    The optimization strategy focuses on **systematic hyperparameter tuning** for advanced gradient boosting models while strictly maintaining data integrity, especially against geographic data leakage. The core elements are shown as following:
    
    + **Core Method: GridSearchCV** The fundamental technique implemeted: **GridSearchCV**.
        * **Purpose:** To search over a predefined set of hyperparameters to find the optimal configuration for a given model.
        * **Target Algorithms:** To advance machine learning algorithms, specifically **XGBoost** and **LightGBM**.
        * **Parameter Grids:** The default set of hyperparameters which is called *parameter grids* (`DEFAULT\_PARAM\_GRIDS`) configured in the utility files (`src/utils/config.py`) and define the space to search, to balance extensive exploration with computational efficiency.
            * Some parameters included in these sets: `n\_estimators`, `max\_depth`, `learning\_rate`, `subsample`, and `colsample\_bytree`.

    + **Geographic Integrity Constraint: Preventing Data Leakage**: Using **GroupKFold** as the implemented technique of this step.
        * **Purpose:** To prevent data leakage, ensuring the resulting model generalizes realistically.
        * **Geographic Cross-Validation:** Using **geographic cross-validation**.
        * **Implementation:** Combining GridSearchCV with **GroupKFold** by implementing the method `hyperparameter\_optimization\_cv()`.
        * **Why it Matters:** Using `GroupKFold` ensures that an entire city is included in either the training set or the set dataset, rather than being split between the two sets. This helps respect the geographical boundaries of each city, preventing the model from "memorizing" the specific characteristics of each location, thereby preserving geographical integrity and yielding more realistic evaluation results.

    + **Implementation and Performance**: This optimization process is used for robusting implementation.
        * **Component Location:** The core optimization function (`hyperparameter\_optimization\_cv()`) is implemented within the **Evaluator** component of the pipeline (`src/pipeline/evaluator.py`).
        * **Scoring:** For minimizing error, the strategy uses `'neg\_root\_mean\_squared\_error'` scoring. Since GridSearchCV maximizes scores, the returned negative RMSE value must be converted back to a positive value for interpretability.
        * **Efficiency:** To speed up the hyperparameter search, the implementation uses **parallel processing** by setting the `n\_jobs=-1` parameter during the `GridSearchCV` configuration, utilizing all available CPU cores.
        * **Pipeline Integration:** The functionality is integrated such that optimization is user-controllable, through the `--optimize`. If optimization is requested but fails, the pipeline automatically falls back to standard cross-validation with default parameters.

    + **When to Use**: In fact, the application of this optimization strategy depends on the scenario:
        * **When to Optimize:** During initial model development, research phases, periodic retraining, or when model performance is critical for business outcomes.
        * **When to Skip:** If real-time prediction requirements exist, computational resources are limited, or if current model performance is already satisfactory.

## Authors

- **FAURIE Juliette**: Data Processing, Feature Engineering, Model Testing, Documentation
- **PHAM Ngoc Thu Uyen**: Model Evaluation, Model Training, Model Testing, Documentation
- **POKHAREL Sushant**: Hyperparameter Tuning, Hyperparameter Optimization, MLflow Integration, Documentation

In fact, team members have chosen to assign variable roles in order to ensure diversity of perspectives and give everyone a better overall view of the project. At this stage, the team worked individually then discussed if they have any problems or after each main task to ensure they can understand, adapt and implement the technical and methodological terms, and be on-track from this course. The task distribution as above indicates the main role after having their individual own results and choosing the best way of implementation.
