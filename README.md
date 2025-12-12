# Production-Ready ML Pipeline: African Air Quality Prediction (PM₂.₅)

A machine learning pipeline for air quality prediction using time-series data with geographic features, aligned with the **Evaluation** phase of the **CRISP-DM** framework.

*Authors: FAURIE Juliette, PHAM Ngoc Thu Uyen and POKHAREL Sushant*

## 1. Context & Business Understanding

### Overview and Goal

The goal of this project is to predict PM₂.₅ air pollution levels for cities across Africa. The pipeline leverages authentic satellite measurements of gaseous pollutants, cloud parameters, temporal patterns, and geospatial features. The technical implementation utilizes standard libraries (Pandas, NumPy, Scikit-learn) and advanced models: **XGBoost** and **LightGBM**.

### Business Objective

The primary focus is to transform raw environmental data into **actionable insights** suitable for public health policy.
1. **Technical Objective**: Develop robust, non-linear models capable of estimating PM₂.₅ concentration (µg/m³) with minimal error.
2. **Business Objective**: Provide reliable short-term forecasts to municipal authorities and health agencies to enable **timely public advisories** and inform targeted mitigation strategies.

## 2. Dataset Description

### Data Coverage

* **Data Source**: Satellite atmospheric data collected from multiple locations across Africa.
* **Period**: 01/01/2023 - 26/02/2024.
* **Training Set**: 8,071 records, 80 features.
* **Test Set**: 2,783 records, 79 features (PM₂.₅ is the missing target to predict).

### Key Variables

| Feature Type | Variables | Description | 
| -------------- | -------------- | ------------------ |
| **Target Variable** | PM₂.₅ | PM₂.₅ concentration (µg/m³). |
| **Temporal Features** | date, hour | Capture seasonal, weekly, and daily pollution cycles. |
| **Geographical Features** | site_latitude, site_longitude, site_id, country, city | Help the model recognize pollution characteristics by geographic location. |
| **Atmospheric Features** | SO2 (10 vars), CO (8 vars), NO2 (13 vars), O3 (10 vars), HCHO (9 vars) | Column density, slant density, cloud fraction, sensor/solar angles. |
| **Cloud Features** | cloud_cloud_fraction, cloud_surface_albedo, etc. | Clouds affect atmospheric measurements and are related to meteorological behavior. |

### Data Quality Notes and Missing Value Treatment Rationale

| Missing Rate | Variable Group | Treatment Rationale (Applied in Data Processing)|
| -------------- | -------------- | ------------------ |
| **≈95% (94.71%)** | UV Aerosol Layer Height | **Removed** (Columns with >70% missing values were dropped to prevent instability). |
| **≈61%** | NO2, SO2 | **Imputation** (Handled by ffill to bfill per city). |
| **≈48.5%** | Formaldehyde (HCHO) | **Imputation** (Handled by ffill to bfill per city). |
| **≈45%** | Carbon Monoxide (CO) | **Imputation** (Handled by ffill to bfill per city). |
| **≈1.4% (1.39%)** | Ozone (O3) | **Imputation** (Handled by ffill to bfill per city). |
| **≈0% (0.06%)** | UV Aerosol Index | **Imputation** (Nearly complete, handled by ffill to bfill per city). |

## 3. Project Structure, Installation, and Usage

### 3.1. Project Structure

The repository adheres to a robust, modular design for MLOps readiness.

```bash
DS-Toolkit-025/
├── mlruns/ #  MLflow tracking directory
|   
├── notebooks/
|     └── air_quality.ipynb    # Exploration and final analysis
|
├── scripts/
|     ├── crypto_utils.py   # Utility functions for cryptographic operations
|     ├── run_pipeline.py   # Main script to run the ML pipeline
|     └── run_tests.py  # Script to run unit tests
|
├── src/
|   ├── pipeline
|   |   ├── __init__.py # Pipeline module
|   |   ├── data_processor.py   # Data processing module
|   |   ├── evaluator.py        # Evaluation module
|   |   ├── feature_engineer.py # Feature engineering module
|   |   └── model_trainer.py   # Model training module
|   |
|   ├── utils
|   |   ├── __init__.py # Utility module
|   |   ├── config.py   # Configuration settings
|   |   ├── evaluation_utils.py  # Evaluation utility functions
|   |   ├── logger.py  # Logging utility
|   |   └── utils.py  # General utility functions
|   |
|   └── __init__.py # Source module
|
├── tests/
|   ├── __init__.py # Tests module
|   ├── conftest.py  # Test configuration
|   ├── test_data_processor.py  # Unit tests for data processing
|   ├── test_evaluator.py   # Unit tests for evaluation
|   ├── test_feature_engineer.py  # Unit tests for feature engineering
|   ├── test_model_trainer.py  # Unit tests for model training
|
├── assets/ # Project assets (images, diagrams)
|
├── ...
```

### 3.2. Installation and Verification

The entire environment is managed using uv for fast and reproducible setup.

```bash
# Extract the project files and navigate to the root directory
cd DS-Toolkit-025

# Install dependencies and package with uv
uv sync --extra dev

# Verify installation (generates test_proof.json and test_results.json)
uv run python scripts/run_tests.py --quick
```

### 3.3. Usage Examples

| Action | Command | Functionality | 
| -------------- | -------------- | ------------------ |
| **Basic Pipeline Run** | uv run python scripts/run_pipeline.py | Runs with default model and configuration. |
| **Feature Selection** | uv run python scripts/run_pipeline.py --model linear --method rfe --n-features 15 | Executes Linear Regression using RFE to select the top 15 features. |
| **XGBoost Model** | uv run python scripts/run_pipeline.py --model xgboost | Runs the pipeline using the XGBoost regressor. |
| **LightGBM Model** | uv run python scripts/run_pipeline.py --model lightgbm | Runs the pipeline using the LightGBM regressor. |
| **XGBoost Model Optimized** | uv run python scripts/run_pipeline.py --model xgboost --optimize | Activates GridSearchCV with Geographic Folds. |
| **LightGBM Model Optimized** | uv run python scripts/run_pipeline.py --model lightgbm --optimize | Activates GridSearchCV with Geographic Folds. |
| **MLflow Tracking** | uv run mlflow ui | Launches the local MLflow dashboard to view all experiment runs. |

## Methodology

### 4.1. Data Processing and Leakage Prevention

The data_processor.py module ensures data quality and integrity:
1. **High-Missing-Rate Drop**: Columns exceeding the >70% missing threshold were removed from both train and test sets.
2. **City-Wise Imputation**: Data were sorted by city and date. A **ffill to bfill** sequence was applied **separately for each city** to preserve temporal consistency and prevent the use of data across unrelated geographic locations.
3. **Geographic Cross-Validation Folds**: GroupKFold (n=4) was used, grouping data by city. This strategy is essential to prevent spatial data leakage, ensuring model evaluation reflects genuine generalization across different geographic micro-environments.

### 4.2. Feature Engineering

The feature_engineer.py module captures the multi-dimensional nature of air quality:
* **Temporal Features**: Extraction of year, month, quarter, ISO week_number, day_of_week, and hour_of_day to capture the observed **clear daily and weekly pollution cycles** and seasonal patterns.
* **Geographic Features**: Creation of a unique location identifier from coordinates to allow the model to learn site-specific pollution behaviors.
* **Feature Selection**: SelectKBest (f_regression) and Recursive Feature Elimination (RFE) were implemented. Both methods are logged in MLflow to track performance based on dimensionality reduction.

### 4.3. Model Selection

* **Baseline Model**: **Linear Regression**, providing a fast and interpretable benchmark.
* **Advanced Models**: **XGBoost Regressor** and **LightGBM Regressor**, chosen for their ability to handle non-linear interactions and optimize performance on structured tabular data.

### 4.4. Hyperparameter Optimization Strategy

The optimization process (evaluator.py) is designed for robustness against geographic data leakage.
* **Core Method**: **GridSearchCV** is the fundamental technique used for systematic hyperparameter tuning of **XGBoost** and **LightGBM**.
* **Parameter Grids**: Defined in src/utils/config.py (e.g., for LightGBM: max_depth in [3, 5, 7], learning_rate in [0.01, 0.1, 0.2]) to balance exploration and computational load.
* **Geographic Integrity Constraint**: GridSearchCV is combined with **GroupKFold** (via hyperparameter_optimization_cv()). This ensures that the search respects city boundaries, preventing the model from "memorizing" local characteristics and yielding more realistic, generalizable evaluation results.
* **Scoring & Efficiency**: The strategy uses 'neg_root_mean_squared_error' for optimization. Efficiency is ensured by utilizing parallel processing (n_jobs=-1) across available CPU cores.

## 5. MLflow Experiment Tracking Evidence

MLflow was integrated into the pipeline to ensure **reproducibility, versioning, and comparative evaluation** of all model runs. The following screenshots confirm the complete MLOps capabilities implemented.

### 5.1. Experiment Tracking and Run Logging (Multiple Runs)

This view confirms that the pipeline successfully tracked multiple runs (37 matching runs are shown), each corresponding to a different model configuration, feature selection method, or optimization attempt.

![Experiment Tracking](assets/ExperimentsMLFlow.png)

### 5.2. Parameter, Metric Logging, and Comparison

The comparison table directly supports the model selection by displaying key evaluation metrics and constant cross-validation parameters.

The first column corresponds to the Optimized LightGBM model, the second to the Optimized XGBoost model, the third to the Default XGBoost model, the fourth to the Default LightGBM model, and the last to the Linear Regression baseline.

The metrics confirm the **Optimized LightGBM** achieved one of the lowest RMSE (**27.82**) and was a top-performing model with a positive R² (**0.072**).

![Metrics comparison](assets/Metrics.png)

### 5.3. Hyperparameter Optimization Results (Visual Comparison)

This scatter plot visually summarizes the optimization outcomes, confirming the best trade-off was achieved.

This scatter plot visually summarizes the optimization outcomes and model comparison. The **optimal run (LightGBM Optimized)** is clearly distinguished in the **top-left region**, corresponding to the **lowest RMSE (27.82)** and the **highest R² (0.072)**, highlighting the success of GridSearchCV. Conversely, the **Linear Regression baseline is isolated in the bottom-right region**, demonstrating its high RMSE and severely negative R², confirming its inadequacy for the complex, non-linear problem.

![Scatter Plot of R² vs RMSE](assets/Scatter_plot_RMSE_mean_VS_R2_mean.png)

### 5.4. Model Versioning and Selection (Artifacts)

This screenshot confirms the final, best model (LightGBM Optimized) was logged as an artifact, essential for the deployment phase.

The presence of the model/ folder, MLmodel metadata file, and the serialized model file model.pkl proves that the model versioning process is complete and ready for deployment to a production environment.

![Artifacts of LightGBM Optimized Model](assets/Artifacts_LightGBM_Optimized.png)

## 6. Results & Interpretation

### 6.1. Model Performance Metrics Comparison

All models were trained and evaluated using 4-fold Geographic Cross-Validation.

| Model | Configuration | RMSE (mean) | MAE (mean) | CV R² (mean) | Train R² | Execution Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | Baseline | 35.388 | 15.393 | -2.080 | 0.186 | ~6.2s |
| **XGBoost** | Default | 28.721 | 15.466 | -0.097 | 0.960 | ~7.4s |
| **LightGBM** | Default | 28.511 | 16.306 | -0.051 | N/A | ~6.3s |
| **XGBoost** | **Optimized** | 27.702 | 15.358 | 0.063 | N/A | ~26.8s |
| **LightGBM** | **Optimized** | 27.823 | 14.442 | 0.072 | N/A | ~54m 24.9s |

**Key Findings**:
1. **Best Performance:** While the **Optimized XGBoost** model recorded the absolute lowest RMSE (**27.702**), the **Optimized LightGBM** model was selected as the best overall performer due to a superior trade-off in error metrics. It achieved a slightly higher R² (0.072) and, critically, a lower **Mean Absolute Error (MAE) (14.442)**. Given the project's public health focus, the lower MAE ensures a more consistent magnitude of prediction error across all cities, making the LightGBM the most reliable choice for robust spatial generalization.
2. **Overfitting**: The default **XGBoost** model suffered severe overfitting (Train R² = 0.960 vs. negative CV R²), which was successfully mitigated by the structured optimization in the LightGBM approach.
3. **Non-Linearity**: The poor performance of Linear Regression confirms that the relationship between atmospheric variables and PM₂.₅ is **complex and non-linear**.

### 6.2. Cross-Validation Stability Analysis

Detailed CV results revealed significant variance across folds, indicating varying data distributions across cities/time periods.

| Fold | RMSE (LightGBM Optimized) | R² | Observation |
| :---: | :--- | :--- | :--- |
| Fold 1 | 13.685 | 0.090 | Highly stable performance. |
| Fold 2 | 25.065 | -0.007 | Stable, but low explanatory power. |
| Fold 3 (Anomaly) | **52.603** | 0.008 | Anomaly: RMSE surged above **50.0** across all models. |
| Fold 4 | 19.939 | 0.198 | Best explanatory power. |

* The significant difference in **Fold 3** shows that the data at that geographic location or time period has a **very different, likely noisier, distribution** compared to the rest, which lowered the overall average performance and requires future investigation.

### 6.3. Feature Importance Ranking

Based on SelectKBest (f_regression) scoring, the dominant predictors are combustion-related pollutants and geographical tags.

| Rank | Feature Name | Importance Score | Description | 
| :---: | :--- | :--- | :--- |
| 1 | carbonmonoxide_co_column_number_density |**1543.5** | Strongest chemical predictor (Tracer of incomplete combustion). |
| 2-4 | nitrogendioxide variables | approximately 600 - 800 | Primary indicators of vehicular and industrial activity.
| 5 | location | 545.9 | Geographic identifier; confirms micro-environment features are crucial for prediction accuracy.

## 7. Business Impact & Recommendations

### 7.1. Deployment and Model Selection

The best-predicted PM₂.₅ result (RMSE=27.823 µg/m³) is contextualized using WHO Air Quality Guidelines.

| WHO Air Quality Guidelines (PM₂.₅​) | Health Evaluation |
| :---  | :--- |
| 0-12 µg/m³ | Good |
| 12-35 µg/m³ | Moderate (Our Result: 27.823 µg/m³) |
| 35-55 µg/m³ | Unhealthy |

* **Model Selection Insight**: The **Optimized LightGBM** model, delivering 27.823 µg/m³, represents the best trade-off between speed and accuracy.
* **Deployment Decision**: It is recommended to initiate **Phase 1 of Deployment**. The model is stable and sufficient in performance for generating essential public caution statements.

### 7.2. Actionable Recommendations

| Focus Area | Interpretation | Actionable Recommendation |
|------------|----------------|---------------------------|
| **Public Health Alert** | The Moderate level (AQI=51-100) indicates acceptable quality, but a moderate health concern for sensitive individuals. | Issue **cautionary statements targeted** at the most vulnerable individuals, advising them to **consider reducing prolonged or heavy exertion**. |
| **Operational Integration** | The model is ready for continuous use. | Integrate the model into the air quality alert system of cities across Africa to **automate caution statements** and alerts in the next phase. |
| **Future Refinement** | The Fold 3 anomaly indicates potential issues with data quality or external factors in that city/time period. | Prioritize efforts to gather more localized meteorological data (temperature, wind) for the anomaly city to further strengthen model robustness. |

## 8. Authors

* **FAURIE Juliette** : Data Processing, Feature Engineering, Model Evaluation, Model Testing, Hyperparameter Optimization, Documentation
* **PHAM Ngoc Thu Uyen**: Model Evaluation, Model Training, Model Testing, Hyperparameter Optimization, Documentation
* **POKHAREL Sushant**: Feature Engineering, Hyperparameter Tuning, Hyperparameter Optimization, MLflow Integration

In fact, team members have chosen to assign variable roles in order to ensure diversity of perspectives and give everyone a better overall view of the project. At this stage, the team worked individually then discussed if they have any problems or after each main task to ensure they can understand, adapt and implement the technical and methodological terms, and be on-track from this course. The task distribution as above indicates the main role after having their individual own results and choosing the best way of implementation.
