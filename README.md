# Production-Ready ML Pipeline: African Air Quality Prediction ($\text{PM}_{2.5}$)

A machine learning pipeline for air quality prediction using time-series data with geographic features, aligned with the Evaluation phase of the CRISP-DM framework.

## 1. Context & Business Understanding

### Overview and Goal

The goal of this project is to predict $\text{PM}_{2.5}$ air pollution levels for cities across Africa. The pipeline leverages authentic satellite measurements of gaseous pollutants, cloud parameters, temporal patterns, and geospatial features. The technical implementation utilizes standard libraries (Pandas, NumPy, Scikit-learn) and advanced models: **XGBoost** and **LightGBM**.

### Business Objective

The primary focus is to transform raw environmental data into **actionable insights** suitable for public health policy.
1. **Technical Objective**: Develop robust, non-linear models capable of estimating $\text{PM}_{2.5}$ concentration ($\mu\text{g}/\text{m}^3$) with minimal error.
2. **Business Objective**: Provide reliable short-term forecasts to municipal authorities and health agencies to enable **timely public advisories** and inform targeted mitigation strategies.

## 2. Dataset Description

### Data Coverage

* **Data Source**: Satellite atmospheric data collected from multiple locations across Africa.
* **Period**: 01/01/2023 - 26/02/2024.
* **Training Set**: 8,071 records, 80 features.
* **Test Set**: 2,783 records, 79 features ($\text{PM}_{2.5}$ is the missing target to predict).

### Key Variables

| Feature Type | Variables | Description | 
| -------------- | -------------- | ------------------ |
| **Target Variable** | $\text{pm}_{2.5}$ | $\text{PM}_{2.5}$ concentration ($\mu\text{g}/\text{m}^{3}$). |
| **Temporal Features** | $\text{date}, \text{hour}$ | Capture seasonal, weekly, and daily pollution cycles. |
| **Geographical Features** | $\text{site\_latitude}, \text{site\_longitude}, \text{site\_id}, \text{country}, \text{city}$ | Help the model recognize pollution characteristics by geographic location. |
| **Atmospheric Features** | $\text{SO}_2$ (10 vars), $\text{CO}$ (8 vars), $\text{NO}_2$ (13 vars), $\text{O}_3$ (10 vars), $\text{HCHO}$ (9 vars) | Column density, slant density, cloud fraction, sensor/solar angles. |
| **Cloud Features** | $\text{cloud\_cloud\_fraction}$, $\text{cloud\_surface\_albedo}$, etc. | Clouds affect atmospheric measurements and are related to meteorological behavior. |

### Data Quality Notes and Missing Value Treatment Rationale

| Missing Rate | Variable Group | Treatment Rationale (Applied in Data Processing)|
| -------------- | -------------- | ------------------ |
| **$\mathbf{\approx 95\%}$ ($\mathbf{94.71\%}$)** | UV Aerosol Layer Height | **Removed** (Columns with $>70\%$ missing values were dropped to prevent instability). |
| **$\approx 61\%$** | $\text{NO}_2, \text{SO}_2$ | **Imputation** (Handled by $\text{ffill} \to \text{bfill}$ per city). |
| **$\approx 48.5\%$** | $\text{Formaldehyde}$ ($\text{HCHO}$) | **Imputation** (Handled by $\text{ffill} \to \text{bfill}$ per city). |
| **$\approx 45\%$** | $\text{Carbon Monoxide}$ ($\text{CO}$) | **Imputation** (Handled by $\text{ffill} \to \text{bfill}$ per city). |
| **$\approx 1.4\%$ ($\mathbf{1.39\%}$)** | $\text{Ozone}$ ($\text{O}_3$) | **Imputation** (Handled by $\text{ffill} \to \text{bfill}$ per city). |
| **$\approx 0\%$ ($\mathbf{0.06\%}$)** | UV Aerosol Index | **Imputation** (Nearly complete, handled by $\text{ffill} \to \text{bfill}$ per city). |

## 3. Project Structure, Installation, and Usage

### 3.1. Project Structure

The repository adheres to a robust, modular design for $\text{MLOps}$ readiness.

```bash
DS-Toolkit-025/
├── mlruns/
|   
├── notebooks/
|     └── air_quality.ipynbb    # Exploration and final analysis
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
├── ...
```

### 3.2. Installation and Verification

The entire environment is managed using $\text{uv}$ for fast and reproducible setup.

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
| **Basic Pipeline Run** | uv run python scripts/run_pipeline.py$ | Runs with default model and configuration. |
| **Feature Selection** | uv run python scripts/run_pipeline.py --model linear --method rfe --n-features 15 | Executes Linear Regression using $\text{RFE}$ to select the top 15 features. |
| **XGBoost Model** | uv run python scripts/run_pipeline.py --model xgboost | Runs the pipeline using the XGBoost regressor. |
| **LightGBM Model** | uv run python scripts/run_pipeline.py --model lightgbm | Runs the pipeline using the LightGBM regressor. |
| **Optimization** | uv run python scripts/run_pipeline.py --model lightgbm --optimize | Activates GridSearchCV with Geographic Folds. |
| **MLflow Tracking** | mlflow ui | Launches the local $\text{MLflow}$ dashboard to view all experiment runs. |

## Methodology

### 4.1. Data Processing and Leakage Prevention

The data_processor.py module ensures data quality and integrity:
1. **High-Missing-Rate Drop**: Columns exceeding the $70\%$ missing threshold were removed from both train and test sets.
2. **City-Wise Imputation**: Data were sorted by city and date. A $\mathbf{\text{ffill} \to \text{bfill}}$ sequence was applied **separately for each city** to preserve temporal consistency and prevent the use of data across unrelated geographic locations.
3. **Geographic Cross-Validation Folds**: GroupKFold ($n=4$) was used, grouping data by city. This strategy is essential to prevent spatial data leakage, ensuring model evaluation reflects genuine generalization across different geographic micro-environments.

### 4.2. Feature Engineering

The feature_engineer.py module captures the multi-dimensional nature of air quality:
* **Temporal Features**: Extraction of year, month, quarter, $\text{ISO}$ week\_number, day\_of\_week, and hour\_of\_day to capture the observed **clear daily and weekly pollution cycles** and seasonal patterns.
* **Geographic Features**: Creation of a unique location identifier from coordinates to allow the model to learn site-specific pollution behaviors.
* **Feature Selection**: SelectKBest ($\text{f\_regression}$) and Recursive Feature Elimination ($\text{RFE}$) were implemented. Both methods are logged in $\text{MLflow}$ to track performance based on dimensionality reduction.

### 4.3. Model Selection

* **Baseline Model**: **Linear Regression**, providing a fast and interpretable benchmark.
* **Advanced Models**: **XGBoost Regressor** and **LightGBM Regressor**, chosen for their ability to handle non-linear interactions and optimize performance on structured tabular data.

### 4.4. Hyperparameter Optimization Strategy

The optimization process (evaluator.py) is designed for robustness against geographic data leakage.
* **Core Method**: **GridSearchCV** is the fundamental technique used for systematic hyperparameter tuning of **XGBoost** and **LightGBM**.
* **Parameter Grids**: Defined in src/utils/config.py (e.g., for $\text{LightGBM}$: $\text{max\_depth} \in [3, 5, 7]$, $\text{learning\_rate} \in [0.01, 0.1, 0.2]$) to balance exploration and computational load.
* **Geographic Integrity Constraint**: $\text{GridSearchCV}$ is combined with **GroupKFold** (via hyperparameter\_optimization\_cv()). This ensures that the search respects city boundaries, preventing the model from "memorizing" local characteristics and yielding more realistic, generalizable evaluation results.
* **Scoring & Efficiency**: The strategy uses $\text{'neg\_root\_mean\_squared\_error'}$ for optimization. Efficiency is ensured by utilizing parallel processing ($\text{n\_jobs}=-1$) across available CPU cores.

## 5. Results & Interpretation

### 5.1. Model Performance Metrics Comparison

All models were trained and evaluated using 4-fold Geographic Cross-Validation.

| Model | Configuration | $\text{RMSE}$ (mean) | $\text{MAE}$ (mean) | $\text{CV}\, R^2$ (mean) | $\text{Train}\, R^2$ | Execution Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | Baseline | 34.988 | 12.670 | -1.976 |0.186 | ~2.2s |
| **XGBoost** | Default | 31.660 | 14.467 | -0.502 | 0.960 | ~2.7s |
| **LightGBM** | Default | 28.511 | 16.306 | -0.051 | N/A | ~0.9s |
| **LightGBM** | **Optimized** | 27.823 | 14.442 | 0.072 | N/A | ~90m |

**Key Findings**:
1. **Best Performance**: The **Optimized LightGBM** model achieved the lowest $\text{RMSE}$ (**$\mathbf{27.823}$**) and was the only model with a positive average $\text{CV}\, R^2 = 0.072$, demonstrating the best spatial generalization.
2. **Overfitting**: The default **XGBoost** model suffered severe overfitting ($\text{Train}\, R^2 = 0.960$ vs. negative $\text{CV}\, R^2$), which was successfully mitigated by the structured optimization in the LightGBM approach.
3. **Non-Linearity**: The poor performance of Linear Regression confirms that the relationship between atmospheric variables and $\text{PM}_{2.5}$ is **complex and non-linear**.

### 5.2. Cross-Validation Stability Analysis

Detailed $\text{CV}$ results revealed significant variance across folds, indicating varying data distributions across cities/time periods.

| Fold | $\text{RMSE}$ (LightGBM Optimized) | $\text{R}^2$ | Observation |
| :---: | :--- | :--- | :--- |
| Fold 1 | $13.685$ | $0.090$ | Highly stable performance. |
| Fold 2 | $25.065$ | $-0.007$ | Stable, but low explanatory power. |
| Fold 3 (Anomaly) | $\mathbf{52.603}$ | $0.008$ | Anomaly: $\text{RMSE}$ surged above $\mathbf{50.0}$ across all models. |
| Fold 4 | $19.939$ | $0.198$ | Best explanatory power.

* The significant difference in **Fold 3** shows that the data at that geographic location or time period has a **very different, likely noisier, distribution** compared to the rest, which lowered the overall average performance and requires future investigation.

### 5.3. Feature Importance Ranking

Based on $\text{SelectKBest}$ ($\text{f\_regression}$) scoring, the dominant predictors are combustion-related pollutants and geographical tags.

| Rank | Feature Name | Importance Score | Description | 
| :---: | :--- | :--- | :--- |
| 1 | $\text{carbonmonoxide\_co\_column\_number\_density}$ |$\mathbf{1543.5}$ | Strongest chemical predictor (Tracer of incomplete combustion). |
| 2-4 | $\text{nitrogendioxide}$ variables | $\approx 600 - 800$ | Primary indicators of vehicular and industrial activity.
| 5 | $\text{location}$ | $545.9$ | Geographic identifier; confirms micro-environment features are crucial for prediction accuracy.

## 6. Business Impact & Recommendations

### 6.1. Deployment and Model Selection

The best-predicted $\text{PM}_{2.5}$ result ($\text{RMSE}=\mathbf{27.823\, \mu\text{g}/\text{m}^3}$) is contextualized using $\text{WHO}$ Air Quality Guidelines.

| WHO Air Quality Guidelines (PM2.5​) | Health Evaluation |
| :---  | :--- |
| $0-12\, \mu\text{g}/\text{m}^3$ | Good |
| $\mathbf{12-35\, \mu\text{g}/\text{m}^3}$ | Moderate (Our Result: $27.823\, \mu\text{g}/\text{m}^3$) |
| $35-55\, \mu\text{g}/\text{m}^3$ | Unhealthy |

* **Model Selection Insight**: The **Optimized LightGBM** model, delivering $27.823\, \mu\text{g}/\text{m}^3$, represents the best trade-off between speed and accuracy.
* **Deployment Decision**: It is recommended to initiate **Phase 1 of Deployment**. The model is stable and sufficient in performance for generating essential public caution statements.

### 6.2. Actionable Recommendations

| Focus Area | Interpretation | Actionable Recommendation |
|------------|----------------|---------------------------|
| **Public Health Alert** | The Moderate level ($\text{AQI}=51-100$) indicates acceptable quality, but a moderate health concern for sensitive individuals. | Issue **cautionary statements targeted** at the most vulnerable individuals, advising them to **consider reducing prolonged or heavy exertion**. |
| **Operational Integration** | The model is ready for continuous use. | Integrate the model into the air quality alert system of cities across Africa to **automate caution statements** and alerts in the next phase. |
| **Future Refinement** | The Fold 3 anomaly indicates potential issues with data quality or external factors in that city/time period. | Prioritize efforts to gather more localized meteorological data (temperature, wind) for the anomaly city to further strengthen model robustness. |

## 7. Authors

* **FAURIE Juliette** : Data Processing, Feature Engineering, Model Evaluation, Model Testing, Hyperparameter Optimization, Documentation
* **PHAM Ngoc Thu Uyen**: Model Evaluation, Model Training, Model Testing, Hyperparameter Optimization, Documentation
* **POKHAREL Sushant**: Feature Engineering, Hyperparameter Tuning, Hyperparameter Optimization, MLflow Integration

In fact, team members have chosen to assign variable roles in order to ensure diversity of perspectives and give everyone a better overall view of the project. At this stage, the team worked individually then discussed if they have any problems or after each main task to ensure they can understand, adapt and implement the technical and methodological terms, and be on-track from this course. The task distribution as above indicates the main role after having their individual own results and choosing the best way of implementation.
