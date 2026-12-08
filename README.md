# 🥛 AI-Based Dairy Development and Milk Supply Chain Performance Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-TensorFlow-red)
![AIS](https://img.shields.io/badge/Optimization-AIS-green)
![PSO](https://img.shields.io/badge/Optimization-PSO-purple)
![Domain](https://img.shields.io/badge/Domain-Dairy%20Development-yellow)
![Status](https://img.shields.io/badge/Status-Experimental-blue)

## 📌 Project Overview

The **AI-Based Dairy Development and Milk Supply Chain Performance Analysis** project is an artificial intelligence and machine learning framework designed to analyze dairy development indicators, milk production, cooperative societies, infrastructure capacity, procurement, marketing, and milk distribution networks.

The project integrates conventional Machine Learning, Artificial Neural Networks (ANN), Artificial Immune Systems (AIS), and Particle Swarm Optimization (PSO) to investigate historical dairy development patterns and generate experimental scenario projections.

The framework provides automated data preprocessing, statistical analysis, model training, hyperparameter optimization, performance evaluation, predictive modelling, and graphical visualization.

It aims to demonstrate how artificial intelligence and nature-inspired optimization algorithms can support exploratory analysis and decision-making in the dairy sector.

---

## 📊 Model Performance Visualization

<p align="center">
  <img src="accuracy_graph.png" alt="Dairy Development Model Performance" width="900">
</p>

The above visualization represents the comparative performance of machine learning models using the coefficient of determination (R²).

Since this project is based on regression, R² is used as a performance metric rather than conventional classification accuracy.

The visualization helps identify:

- Relative performance of machine learning models.
- Predictive capability on held-out indicators.
- Differences between regression algorithms.
- Models requiring further optimization.
- Potential improvements through AIS and PSO.

Actual performance values are available in the generated `results.csv` file.

---

## 🎯 Project Objectives

- Analyze historical dairy development indicators.
- Study milk production and procurement patterns.
- Evaluate milk supply chain infrastructure.
- Analyze cooperative society development.
- Identify increasing, decreasing, and stable indicators.
- Calculate annual percentage growth rates.
- Develop machine learning regression models.
- Implement Artificial Neural Networks.
- Optimize model hyperparameters using AIS.
- Optimize model hyperparameters using PSO.
- Compare conventional and optimized machine learning models.
- Generate experimental dairy development projections.
- Visualize model performance and indicator relationships.
- Export trained models for future experimental use.
- Support data-driven dairy sector analysis.

---

## 📂 Dataset Description

The project uses the following dataset:

```text
dairy_development_2018.csv
```

### Dataset Characteristics

| Attribute | Description |
|---|---|
| Dataset Name | Dairy Development 2018 |
| File Format | CSV |
| Original Records | 23 |
| Original Columns | 4 |
| Base Financial Year | 2015-16 |
| Comparison Financial Year | 2016-17 |
| Scenario Projection Year | 2017-18 |
| Data Type | Dairy Development Indicators |
| Machine Learning Task | Regression |
| Optimization Techniques | AIS and PSO |

### Dataset Attributes

| Column | Description |
|---|---|
| Sl.No | Serial number of the indicator |
| Description | Description of the dairy development indicator |
| 2015-16 | Indicator value during financial year 2015-16 |
| 2016-17 | Indicator value during financial year 2016-17 |

### Major Dairy Development Indicators

The dataset includes indicators related to:

- Milk producers' cooperative societies.
- Newly established cooperative societies.
- Total cooperative society membership.
- Milk pouring members.
- Milk production.
- District milk unions.
- Bulk milk cooling capacity.
- Rural milk collection routes.
- District milk distribution routes.
- Chennai metropolitan milk distribution routes.
- Milk powder plants.
- Milk drying capacity.
- Dairy infrastructure.
- Milk procurement and marketing.

The dataset contains heterogeneous indicators measured using different units. Therefore, percentage growth and normalized indices are used instead of directly aggregating incompatible raw quantities.

---

## 🚀 Key Features

### 1. Automated Data Preprocessing

- CSV dataset loading.
- Missing value detection.
- Numerical value extraction.
- Handling numerical ranges.
- Removal of invalid records.
- Measurement unit identification.
- Indicator categorization.
- Logarithmic feature transformation.
- One-hot encoding.
- Standardization.

### 2. Dairy Development Analysis

- Absolute change calculation.
- Percentage growth analysis.
- Growth factor calculation.
- Normalized indicator index.
- Development status classification.
- Category-wise indicator analysis.
- Historical trend analysis.

### 3. Machine Learning

- Linear Regression.
- Ridge Regression.
- Decision Tree Regression.
- Random Forest Regression.
- Gradient Boosting Regression.
- Support Vector Regression.
- Artificial Neural Network.
- No-growth baseline model.

### 4. Nature-Inspired Optimization

- Artificial Immune System.
- Clonal Selection Algorithm.
- Affinity-based hypermutation.
- Immune memory.
- Particle Swarm Optimization.
- Personal best optimization.
- Global best optimization.
- Adaptive inertia weight.
- Hyperparameter optimization.
- Convergence analysis.

### 5. Model Export

- HDF5 model export.
- Pickle model serialization.
- YAML configuration generation.
- JSON metadata generation.
- CSV result generation.
- CSV prediction generation.
- High-resolution graphical visualization.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Dairy Development Dataset] --> B[Data Loading]
    B --> C[Data Cleaning]
    C --> D[Indicator Categorization]
    D --> E[Feature Engineering]
    E --> F[Growth Rate Calculation]
    F --> G[Train Test Split]

    G --> H[Baseline Machine Learning]
    G --> I[Artificial Immune System]
    G --> J[Particle Swarm Optimization]

    H --> K[Model Training]
    I --> L[Clonal Selection Optimization]
    J --> M[Swarm Optimization]

    L --> K
    M --> K

    K --> N[Model Evaluation]
    N --> O[Model Selection]
    O --> P[Scenario Projection]

    P --> Q[Result Visualization]
    P --> R[Prediction CSV]
    N --> S[Evaluation CSV]

    K --> T[H5 and PKL Models]
    O --> U[YAML and JSON Files]
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data processing and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning algorithms |
| TensorFlow | Deep learning framework |
| Keras | Neural network development |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization |
| H5Py | HDF5 model storage |
| PyYAML | Configuration management |
| JSON | Metadata and result storage |
| Jupyter Notebook | Development environment |
| AIS | Nature-inspired optimization |
| PSO | Swarm intelligence optimization |

---

## 🧹 Data Preprocessing

The preprocessing pipeline converts raw dairy development data into machine learning-compatible numerical features.

### Numerical Range Handling

Some dataset values are represented as ranges.

For example:

```text
31 to 36
31-36
```

These values are converted into their midpoint.

```math
Midpoint = \frac{LowerBound + UpperBound}{2}
```

For example:

```math
Midpoint = \frac{31 + 36}{2} = 33.5
```

### Measurement Unit Handling

Values containing measurement units are converted into numerical representations.

```text
90 MT / Day → 90
```

The original reported values are preserved during preprocessing.

### Missing Value Handling

Records containing invalid or missing numerical values are excluded.

Records with non-positive base-year values are excluded because percentage growth cannot be reliably calculated using a zero or invalid denominator.

### Feature Encoding

Categorical variables are transformed using one-hot encoding.

### Feature Scaling

StandardScaler is used to standardize numerical features.

```math
z = \frac{x-\mu}{\sigma}
```

Where:

- `x` represents the original feature value.
- `μ` represents the feature mean.
- `σ` represents the standard deviation.
- `z` represents the standardized feature.

---

## 📈 Feature Engineering

The following features are generated during preprocessing.

| Feature | Description |
|---|---|
| Category | Dairy indicator category |
| Unit | Identified measurement unit |
| Log_Base_Value | Log-transformed base-year value |
| Absolute_Change | Difference between financial years |
| Growth_Rate | Percentage change between years |
| Growth_Factor | Ratio of current and base values |
| Performance_Index | Normalized indicator index |
| Development_Status | Increased, decreased, or stable |
| Predicted_Growth_Rate | Model-generated scenario growth |
| Projected_2017_18 | Experimental projected indicator value |

Only baseline information, category, and measurement-unit features are used as model inputs.

Current-year growth is used as the regression target to avoid direct target leakage.

### Absolute Change

```math
AbsoluteChange = V_{current} - V_{base}
```

### Growth Rate

```math
GrowthRate = \frac{V_{current}-V_{base}}{V_{base}}\times100
```

### Growth Factor

```math
GrowthFactor = \frac{V_{current}}{V_{base}}
```

### Normalized Indicator Index

```math
PerformanceIndex = \frac{V_{current}}{V_{base}}\times100
```

### Experimental Scenario Projection

```math
V_{projected} = V_{current}\left(1+\frac{G_{predicted}}{100}\right)
```

Where:

- `Vbase` is the base-year indicator value.
- `Vcurrent` is the current-year indicator value.
- `Gpredicted` is the predicted percentage growth.
- `Vprojected` is the experimental scenario value.

---

## 🥛 Dairy Indicator Categories

| Category | Description |
|---|---|
| Cooperative Development | Cooperative societies and membership |
| Milk Production | Milk production-related indicators |
| Milk Procurement | Milk collection and procurement |
| Milk Marketing | Milk marketing-related indicators |
| Infrastructure | Cooling, processing and storage capacity |
| Supply Chain | Milk collection and distribution routes |
| Administration | Dairy unions and administrative bodies |
| Other | Additional dairy development indicators |

The categories are assigned using rule-based keyword matching.

---

## 🤖 Machine Learning Algorithms

### 1. Linear Regression

Linear Regression establishes a linear relationship between input features and the target growth rate.

```math
y = \beta_0+\beta_1x_1+\beta_2x_2+\cdots+\beta_nx_n
```

It provides a conventional regression benchmark.

### 2. Ridge Regression

Ridge Regression introduces L2 regularization to control model complexity.

```math
J(w)=\sum_{i=1}^{n}(y_i-\hat{y}_i)^2+\alpha\sum_{j=1}^{p}w_j^2
```

The regularization parameter is optimized using AIS and PSO.

### 3. Decision Tree Regression

Decision Tree Regression divides the feature space into smaller regions using decision rules.

Features:

- Nonlinear relationship modelling.
- Rule-based prediction.
- Interpretable decision structure.
- Configurable tree depth.

### 4. Random Forest Regression

Random Forest combines multiple decision trees to produce ensemble predictions.

```math
\hat{y}=\frac{1}{T}\sum_{i=1}^{T}h_i(x)
```

Features:

- Ensemble learning.
- Nonlinear regression.
- Reduced dependence on individual trees.
- Configurable tree depth and ensemble size.

### 5. Gradient Boosting Regression

Gradient Boosting sequentially constructs weak learners to reduce prediction errors.

```math
F_m(x)=F_{m-1}(x)+\eta h_m(x)
```

Where `η` represents the learning rate.

### 6. Support Vector Regression

SVR identifies a regression function while controlling deviations using an epsilon-insensitive loss function.

The optimized parameters include:

- Regularization parameter C.
- Kernel coefficient gamma.
- Epsilon.
- RBF kernel.

### 7. Artificial Neural Network

The ANN learns nonlinear relationships between dairy development features and percentage growth.

The baseline neural network uses the following architecture:

```text
Input Layer
    ↓
Dense Layer - 16 Neurons
    ↓
ReLU Activation
    ↓
Dropout Layer
    ↓
Dense Layer - 8 Neurons
    ↓
ReLU Activation
    ↓
Dense Layer - 4 Neurons
    ↓
Output Layer - 1 Neuron
```

The AIS and PSO variants use optimized hidden-layer sizes, learning rates, and regularization parameters.

### 8. No-Growth Baseline

A DummyRegressor predicting zero percentage growth is included as a reference.

This helps determine whether the trained models provide useful predictive information beyond assuming that indicators remain unchanged.

---

## 🧬 Artificial Immune System (AIS)

Artificial Immune Systems are computational optimization techniques inspired by biological immune systems.

The project implements the **Clonal Selection Algorithm (CLONALG)** to optimize machine learning hyperparameters.

### AIS Workflow

```mermaid
flowchart TD
    A[Initialize Antibody Population] --> B[Evaluate Antibody Fitness]
    B --> C[Select High Affinity Antibodies]
    C --> D[Clonal Expansion]
    D --> E[Affinity Based Hypermutation]
    E --> F[Evaluate Mutated Antibodies]
    F --> G[Update Immune Memory]
    G --> H[Select Surviving Antibodies]
    H --> I[Random Antibody Injection]
    I --> J{Maximum Generations Reached?}
    J -->|No| B
    J -->|Yes| K[Best Hyperparameters]
    K --> L[Train Optimized Model]
```

### AIS Optimization Components

- Antibody population initialization.
- Affinity evaluation.
- High-affinity antibody selection.
- Clonal expansion.
- Affinity-based mutation.
- Immune memory preservation.
- Random antibody injection.
- Best solution selection.

### AIS Fitness Function

The optimization objective is to minimize cross-validation Mean Absolute Error.

```math
Fitness=\frac{1}{K}\sum_{k=1}^{K}MAE_k
```

Lower fitness values represent better performance on the training cross-validation folds.

### AIS Configuration

| Parameter | Value |
|---|---:|
| Population Size | 12 |
| Generations | 15 |
| Selection Size | 4 |
| Clone Factor | 3 |
| Mutation Rate | 0.15 |
| Random Injection | 2 |
| Cross-Validation Folds | 4 |
| Random Seed | 42 |
| Optimization Objective | Minimize MAE |

### AIS Optimized Models

- AIS Ridge Regression.
- AIS Decision Tree.
- AIS Random Forest.
- AIS Gradient Boosting.
- AIS Support Vector Regression.
- AIS Artificial Neural Network.
- AIS-Guided Keras ANN.

All AIS-generated output files use the following prefix:

```text
ais_
```

The Keras ANN uses hyperparameters transferred from the AIS-optimized Scikit-learn MLP and is evaluated separately.

---

## 🐝 Particle Swarm Optimization (PSO)

Particle Swarm Optimization is a population-based optimization technique inspired by the collective behavior of birds and fish.

Each particle represents a candidate machine learning hyperparameter configuration.

Particles iteratively update their positions using their personal best solutions and the global best solution discovered by the swarm.

### PSO Workflow

```mermaid
flowchart TD
    A[Initialize Particle Swarm] --> B[Initialize Positions and Velocities]
    B --> C[Evaluate Particle Fitness]
    C --> D[Update Personal Best]
    D --> E[Update Global Best]
    E --> F[Update Particle Velocity]
    F --> G[Update Particle Position]
    G --> H{Maximum Iterations Reached?}
    H -->|No| C
    H -->|Yes| I[Best Hyperparameters]
    I --> J[Train Optimized Model]
```

### Velocity Update Equation

```math
v_i^{t+1}=wv_i^t+c_1r_1(p_i-x_i^t)+c_2r_2(g-x_i^t)
```

### Position Update Equation

```math
x_i^{t+1}=x_i^t+v_i^{t+1}
```

Where:

- `w` is the inertia weight.
- `c1` is the cognitive coefficient.
- `c2` is the social coefficient.
- `r1` and `r2` are random numbers.
- `pi` is the personal best position.
- `g` is the global best position.
- `vi` is the particle velocity.
- `xi` is the particle position.

### PSO Configuration

| Parameter | Value |
|---|---:|
| Swarm Size | 20 |
| Maximum Iterations | 20 |
| Maximum Inertia Weight | 0.9 |
| Minimum Inertia Weight | 0.4 |
| Cognitive Coefficient | 1.5 |
| Social Coefficient | 1.5 |
| Velocity Limit | 0.2 |
| Cross-Validation Folds | 4 |
| Random Seed | 42 |
| Optimization Objective | Minimize MAE |

### PSO Optimized Models

- PSO Ridge Regression.
- PSO Decision Tree.
- PSO Random Forest.
- PSO Gradient Boosting.
- PSO Support Vector Regression.
- PSO Artificial Neural Network.
- PSO-Guided Keras ANN.

All PSO-generated files use the following prefix:

```text
pso_
```

The Keras ANN uses hyperparameters transferred from the PSO-optimized Scikit-learn MLP and is evaluated independently.

---

## ⚙️ Hyperparameter Optimization

| Model | Optimized Hyperparameters |
|---|---|
| Ridge Regression | Alpha |
| Decision Tree | Maximum depth, minimum samples split, minimum samples leaf |
| Random Forest | Number of estimators, maximum depth, minimum samples leaf |
| Gradient Boosting | Number of estimators, learning rate, maximum depth, minimum samples leaf |
| SVR | C, gamma, epsilon |
| ANN | Hidden neurons, alpha, learning rate |

Both AIS and PSO evaluate candidate hyperparameters using training cross-validation.

The held-out test dataset is not used during hyperparameter optimization.

---

## 📏 Model Evaluation Metrics

### Mean Absolute Error (MAE)

```math
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
```

MAE measures the average absolute difference between actual and predicted growth rates.

### Mean Squared Error (MSE)

```math
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
```

MSE penalizes larger prediction errors.

### Root Mean Squared Error (RMSE)

```math
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
```

RMSE measures prediction error in the same units as the regression target.

### Coefficient of Determination (R²)

```math
R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
```

R² evaluates predictive performance relative to a constant mean predictor.

| Metric | Preferred Value |
|---|---|
| MAE | Lower |
| MSE | Lower |
| RMSE | Lower |
| R² | Closer to 1 |
| Cross-Validation MAE | Lower |

Negative R² values are valid and indicate performance worse than the constant mean reference on the evaluated dataset.

---

## 🔬 Experimental Configuration

| Configuration | Value |
|---|---|
| Training Dataset | Approximately 75% |
| Testing Dataset | Approximately 25% |
| Cross-Validation | 4-Fold |
| Random Seed | 42 |
| Feature Scaling | StandardScaler |
| Categorical Encoding | One-Hot Encoding |
| Numerical Transformation | Log1p |
| Regression Target | Percentage Growth Rate |
| Model Selection | Training CV MAE |
| ANN Optimizer | Adam |
| ANN Loss Function | Mean Squared Error |
| Baseline ANN Maximum Epochs | 150 |
| Optimized ANN Maximum Epochs | 200 |
| ANN Batch Size | 4 |
| Early Stopping | Enabled |
| Graph Resolution | 300 DPI |

---

## 🔄 Baseline vs AIS vs PSO

| Feature | Baseline ML | AIS | PSO |
|---|---|---|---|
| Machine Learning | Yes | Yes | Yes |
| Deep Learning | Yes | Yes | Yes |
| Hyperparameter Optimization | No | Yes | Yes |
| Nature-Inspired Optimization | No | Yes | Yes |
| Clonal Selection | No | Yes | No |
| Hypermutation | No | Yes | No |
| Immune Memory | No | Yes | No |
| Swarm Intelligence | No | No | Yes |
| Personal Best | No | No | Yes |
| Global Best | No | No | Yes |
| Convergence Analysis | No | Yes | Yes |
| Model Evaluation | Yes | Yes | Yes |
| Scenario Projection | Yes | Yes | Yes |
| H5 Export | Yes | Yes | Yes |
| PKL Export | Yes | Yes | Yes |
| YAML Export | Yes | Yes | Yes |
| JSON Export | Yes | Yes | Yes |
| CSV Export | Yes | Yes | Yes |
| Output Prefix | None | ais_ | pso_ |

Actual performance comparisons should be based on the generated evaluation CSV files rather than assuming that an optimization algorithm always improves test performance.

---

## 📁 Project Directory Structure

```text
AI-Based Dairy Development and Milk Supply Chain Performance Analysis/
│
├── dairy_development_2018.csv
├── README.md
│
├── dairy_development_model.h5
├── dairy_development_model.pkl
├── dairy_development_config.yaml
├── dairy_development_metadata.json
├── performance_summary.json
│
├── accuracy_graph.png
├── heatmap.png
├── comparison_graph.png
├── result_graph.png
├── prediction_graph.png
├── actual_vs_predicted_graph.png
├── ann_training_loss.png
├── ann_mae_graph.png
├── growth_analysis.png
├── category_analysis.png
├── development_status.png
├── scenario_comparison.png
│
├── results.csv
├── predictions.csv
├── category_analysis.csv
├── dairy_indicator_analysis.csv
│
├── ais_dairy_development_model.h5
├── ais_dairy_development_model.pkl
├── ais_dairy_development_config.yaml
├── ais_dairy_development_metadata.json
├── ais_performance_summary.json
│
├── ais_accuracy_graph.png
├── ais_heatmap.png
├── ais_comparison_graph.png
├── ais_result_graph.png
├── ais_prediction_graph.png
├── ais_actual_vs_predicted_graph.png
├── ais_convergence_graph.png
├── ais_fitness_graph.png
├── ais_ann_training_loss.png
├── ais_ann_mae_graph.png
├── ais_growth_analysis.png
├── ais_category_analysis.png
├── ais_development_status.png
├── ais_scenario_comparison.png
│
├── ais_results.csv
├── ais_predictions.csv
├── ais_test_predictions.csv
├── ais_convergence_results.csv
├── ais_optimized_parameters.csv
├── ais_category_analysis.csv
├── ais_dairy_indicator_analysis.csv
│
├── pso_dairy_development_model.h5
├── pso_dairy_development_model.pkl
├── pso_dairy_development_config.yaml
├── pso_dairy_development_metadata.json
├── pso_performance_summary.json
│
├── pso_accuracy_graph.png
├── pso_heatmap.png
├── pso_comparison_graph.png
├── pso_result_graph.png
├── pso_prediction_graph.png
├── pso_actual_vs_predicted_graph.png
├── pso_convergence_graph.png
├── pso_swarm_fitness_graph.png
├── pso_fitness_graph.png
├── pso_ann_training_loss.png
├── pso_ann_mae_graph.png
├── pso_growth_analysis.png
├── pso_category_analysis.png
├── pso_development_status.png
├── pso_scenario_comparison.png
├── pso_normalized_projection_graph.png
│
├── pso_results.csv
├── pso_predictions.csv
├── pso_test_predictions.csv
├── pso_convergence_results.csv
├── pso_optimized_parameters.csv
├── pso_category_analysis.csv
└── pso_dairy_indicator_analysis.csv
```

The complete workflow is designed to generate 75 output files, excluding the original dataset, README, and any notebook or Python source files.

---

## 📦 Installation

### Prerequisites

- Python 3.10 or a compatible newer version.
- Jupyter Notebook or JupyterLab.
- Compatible TensorFlow installation.
- Basic knowledge of Python and machine learning.

### Create a Virtual Environment

```bash
python -m venv dairy_env
```

Activate the environment on Windows:

```bash
dairy_env\Scripts\activate
```

Activate the environment on Linux or macOS:

```bash
source dairy_env/bin/activate
```

### Install Dependencies

```bash
pip install pandas numpy scikit-learn tensorflow
pip install matplotlib seaborn joblib h5py pyyaml
pip install notebook
```

Alternatively, install all dependencies together:

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn joblib h5py pyyaml notebook
```

### Launch Jupyter Notebook

```bash
jupyter notebook
```

---

## ▶️ How to Run the Project

### Step 1: Prepare the Dataset

Place the following dataset in the project directory:

```text
dairy_development_2018.csv
```

### Step 2: Configure the Dataset Path

Update the base directory in the Python code.

```python
BASE_DIR = (
    r"C:\Users\sagni\Downloads"
    r"\AI-Based Dairy Development and Milk Supply Chain Performance Analysis"
)
```

For a portable repository, the following configuration can also be used when running from the project root:

```python
from pathlib import Path

BASE_DIR = str(Path.cwd())
```

### Step 3: Execute Baseline Machine Learning

Run the baseline training implementation to generate:

- Trained regression models.
- Artificial Neural Network.
- H5 model.
- PKL model.
- YAML configuration.
- JSON metadata.

### Step 4: Generate Baseline Visualizations

Run the visualization implementation to generate:

- Accuracy graph.
- Correlation heatmap.
- Model comparison graph.
- Result CSV and graph.
- Prediction CSV and graph.
- ANN training graphs.
- Growth analysis.

### Step 5: Execute AIS Optimization

Run the standalone AIS implementation.

All AIS results will be saved with the `ais_` prefix.

### Step 6: Execute PSO Optimization

Run the standalone PSO implementation.

All PSO results will be saved with the `pso_` prefix.

### Step 7: Analyze Results

Compare the following evaluation files:

```text
results.csv
ais_results.csv
pso_results.csv
```

Compare the following prediction files:

```text
predictions.csv
ais_predictions.csv
pso_predictions.csv
```

---

## 💾 Saved Model Formats

### H5 Model

The HDF5 file stores the trained Keras neural network.

```python
from tensorflow.keras.models import load_model

model = load_model(
    "dairy_development_model.h5",
    compile=False
)

model.summary()
```

AIS model:

```python
ais_model = load_model(
    "ais_dairy_development_model.h5",
    compile=False
)
```

PSO model:

```python
pso_model = load_model(
    "pso_dairy_development_model.h5",
    compile=False
)
```

The corresponding feature and target scalers stored in the PKL bundle must be used when generating predictions.

### PKL Model

The PKL file contains trained machine learning models, preprocessing objects, feature information, evaluation metrics, and the selected model.

```python
import joblib

bundle = joblib.load(
    "dairy_development_model.pkl"
)

best_model = bundle["best_model"]

print(bundle["best_model_name"])
print(bundle["features"])
```

Load AIS models:

```python
ais_bundle = joblib.load(
    "ais_dairy_development_model.pkl"
)

ais_best_model = ais_bundle["best_model"]

print(ais_bundle["best_parameters"])
```

Load PSO models:

```python
pso_bundle = joblib.load(
    "pso_dairy_development_model.pkl"
)

pso_best_model = pso_bundle["best_model"]

print(pso_bundle["best_parameters"])
```

Only load trusted PKL files because pickle-based serialization can execute arbitrary code during deserialization.

### YAML Configuration

YAML files store project settings, training configurations, optimization parameters, dataset information, and model selection details.

```python
import yaml

with open(
    "dairy_development_config.yaml",
    "r",
    encoding="utf-8"
) as file:
    config = yaml.safe_load(file)

print(config)
```

### JSON Metadata

JSON files contain model performance information, project metadata, dairy development statistics, training history, and scenario projections.

```python
import json

with open(
    "dairy_development_metadata.json",
    "r",
    encoding="utf-8"
) as file:
    metadata = json.load(file)

print(metadata)
```

---

## 📊 Generated Visualizations

| Visualization | Description |
|---|---|
| accuracy_graph.png | Baseline R² performance comparison |
| heatmap.png | Spearman correlation heatmap |
| comparison_graph.png | MAE and RMSE comparison |
| result_graph.png | Combined evaluation metrics |
| prediction_graph.png | Historical and projected growth |
| actual_vs_predicted_graph.png | Normalized baseline indicator comparison |
| ann_training_loss.png | ANN training and validation loss |
| ann_mae_graph.png | ANN training and validation MAE |
| growth_analysis.png | Historical indicator growth |
| category_analysis.png | Category-wise growth analysis |
| development_status.png | Indicator status distribution |
| scenario_comparison.png | Comparison of experimental scenarios |
| ais_convergence_graph.png | AIS optimization convergence |
| ais_fitness_graph.png | AIS fitness comparison |
| pso_convergence_graph.png | PSO optimization convergence |
| pso_swarm_fitness_graph.png | Mean swarm fitness evolution |
| pso_fitness_graph.png | PSO fitness comparison |
| pso_normalized_projection_graph.png | Normalized PSO projections |

All visualization files are saved at 300 DPI.

---

## 📑 Results and Prediction Analysis

### Evaluation Results

The evaluation CSV files contain:

- Model name.
- Mean Absolute Error.
- Mean Squared Error.
- Root Mean Squared Error.
- R² score.
- Cross-validation MAE.
- Model ranking.
- Selected model indicator.

### Prediction Results

The prediction CSV files contain:

- Dairy indicator description.
- Indicator category.
- Measurement unit.
- Historical indicator values.
- Historical percentage growth.
- Model-specific predicted growth.
- Model-specific projected values.
- Selected model predictions.
- Historical trend scenario.
- Stable scenario.
- Experimental scenario projection.

### AIS and PSO Optimization Results

The optimization-specific CSV files contain:

- Optimized hyperparameters.
- Best cross-validation fitness.
- Optimization convergence history.
- Held-out test predictions.
- PSO mean swarm fitness.

---

## 📈 Compare Baseline, AIS and PSO Results

The following Python code can be used to inspect the performance of all three implementations.

```python
import pandas as pd

baseline = pd.read_csv("results.csv")
ais = pd.read_csv("ais_results.csv")
pso = pd.read_csv("pso_results.csv")

baseline["Approach"] = "Baseline"
ais["Approach"] = "AIS"
pso["Approach"] = "PSO"

combined = pd.concat(
    [baseline, ais, pso],
    ignore_index=True
)

columns = [
    "Approach",
    "Model",
    "MAE",
    "MSE",
    "RMSE",
    "R2_Score",
    "CV_MAE"
]

print(
    combined[columns].sort_values("RMSE")
)
```

To inspect the models selected through training cross-validation:

```python
selected = combined[
    combined["Selected_By_Training_CV"] == True
]

print(selected[columns])
```

The test-set comparison is exploratory. It should not be repeatedly used to tune models or select new hyperparameters.

---

## 🌍 Potential Applications

### Dairy Industry

- Dairy development monitoring.
- Milk production trend analysis.
- Dairy infrastructure assessment.
- Milk procurement analysis.
- Milk distribution network assessment.

### Government and Public Administration

- Exploratory agricultural policy analysis.
- Cooperative society monitoring.
- Rural development assessment.
- Dairy infrastructure planning.
- Historical indicator reporting.

### Supply Chain Management

- Milk collection route analysis.
- Distribution network assessment.
- Cooling infrastructure analysis.
- Milk processing capacity assessment.
- Experimental supply chain planning.

### Research and Education

- Machine learning regression experiments.
- Nature-inspired optimization research.
- Comparative algorithm analysis.
- Artificial neural network experimentation.
- Agricultural data science.
- Academic projects and research prototypes.

---

## 💡 Project Advantages

- Integrates conventional machine learning and deep learning.
- Implements AIS and PSO from scratch.
- Supports multiple regression algorithms.
- Provides automated hyperparameter optimization.
- Includes a no-growth reference model.
- Preserves separate baseline, AIS, and PSO outputs.
- Supports reusable model serialization.
- Generates high-resolution visualizations.
- Provides structured CSV and JSON results.
- Supports reproducible experimental configurations.
- Demonstrates nature-inspired optimization in agricultural analytics.

---

## ⚠️ Limitations

- The original dataset contains only 23 heterogeneous indicators.
- Only two financial years are available.
- The dataset is insufficient for reliable long-term time-series forecasting.
- The machine learning models are experimental.
- Indicator-level train-test splitting does not establish temporal forecasting performance.
- Numerical ranges are represented using their midpoint.
- Rule-based indicator categorization may require manual verification.
- Measurement units may require additional domain-specific normalization.
- AIS and PSO do not guarantee improved held-out test performance.
- Neural networks may overfit because of the limited sample size.
- The Keras optimization variants use transferred MLP hyperparameters.
- R² should not be interpreted as classification accuracy.
- Correlations do not establish causal relationships.
- An increase in an indicator does not necessarily represent an improvement.
- Mean indicator growth is not equivalent to overall dairy sector growth.
- Scenario projections should not be treated as validated future forecasts.
- Supply chain optimization would require additional route, demand, cost, and capacity data.

---

## 🔮 Future Enhancements

- Integration of multi-year dairy development datasets.
- State-wise and district-wise dairy analysis.
- Real-time milk production monitoring.
- Milk demand forecasting.
- Seasonal dairy production analysis.
- LSTM-based time-series forecasting.
- GRU-based forecasting.
- Transformer-based dairy analytics.
- Hybrid AIS-PSO optimization.
- Genetic Algorithm optimization.
- Ant Colony Optimization.
- Multi-objective supply chain optimization.
- Milk transportation route optimization.
- Cold-chain infrastructure optimization.
- Geographic Information System integration.
- Explainable AI using SHAP and LIME.
- Interactive Streamlit dashboard.
- REST API deployment.
- Cloud-based model deployment.
- Integration with IoT-based dairy monitoring systems.

---

## 🔬 Research Scope

The project can be extended into a research framework for evaluating nature-inspired optimization algorithms in dairy development analytics.

### Proposed Research Title

**A Comparative Study of Artificial Immune Systems and Particle Swarm Optimization for AI-Based Dairy Development and Milk Supply Chain Performance Analysis**

### Research Directions

- Comparative evaluation of AIS and PSO.
- Hyperparameter optimization efficiency.
- Optimization convergence behavior.
- Model generalization under limited data.
- Dairy indicator growth modelling.
- Multi-year dairy development forecasting.
- Hybrid nature-inspired optimization.
- Sustainable dairy supply chain management.

A combined AIS-PSO hybrid algorithm is proposed as a future extension and is not implemented in the current standalone AIS and PSO pipelines.

---

## 📚 References

1. Kennedy, J., and Eberhart, R. (1995). Particle Swarm Optimization. Proceedings of the IEEE International Conference on Neural Networks.

2. de Castro, L. N., and Von Zuben, F. J. (2002). Learning and Optimization Using the Clonal Selection Principle. IEEE Transactions on Evolutionary Computation.

3. Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.

4. Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. The Annals of Statistics.

5. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research.

6. TensorFlow Documentation: https://www.tensorflow.org/

7. Scikit-learn Documentation: https://scikit-learn.org/

8. Pandas Documentation: https://pandas.pydata.org/

9. NumPy Documentation: https://numpy.org/

10. Matplotlib Documentation: https://matplotlib.org/

---

## 🤝 Contributions

Contributions are welcome to improve the project.

Potential contributions include:

- Additional dairy development datasets.
- Improved preprocessing techniques.
- New machine learning algorithms.
- Improved optimization algorithms.
- Statistical validation.
- Interactive visualizations.
- Documentation improvements.
- Model deployment.
- Dairy domain expertise.

---

## 👨‍💻 Author

### Sagnik Patra

**Assistant Professor — Department of Computer Science and Engineering**

KIET Group of Institutions, Ghaziabad, Delhi NCR, India.

**Research Interests:**

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Data Science
- Artificial Immune Systems
- Particle Swarm Optimization
- Nature-Inspired Computing
- Intelligent Supply Chain Systems

### Connect

- GitHub: https://github.com/sagnik1-patra
- Portfolio: https://starlit-tapioca-a316b7.netlify.app/

---

## 📜 License

A software license has not yet been specified for this project.

Users should obtain appropriate permission before redistribution or commercial use and verify the original dataset's usage conditions.

---

## ⭐ Support

If you find this project useful:

- Star the repository.
- Share the project.
- Suggest improvements.
- Report issues.
- Contribute to its development.

---

## 🏁 Conclusion

The **AI-Based Dairy Development and Milk Supply Chain Performance Analysis** project demonstrates the integration of machine learning, deep learning, Artificial Immune Systems, and Particle Swarm Optimization for exploratory dairy sector analytics.

By combining historical growth analysis, regression modelling, nature-inspired hyperparameter optimization, and automated visualization, the framework provides a foundation for investigating intelligent dairy development analysis.

The project can be extended using larger datasets, additional financial years, and operational supply chain information to support more reliable forecasting and optimization.

---

<p align="center">
  <b>Artificial Intelligence for Sustainable Dairy Development</b>
</p>

<p align="center">
  Machine Learning • Deep Learning • AIS • PSO • Data Science
</p>

<p align="center">
  Developed by Sagnik Patra
</p>
