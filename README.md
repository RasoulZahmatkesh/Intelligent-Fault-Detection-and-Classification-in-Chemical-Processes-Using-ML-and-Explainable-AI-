# Machine Learning-Based Fault Detection, Classification, and Explainable Process Monitoring

## Tennessee Eastman Process (TEP)


![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-red)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-MLP-purple)
![Explainable AI](https://img.shields.io/badge/XAI-SHAP-green)
![Status](https://img.shields.io/badge/Status-Completed%20Initial%20Version-success)

## 1. Project Overview

This project investigates the application of machine learning and explainable artificial intelligence (XAI) to fault detection and classification in chemical process systems.

The Tennessee Eastman Process (TEP), a widely used simulated chemical process benchmark, is used to develop and evaluate predictive models capable of identifying normal operating conditions and distinguishing between different process fault scenarios.

The project focuses on transforming multivariate process data into actionable classification results while investigating which process variables contribute most significantly to model predictions.

Four machine learning and deep learning approaches are evaluated:

- Logistic Regression
- Random Forest
- XGBoost
- Multilayer Perceptron (MLP)

XGBoost achieved the best validation performance among the evaluated models and was selected for final testing and explainability analysis.

However, the final test results revealed a noticeable generalization gap, highlighting the challenges of fault classification under different data distributions.

---

## 2. Project Objectives

The main objective is to develop a machine learning-based framework for monitoring simulated chemical process conditions.

The specific objectives are:

### 2.1. Fault Detection

Identify whether the process is operating under normal or abnormal conditions.

This is formulated as a binary classification problem:

- Normal
- Fault

### 2.2. Multiclass Fault Classification

Identify the specific operating condition among 22 classes:

- Class 0: Normal operation
- Classes 1–21: Different fault conditions

This enables the model to distinguish between individual fault categories rather than simply identifying abnormal operation.

### 2.3. Model Comparison

Evaluate different machine learning and deep learning algorithms using consistent training and validation datasets.

The objective is to identify the most suitable model based on multiple classification metrics rather than accuracy alone.

### 2.4. Explainable Artificial Intelligence

Apply SHAP (SHapley Additive exPlanations) to investigate the contribution of process variables to model predictions.

This provides insight into the relationship between input variables and the model's classification decisions.

### 2.5. Model Generalization

Evaluate the selected model on an independent test dataset to investigate how well it generalizes beyond the training and validation observations.

---

## 3. Dataset Description

The project uses the Tennessee Eastman Process dataset.

The dataset represents a simulated chemical process with multiple interacting process variables and different operating conditions.

### Dataset Characteristics

| Property | Value |
|---|---:|
| Total process variables | 52 |
| Measured variables (XMEAS) | 41 |
| Manipulated variables (XMV) | 11 |
| Total classification classes | 22 |
| Training observations | 10,580 |
| Validation observations | 2,116 |
| Test observations | 21,120 |

### Process Variables

The dataset contains two main groups of variables.

**Measured Variables (XMEAS)**

These represent measured process variables.

There are 41 measured variables:

- XMEAS_01
- XMEAS_02
- ...
- XMEAS_41

**Manipulated Variables (XMV)**

These represent manipulated process variables.

There are 11 manipulated variables:

- XMV_01
- XMV_02
- ...
- XMV_11

Together, these 52 variables form the input feature space for the classification models.

### Target Variable

The target variable is `fault_id`.

| Target | Description |
|---|---|
| 0 | Normal operating condition |
| 1–21 | Different fault conditions |

The classification task is therefore a 22-class supervised learning problem.

---

## 4. Data Preparation

Data preparation was performed before model development.

The main steps included:

1. Inspecting the original dataset files.
2. Identifying the structure and dimensions of each data file.
3. Correcting the orientation of the dataset where necessary.
4. Extracting the 52 process variables.
5. Assigning fault identifiers to individual observations.
6. Creating separate training and testing datasets.
7. Checking for missing and infinite values.
8. Saving the processed datasets as CSV files.

### Important Data Handling Decision

The normal training file contains 500 observations, while the other training files contain 480 observations each.

All 500 normal observations were preserved.

No observations were removed simply to force equal sample counts.

### Data Quality Results

| Check | Result |
|---|---|
| Missing values | 0 |
| Infinite values | 0 |
| Number of features | 52 |
| Number of classes | 22 |

The processed datasets were saved as:

- `data/processed/train.csv`
- `data/processed/test.csv`

---

## 5. Exploratory Data Analysis (EDA)

Exploratory data analysis was conducted to understand the statistical characteristics of the process variables.

The analysis included:

### 5.1. Descriptive Statistics

Calculation of:

- Mean
- Standard deviation
- Minimum
- Maximum
- Quartiles

### 5.2. Distribution Analysis

Histograms and boxplots were used to investigate the distributions of selected process variables.

This helped identify:

- Skewed distributions
- Differences in variable scales
- Potentially unusual observations
- Differences between normal and fault operating conditions

### 5.3. Correlation Analysis

A Pearson correlation matrix was generated to investigate linear relationships between process variables.

### 5.4. Fault-Based Analysis

Selected process variables were compared across different fault classes.

Standardized mean differences relative to the normal-class standard deviation were also investigated to identify variables with substantial shifts under particular fault conditions.

### EDA Findings

The analysis indicated that:

- Process variables have substantially different numerical scales.
- Some variables exhibit highly skewed distributions.
- Individual variables do not always provide sufficient separation between normal and abnormal conditions.
- Different fault classes can produce different patterns in the multivariate process data.

These findings support the use of multivariate machine learning models.

---

## 6. Data Splitting and Validation Strategy

The original training dataset was divided into training and validation subsets.

A chronological split was applied separately within each class using `sample_index`.

The first 80% of observations from each class were assigned to model training, while the remaining 20% were used for validation.

| Dataset | Observations |
|---|---:|
| Model Training | 8,464 |
| Validation | 2,116 |
| Final Testing | 21,120 |

The test dataset was kept separate from model training and validation.

### Important Consideration

The validation split was performed within individual source files.

Although this provides a chronological holdout, it does not represent a fully independent validation across multiple training runs.

The independent test dataset provides an additional evaluation of generalization.

---

## 7. Machine Learning Models

Four multiclass classification approaches were implemented and compared.

### 7.1. Logistic Regression

Logistic Regression was used as the initial baseline model.

A StandardScaler was included in the preprocessing pipeline because the input variables have different numerical scales.

The model provides a linear classification baseline against which more complex algorithms can be compared.

### 7.2. Random Forest

Random Forest was implemented using an ensemble of decision trees.

The model can capture nonlinear relationships and interactions between process variables.

Main configuration:

- Number of estimators: 300
- Maximum depth: None
- Maximum features: sqrt
- Random state: 42

### 7.3. XGBoost

XGBoost was implemented as a gradient-boosted decision tree model.

It was selected for its ability to model nonlinear relationships and complex feature interactions.

Main configuration:

- Objective: multi:softprob
- Number of classes: 22
- Number of estimators: 300
- Maximum depth: 6
- Learning rate: 0.05
- Subsample: 0.8
- Column sampling: 0.8
- Evaluation metric: multiclass log loss
- Random state: 42

XGBoost achieved the best validation results among the evaluated multiclass models.

### 7.4. Multilayer Perceptron (MLP)

A neural network was implemented using TensorFlow/Keras.

The architecture consisted of:

| Layer | Configuration |
|---|---|
| Input | 52 features |
| Dense 1 | 128 neurons, ReLU |
| Dropout 1 | 0.2 |
| Dense 2 | 64 neurons, ReLU |
| Dropout 2 | 0.2 |
| Dense 3 | 32 neurons, ReLU |
| Output | 22 neurons, Softmax |

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Sparse Categorical Crossentropy
- Batch size: 64
- Maximum epochs: 100
- Early stopping patience: 12

The MLP model was evaluated to investigate whether a neural network could outperform the classical machine learning approaches.

---

## 8. Model Evaluation Metrics

Multiple evaluation metrics were used because accuracy alone may not adequately describe multiclass classification performance.

### Accuracy

Measures the proportion of correctly classified observations.

### Precision

Measures the proportion of predicted samples belonging to a class that actually belong to that class.

### Recall

Measures the proportion of actual samples of a class correctly identified by the model.

### F1-Score

The harmonic mean of precision and recall.

### Macro F1-Score

Calculates F1 independently for each class and then averages the results.

This metric is particularly useful for evaluating performance across all fault categories without allowing larger classes to dominate the result.

### Weighted F1-Score

Calculates the average F1-score while accounting for the number of observations in each class.

### Balanced Accuracy

Calculates the average recall across all classes.

These metrics were used to obtain a more comprehensive evaluation of model performance.

---

## 9. Model Comparison Results

All four multiclass models were evaluated on the same validation dataset.

### Validation Performance

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Logistic Regression | 48.68% | 44.97% | 44.93% |
| Random Forest | 66.59% | 67.12% | 67.02% |
| XGBoost | **72.12%** | **72.02%** | **71.91%** |
| MLP Neural Network | 65.83% | 64.82% | 64.75% |

### Model Selection

XGBoost achieved the highest validation scores across all three reported metrics.

It was therefore selected as the final multiclass model for independent test evaluation.

The results also indicate that nonlinear tree-based ensemble methods performed better than the linear baseline and the evaluated MLP architecture.

---

## 10. Binary Fault Detection

In addition to multiclass classification, a separate binary XGBoost model was developed.

The target was transformed into:

- 0: Normal
- 1: Fault

Class-balanced sample weights were used during training.

The model was evaluated using:

- Accuracy
- Balanced Accuracy
- Normal Recall
- Fault Recall
- Fault Precision
- Macro F1

The initial binary model achieved high fault recall but poor normal-class recall.

Threshold analysis was subsequently performed using validation probabilities.

At the best observed threshold in the evaluated threshold grid (0.95), the results were:

| Metric | Value |
|---|---:|
| Accuracy | 80.62% |
| Balanced Accuracy | 65.60% |
| Normal Recall | 49.00% |
| Fault Recall | 82.19% |
| Fault Precision | 97.01% |
| Macro F1 | 54.14% |

### Interpretation

The binary model demonstrated that identifying abnormal conditions is not necessarily equivalent to accurately distinguishing both normal and fault conditions.

Despite high fault precision, normal-class detection remained limited.

Therefore, the binary model is treated as an additional experimental component rather than the primary final model.

---

## 11. Explainable AI (SHAP)

SHAP was applied to investigate the contribution of individual process variables to XGBoost predictions.

A validation sample of 200 observations was used for the SHAP analysis.

The resulting SHAP array had the following dimensions:

`(200, 52, 22)`

This represents:

- 200 observations
- 52 input features
- 22 output classes

### Global Feature Importance

Mean absolute SHAP values were aggregated across observations and classes to obtain global feature importance.

### Top 15 Global SHAP Features

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | XMV_04 | 0.428457 |
| 2 | XMV_10 | 0.407346 |
| 3 | XMEAS_21 | 0.292937 |
| 4 | XMV_09 | 0.285915 |
| 5 | XMEAS_01 | 0.270601 |
| 6 | XMEAS_18 | 0.258039 |
| 7 | XMEAS_19 | 0.234712 |
| 8 | XMEAS_38 | 0.170228 |
| 9 | XMEAS_20 | 0.158189 |
| 10 | XMV_05 | 0.152892 |
| 11 | XMEAS_16 | 0.138388 |
| 12 | XMV_11 | 0.135450 |
| 13 | XMV_03 | 0.134889 |
| 14 | XMEAS_13 | 0.131006 |
| 15 | XMEAS_22 | 0.130675 |

### Key Observations

The SHAP analysis identified both manipulated and measured process variables among the most influential features.

In particular:

- XMV_04
- XMV_10
- XMEAS_21
- XMV_09
- XMEAS_01

were among the most important variables.

This suggests that the model relies on information from both measured process behavior and manipulated process variables.

### Interpretation Limitations

SHAP values explain model predictions; they do not establish causal relationships.

The importance of a variable should not automatically be interpreted as proof that it physically causes a particular fault.

Further process-specific investigation using authoritative TEP documentation would be required for physical interpretation.

---

## 12. Final Test Evaluation

After selecting XGBoost based on validation performance, the model was evaluated on the separate test dataset.

The test dataset contains 21,120 observations, with 960 observations per class.

### Final Test Results

| Metric | Test Performance |
|---|---:|
| Accuracy | 57.73% |
| Balanced Accuracy | 57.73% |
| Macro F1 | 60.65% |
| Weighted F1 | 60.65% |

### Class-Level Performance

Some fault classes achieved strong classification performance, while others remained challenging.

**Strong-performing classes:**

| Class | F1-Score |
|---|---:|
| Fault 6 | 90.91% |
| Fault 21 | 90.47% |
| Fault 7 | 90.14% |
| Fault 1 | 89.51% |
| Fault 14 | 88.52% |

**Challenging classes:**

| Class | F1-Score |
|---|---:|
| Fault 9 | 11.08% |
| Normal | 14.43% |
| Fault 15 | 14.90% |
| Fault 3 | 17.09% |
| Fault 13 | 21.75% |

### Generalization Gap

The final test performance was lower than the validation performance.

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 72.12% | 57.73% |
| Macro F1 | 72.02% | 60.65% |
| Weighted F1 | 71.91% | 60.65% |

This difference indicates that the model does not generalize equally well across the evaluated datasets.

Potential explanations include differences in temporal behavior and data distributions between the training and test files.

These explanations are hypotheses and require additional investigation before a specific cause can be established.

The test results are reported as observed and have not been used to retune the selected model.

---

## 13. Key Findings

The main findings of this project are:

1. The 52 process variables contain useful information for identifying different operating conditions.
2. Nonlinear ensemble models outperformed the evaluated linear baseline.
3. XGBoost achieved the best validation performance among the four evaluated multiclass models.
4. Model performance varies substantially between fault categories.
5. SHAP identified several measured and manipulated variables with high global predictive contribution.
6. The independent test results revealed a generalization gap.
7. High overall classification performance does not necessarily imply reliable detection of every individual fault.

The project demonstrates both the potential and the limitations of applying machine learning to simulated chemical process monitoring.

---

## 14. Project Structure

```text
chemical-ml-project/
│
├── app/
│
├── data/
│   ├── raw/
│   │   └── chemical-ml-data/
│   │
│   └── processed/
│       ├── train.csv
│       └── test.csv
│
├── models/
│   ├── logistic_regression_baseline.joblib
│   ├── random_forest_baseline.joblib
│   ├── xgboost_baseline.joblib
│   ├── mlp_model.keras
│   ├── mlp_scaler.joblib
│   ├── binary_fault_detection_xgboost.joblib
│   ├── final_xgboost_model.joblib
│   └── final_model_metadata.json
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   ├── final_test_metrics.csv
│   ├── final_classification_report.csv
│   ├── xgboost_feature_importance.csv
│   └── shap_global_importance.csv
│
├── src/
│   ├── inspect_tep.py
│   └── prepare_tep.py
│
├── tests/
│
├── README.md
└── requirements.txt
```

---

## 15. Technologies and Libraries

The project was developed using Python and the following libraries:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | Gradient boosting classification |
| TensorFlow / Keras | Neural network implementation |
| SHAP | Model explainability |
| Joblib | Model persistence |

Development and experimentation were conducted in Google Colab, with project files stored in Google Drive.

---

## 16. Reproducibility and Usage

### Requirements

Python 3.13 was used in the development environment.

Install the required libraries using:

```bash
pip install -r requirements.txt
```

### Data Preparation

Place the original TEP dataset files in:

```text
data/raw/chemical-ml-data/
```

Run the dataset inspection script:

```bash
python src/inspect_tep.py
```

Prepare the processed training and test datasets:

```bash
python src/prepare_tep.py
```

### Model Usage

The final trained XGBoost model is saved as:

```text
models/final_xgboost_model.joblib
```

A basic prediction example:

```python
import joblib
import pandas as pd

model = joblib.load(
    "models/final_xgboost_model.joblib"
)

# Example input must contain all 52 features
# in the same order used during training.
sample = pd.DataFrame(
    [[0.0] * 52],
    columns=[
        f"XMEAS_{i:02d}" for i in range(1, 42)
    ] + [
        f"XMV_{i:02d}" for i in range(1, 12)
    ]
)

prediction = model.predict(sample)

print("Predicted fault class:", prediction[0])
```

The example input above is only a placeholder demonstrating the prediction interface. It is not a valid process observation.

---

## 17. Limitations and Future Improvements

This project represents an initial machine learning framework for simulated chemical process fault classification.

Several improvements can be considered in future development.

### 17.1. Generalization Improvement

Investigate the validation-test performance gap through:

- Distribution comparison
- Temporal analysis
- More robust validation strategies
- Evaluation across independent process runs

### 17.2. Fault-Specific Performance

Investigate difficult fault categories using:

- Class-specific error analysis
- Confusion matrix analysis
- Feature distribution comparison
- Targeted model evaluation

### 17.3. Temporal Modeling

The current primary models treat observations as individual feature vectors.

Future work could investigate temporal models such as:

- LSTM
- GRU
- Temporal Convolutional Networks

These approaches would require constructing appropriate time windows and preserving the temporal structure of the process data.

### 17.4. Explainability Improvements

Further SHAP analysis could investigate:

- Class-specific feature contributions
- Dependence plots
- Feature interactions
- Fault-specific explanations

### 17.5. Process Monitoring Application

A future extension could include a monitoring interface that accepts process measurements and displays:

- Predicted operating condition
- Predicted fault category
- Model confidence
- Important contributing variables

Such an application would require additional validation before any real industrial use.

---

## 18. Conclusion

This project developed and evaluated a machine learning framework for fault detection and multiclass fault classification using the Tennessee Eastman Process dataset.

Four different classification approaches were investigated, and XGBoost achieved the strongest validation performance.

SHAP was used to investigate the contribution of individual process variables to model predictions.

The independent test evaluation revealed a considerable performance gap, demonstrating that successful validation performance does not necessarily guarantee equivalent generalization to separate test data.

Rather than reporting only the strongest validation results, this project documents both the model's achievements and its limitations.

The work provides a foundation for further research into intelligent process monitoring, fault diagnosis, and explainable machine learning in chemical engineering.

---

## Author

**Rasoul**
Chemical Engineering | Machine Learning | Artificial Intelligence
Website: [rasoulzahmatkesh.ir](https://rasoulzahmatkesh.ir)

---

## Disclaimer

This project is an educational and research-oriented machine learning study based on a simulated chemical process dataset.

It is not a validated industrial fault diagnosis or safety system and should not be used as the sole basis for real-world process control or safety decisions.
