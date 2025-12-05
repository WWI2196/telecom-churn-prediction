# End-to-End ML Pipeline for Telco Customer Churn Prediction

This document provides a comprehensive, step-by-step guide for building an end-to-end Machine Learning pipeline to predict customer churn using the IBM Telco Customer Churn dataset. The process covers everything from initial data cleaning and exploratory analysis to advanced model training, interpretation, deployment, and containerization.

## 1. Project Setup and Code Management

A well-defined project structure is the foundation of reproducible and maintainable Machine Learning Operations (MLOps). We adopt a structure inspired by the **Cookiecutter Data Science** template to separate code, data, models, and reports clearly.

### 1.1 Recommended Folder Structure

The following directory structure ensures that experimental code (`notebooks/`) is separate from production-ready code (`src/`) and that raw data remains immutable.

```
telco-churn-prediction/
├── data/
│   ├── raw/                 # Original, immutable data (e.g., Telco-Customer-Churn.csv)
│   ├── interim/             # Data after initial cleaning and transformation (e.g., handling missing values)
│   └── processed/           # Final, feature-engineered data ready for modeling (e.g., after encoding/scaling)
├── notebooks/               # Jupyter notebooks for EDA, experimentation, and model prototyping
├── src/                     # Source code for the ML pipeline (production-ready scripts)
│   ├── data/                # Scripts for data ingestion and cleaning (e.g., make_dataset.py)
│   ├── features/            # Scripts for feature engineering (e.g., build_features.py)
│   ├── models/              # Scripts for model training, evaluation, and hyperparameter optimization
│   └── visualization/       # Scripts for plotting and dashboard components (e.g., visualize.py)
├── models/                  # Trained and serialized models (e.g., final_model.pkl)
├── reports/
│   ├── figures/             # Generated plots and figures (e.g., EDA charts, SHAP plots)
│   └── metrics/             # Performance metrics, training logs, and experiment tracking results
├── deployment/              # Files for the deployment application (FastAPI/Streamlit)
│   ├── app.py               # The main application file
│   ├── Dockerfile           # Docker configuration for the application
│   └── requirements.txt     # Deployment-specific dependencies
├── .gitignore               # Files/folders to ignore in Git (e.g., data/, models/, venv/)
├── requirements.txt         # Project dependencies (libraries like pandas, scikit-learn, xgboost)
└── README.md                # Project overview, setup instructions, and usage guide
```

### 1.2 Initial Setup and Dependencies

**1. Virtual Environment:** Always use a virtual environment to isolate project dependencies and avoid conflicts with other Python projects.

```bash
# Create and activate the virtual environment
python3 -m venv venv
source venv/bin/activate  # On Linux/macOS
# venv\Scripts\activate   # On Windows
```

**2. `requirements.txt`:** This file lists all necessary libraries for the project. It is crucial for reproducibility.

```text
# requirements.txt
# Data Handling and EDA
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0

# Machine Learning
scikit-learn>=1.3.0
xgboost>=1.7.0
lightgbm>=4.0.0
catboost>=1.2.0

# Optimization and Interpretation
optuna>=3.0.0
shap>=0.42.0

# Deployment
streamlit>=1.26.0  # Or fastapi, uvicorn, python-multipart

# Utility
joblib>=1.3.0      # For saving/loading models and pipelines
```

**3. Installation:**

```bash
pip install -r requirements.txt
```

---

## 2. Phase 1: Data Cleaning and Preparation

The IBM Telco Customer Churn dataset is a classic example of a classification problem. The goal of this phase is to transform the raw data into a clean, usable format.

### 2.1 Data Acquisition and Initial Load

*   **Source:** The dataset is typically a CSV file named `Telco-Customer-Churn.csv`. **Always refer to the internet** (e.g., Kaggle, IBM documentation) to ensure you have the correct and latest version. Place the downloaded file in `data/raw/`.
*   **Code Management:** Implement the data loading and cleaning logic in a function within `src/data/make_dataset.py`.

### 2.2 Detailed Cleaning Steps

The most common data quality issue in this dataset involves the `TotalCharges` column.

| Step | Description | Implementation Detail |
| :--- | :--- | :--- |
| **1. Handle `TotalCharges`** | The column is loaded as an object (string) because it contains empty strings (`' '`) for customers with a `tenure` of 0 (new customers). These empty strings must be converted to `NaN` before casting the column to a numeric type. | **Code Snippet:** `df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')`. **Refer to the internet** for the `errors='coerce'` parameter in `pandas.to_numeric`. |
| **2. Impute Missing Values** | After coercion, a small number of rows (typically 11) will have `NaN` in `TotalCharges`. Since this is a continuous variable, we impute. The **median** is preferred over the mean as it is less sensitive to potential outliers. | **Code Snippet:** `median_charges = df['TotalCharges'].median(); df['TotalCharges'].fillna(median_charges, inplace=True)`. |
| **3. Drop `customerID`** | The `customerID` is a unique identifier and serves no predictive purpose. Including it would only add noise and complexity. | **Code Snippet:** `df.drop('customerID', axis=1, inplace=True)`. |
| **4. Convert Target Variable** | The target variable, `Churn`, is categorical ('Yes', 'No'). Machine learning models require a binary numeric format (1 for 'Yes', 0 for 'No'). | **Code Snippet:** `df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})`. |

**Output:** The cleaned DataFrame should be saved as a parquet or CSV file in the `data/interim/` directory.

---

## 3. Phase 2: Exploratory Data Analysis (EDA)

EDA is the process of visually and statistically summarizing the main characteristics of the dataset. This phase should be conducted primarily in a Jupyter Notebook (`notebooks/1.0-eda.ipynb`).

### 3.1 Analysis of Target Variable and Imbalance

*   **Imbalance Check:** The Telco Churn dataset is typically imbalanced, with around 73% non-churners and 27% churners. This is a critical finding, as it dictates the choice of evaluation metrics (Section 5.3).
*   **Instruction:** Use `seaborn.countplot` to visualize the distribution of the `Churn` column.

### 3.2 Univariate and Bivariate Analysis

1.  **Continuous Features (`tenure`, `MonthlyCharges`, `TotalCharges`):**
    *   **Univariate:** Plot histograms to check for distribution shape, skewness, and outliers.
    *   **Bivariate (vs. Churn):** Use **Box Plots** (`seaborn.boxplot`) to compare the median and spread of these features for churned (1) versus non-churned (0) customers. *Observation: Churned customers typically have lower `tenure` and higher `MonthlyCharges`.*
2.  **Categorical Features:**
    *   **Bivariate (vs. Churn):** Use **Stacked Bar Charts** to visualize the proportion of churn for each category.
    *   *Key Findings:* Customers with **Month-to-month contracts**, those who use **Electronic check** payment, and those with **Fiber Optic** internet service often show significantly higher churn rates.

### 3.3 Correlation Analysis

*   **Heatmap:** Generate a correlation heatmap of all numeric features (including the encoded categorical features if done early).
*   **Purpose:** Identify highly correlated features (multicollinearity). For example, `tenure` and `TotalCharges` are often highly correlated. While tree-based models are robust to multicollinearity, it's important for linear models (Logistic Regression).

**Instruction:** **Always refer to the internet** for `matplotlib` and `seaborn` documentation to create clear, labeled, and professional-looking plots. Save all insightful plots to `reports/figures/`.

---

## 4. Phase 3: Feature Engineering and Train/Validation Split

This phase transforms the cleaned data into the final feature matrix ready for model consumption.

### 4.1 Feature Engineering Pipeline (in `src/features/build_features.py`)

The best practice is to use a scikit-learn `Pipeline` and `ColumnTransformer` to encapsulate all preprocessing steps. This prevents data leakage and ensures the exact same transformation is applied during deployment.

| Feature Engineering Technique | Description | Implementation Detail |
| :--- | :--- | :--- |
| **One-Hot Encoding** | Converts nominal categorical features (e.g., `gender`, `Partner`, `Contract`) into binary columns. This is necessary for most ML algorithms. | Use `sklearn.preprocessing.OneHotEncoder` within the `ColumnTransformer`. This is preferred over `pandas.get_dummies()` in a production pipeline as it handles unseen categories more gracefully. |
| **Feature Scaling** | Standardizes continuous features by removing the mean and scaling to unit variance (`StandardScaler`) or scales them to a fixed range, usually 0 to 1 (`MinMaxScaler`). This is crucial for distance-based and linear models. | **Best Practice:** The scaler **MUST** be fitted *only* on the training data to prevent **data leakage**, where information from the test set inadvertently influences the training process. |
| **Feature Creation (Optional)** | Based on EDA, you might create a new feature, such as binning `tenure` into groups (e.g., 'New', 'Mid', 'Long-term') or creating an interaction term. |

**Conceptual Pipeline Structure:**

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Define feature groups
numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
categorical_features = ['Contract', 'PaymentMethod', 'InternetService', ...]

# Create the preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough' # Keep other columns if any
)

# The final pipeline will include the preprocessor and the model
# full_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
```

### 4.2 Train/Validation/Test Split

1.  **Split Rationale:** A 60/20/20 split (Train/Validation/Test) is standard. The **Validation Set** is used for Hyperparameter Optimization (HPO), and the **Test Set** is reserved for the final, unbiased evaluation of the best model.
2.  **Stratification:** Due to the class imbalance, **Stratified Sampling** is mandatory. This ensures that the proportion of churners (the minority class) is preserved in the training, validation, and test sets.

**Instruction:** **Refer to the internet** for how to use `sklearn.model_selection.train_test_split` with the `stratify=y` parameter, where `y` is the target variable.

---

## 5. Phase 4: Model Training and Selection

We will compare a range of models, focusing on performance metrics relevant to imbalanced classification.

### 5.1 Baseline Models (in `src/models/train_model.py`)

Baseline models provide a crucial benchmark against which advanced models must demonstrate superiority.

| Model | Purpose | Key Consideration |
| :--- | :--- | :--- |
| **Logistic Regression** | Simple, linear, and highly interpretable. If advanced models don't significantly outperform this, the complexity may not be justified. | Requires all features to be scaled (handled by the preprocessing pipeline). |
| **Decision Tree** | Non-linear, easy to visualize, but highly prone to overfitting. Useful for initial feature importance assessment. | Use a shallow tree (e.g., `max_depth=5`) to avoid immediate overfitting. |

### 5.2 Advanced Models: Gradient Boosting Machines

These models are the state-of-the-art for structured data classification tasks like churn prediction.

| Model | Core Mechanism | Key Advantage for Churn Prediction |
| :--- | :--- | :--- |
| **XGBoost** | Gradient Boosting with strong regularization (L1/L2). | Highly optimized, excellent performance, and built-in handling for missing values. Often the go-to choice for competition-winning models. |
| **LightGBM** | Gradient Boosting with **leaf-wise** tree growth (instead of level-wise). | Significantly faster training time and lower memory consumption than XGBoost, especially on large datasets. |
| **CatBoost** | Gradient Boosting that handles **categorical features natively** using ordered target statistics. | Eliminates the need for explicit One-Hot Encoding, simplifying the preprocessing pipeline and often yielding better results on categorical-heavy data. |

### 5.3 Best Model Selection and Evaluation Metrics

For imbalanced datasets, standard accuracy is misleading. A model that predicts "No Churn" for everyone would achieve ~73% accuracy but be useless. Therefore, we focus on metrics that evaluate the model's ability to correctly identify the minority class (churners).

*   **ROC AUC (Area Under the Receiver Operating Characteristic Curve):** Measures the model's ability to distinguish between classes across all possible classification thresholds. A score of 0.5 is random, and 1.0 is perfect.
*   **Precision-Recall AUC (PR AUC):** This is often considered **more informative** than ROC AUC for highly imbalanced datasets, as it focuses on the performance of the positive class (churn).
*   **F1-Score:** The harmonic mean of Precision (how many selected items are relevant) and Recall (how many relevant items are selected). This is a good single metric for balancing the two.

**Note on Prophet/Meta Models:** The user mentioned Prophet. **Prophet** is a specialized library for **time-series forecasting** (predicting a value over time). Churn prediction is a **binary classification** task (predicting *if* a customer will churn), not a time-series task, making Prophet unsuitable. The advanced models listed above are the correct tools for this job.

---

## 6. Phase 5: Hyperparameter Optimization (HPO)

HPO is the process of finding the optimal set of hyperparameters (e.g., learning rate, tree depth) for a model to maximize its performance on the validation set.

### 6.1 Optimization Tools: Optuna vs. GridSearchCV

| Tool | Search Strategy | Advantage | Disadvantage |
| :--- | :--- | :--- | :--- |
| **GridSearchCV** | Exhaustive Search | Simple to implement, guarantees finding the best combination within the defined grid. | Computationally expensive; scales poorly with the number of hyperparameters and their range. |
| **Optuna** | Bayesian Optimization (TPE) | Efficiently explores the parameter space by learning from past trials; significantly faster and finds better results in fewer iterations. | Requires defining an objective function and a search space (sampler). |

**Best Practice:** Use **Optuna** for the advanced models (XGBoost, LightGBM, CatBoost).

### 6.2 Optuna Implementation Detail

You must define an `objective` function that Optuna calls repeatedly.

```python
import optuna
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

def objective(trial):
    # 1. Define the search space for hyperparameters
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        # ... other XGBoost parameters
    }

    # 2. Instantiate the model and train
    model = XGBClassifier(**params, random_state=42, use_label_encoder=False, eval_metric='logloss')
    
    # 3. Evaluate using cross-validation on the training set (e.g., ROC AUC)
    score = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc').mean()
    
    # 4. Return the score to Optuna
    return score

# Create a study and optimize
# study = optuna.create_study(direction='maximize')
# study.optimize(objective, n_trials=100)
# best_params = study.best_params
```

**Instruction:** **Refer to the internet** for the specific hyperparameter ranges recommended for each boosting model (XGBoost, LightGBM, CatBoost).

---

## 7. Phase 6: Model Interpretation (SHAP Values)

Model interpretability is crucial for gaining business trust and deriving actionable insights. We use **SHAP (SHapley Additive exPlanations)** values, which are based on game theory, to explain the output of any model.

### 7.1 SHAP Implementation

1.  **Installation:** Ensure the `shap` library is installed (`pip install shap`).
2.  **Explainer:** Use the appropriate explainer for your best model. For tree-based models (XGBoost, etc.), `shap.TreeExplainer` is the fastest and most accurate.
3.  **Calculate SHAP Values:** Calculate the SHAP values for the entire dataset or a representative sample.

### 7.2 Global Interpretation: Summary Plot

The SHAP Summary Plot provides a global view of feature importance and the direction of their impact on the prediction.

*   **Y-axis:** Lists features in order of importance (highest impact at the top).
*   **X-axis:** Represents the SHAP value (impact on the model output).
*   **Color:** Represents the feature value (e.g., red for high, blue for low).

*   **Actionable Insight:** If a high SHAP value (positive impact on churn prediction) corresponds to a low feature value (blue), it means that low values of that feature drive churn. For example, low `tenure` (blue dots on the right) is a strong predictor of churn.

### 7.3 Local Interpretation: Force Plot

The Force Plot explains a single prediction (a single customer). It shows which features push the prediction higher (towards churn) and which features push it lower (towards non-churn), relative to the base value (the average prediction).

**Instruction:** **Always refer to the internet** for detailed SHAP documentation to correctly interpret the complex visualizations and save them to `reports/figures/`.

---

## 8. Phase 7: Performance Dashboard and Final Model

After selecting the best model (highest PR AUC on the validation set), we evaluate its final, unbiased performance on the reserved **Test Set**.

### 8.1 Performance Dashboard (in `src/visualization/visualize.py`)

The final dashboard should include the following plots, generated using the test set predictions:

1.  **ROC Curve:** Plot the True Positive Rate (Recall) against the False Positive Rate. The area under this curve (ROC AUC) is the final performance metric.
2.  **Precision-Recall Curve:** Plot Precision against Recall. This curve is essential for imbalanced data.
3.  **Confusion Matrix:** This matrix is vital for business decisions. It shows:
    *   **True Positives (TP):** Correctly predicted churners (actionable).
    *   **False Positives (FP):** Non-churners incorrectly flagged as churners (cost of unnecessary intervention).
    *   **False Negatives (FN):** Churners incorrectly missed (cost of lost customer).
    *   **True Negatives (TN):** Correctly predicted non-churners.

**Threshold Selection:** The Confusion Matrix allows you to choose a classification threshold (default is 0.5) that balances the cost of FP vs. FN based on business strategy.

### 8.2 Final Model Serialization

The final, optimized model (which includes the preprocessing pipeline) must be saved for deployment.

```python
import joblib
# Save the entire pipeline object
joblib.dump(full_pipeline, 'models/final_churn_pipeline.pkl')
```

---

## 9. Phase 8: Deployment and Containerization

The model is deployed as a web service to allow real-time predictions.

### 9.1 Deployment with Streamlit (in `deployment/app.py`)

Streamlit is chosen for its simplicity and speed in creating interactive ML dashboards.

1.  **Model Loading:** The app loads the saved pipeline object.
2.  **User Interface:** Create input widgets for all features. The input types must match the data types expected by the pipeline (e.g., radio buttons for categorical, sliders for continuous).
3.  **Prediction Logic:** The app collects user input, converts it into a DataFrame, and passes it through the loaded pipeline for prediction.

**Illustrative Streamlit Snippet:**

```python
# deployment/app.py (Conceptual)
import streamlit as st
import joblib
import pandas as pd

# Load the saved pipeline
# pipeline = joblib.load('models/final_churn_pipeline.pkl')

st.title("Telco Churn Prediction App")

# Example Input Widget
tenure = st.slider("Tenure (Months)", 1, 72, 12)
monthly_charges = st.number_input("Monthly Charges", 18.0, 120.0, 50.0)
contract = st.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])

if st.button("Predict Churn"):
    # Create a DataFrame from user inputs (must match training features)
    input_data = pd.DataFrame({
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'Contract': [contract],
        # ... all other features
    })
    
    # prediction = pipeline.predict_proba(input_data)[:, 1]
    # st.success(f"Churn Probability: {prediction[0]:.2f}")
    st.info("Prediction logic goes here after loading the actual model.")
```

### 9.2 Containerization with Docker

Docker provides an isolated, reproducible environment for the application, bundling the code, dependencies, and the model itself.

**Create `deployment/Dockerfile`:**

```dockerfile
# Use a stable, lightweight Python base image
FROM python:3.11-slim

# Set environment variables to prevent Streamlit from opening a browser
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_HEADLESS=true

# Set the working directory inside the container
WORKDIR /app

# Copy the deployment-specific requirements file and install dependencies
COPY deployment/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and the serialized model
COPY deployment/app.py .
# Ensure the final model is copied from the project root's models/ directory
COPY models/final_churn_pipeline.pkl ./models/final_churn_pipeline.pkl 

# Expose the port Streamlit runs on
EXPOSE 8501

# Command to run the Streamlit application
CMD ["streamlit", "run", "app.py"]
```

**Build and Run Instructions:**

1.  Build the image: `docker build -t telco-churn-app ./deployment`
2.  Run the container: `docker run -p 8501:8501 telco-churn-app`

---

## 10. Phase 9: CI/CD (Optional Bonus)

Continuous Integration/Continuous Deployment (CI/CD) automates the testing and deployment process, ensuring code quality and rapid iteration. We use **GitHub Actions**.

### 10.1 GitHub Actions Workflow (`.github/workflows/main.yml`)

This workflow will run tests and build the Docker image upon every push to the `main` branch.

```yaml
name: CI/CD Pipeline for Churn Model

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  build-and-test:
    runs-on: ubuntu-latest
    steps:
    - name: Checkout code
      uses: actions/checkout@v4

    - name: Set up Python
      uses: actions/setup-python@v5
      with:
        python-version: '3.11'

    - name: Install dependencies
      run: pip install -r requirements.txt

    - name: Run Unit Tests (CI)
      # Assuming you have tests in a 'tests/' directory using pytest
      run: |
        pip install pytest
        pytest tests/

    - name: Build and Push Docker Image (CD)
      # This step requires setting up secrets for Docker Hub or a cloud registry
      uses: docker/build-push-action@v5
      with:
        context: ./deployment
        push: false # Set to true for actual deployment
        tags: yourusername/telco-churn-app:latest
```

**Key CI/CD Concepts:**

*   **Unit Testing (`pytest`):** Crucial for verifying that the functions in `src/data/`, `src/features/`, and `src/models/` work as expected. For example, a test should ensure that `TotalCharges` imputation handles edge cases correctly.
*   **Container Registry:** For true CD, the built Docker image must be pushed to a public or private registry (e.g., Docker Hub, AWS ECR) so that a production server can pull and run it.

**Instruction:** **Refer to the internet** for specific GitHub Actions documentation on securely handling secrets and integrating with cloud providers for the final deployment step.

---

## Summary of Key Instructions

*   **Refer to the internet always:** For specific library functions, best practices, and detailed tutorials (e.g., Optuna, SHAP, Streamlit, GitHub Actions syntax).
*   **Code Management:** Use the `src/` directory for production-ready, reusable code and `notebooks/` for experimentation.
*   **Reproducibility:** Use a saved `sklearn.pipeline` object to ensure the exact same preprocessing is applied during training, testing, and deployment.
*   **Evaluation:** Focus on **ROC AUC** and **PR AUC** due to the imbalanced nature of churn data.
*   **Model Choice:** Advanced tree-based models (XGBoost, LightGBM, CatBoost) are the best choice for this classification problem. Prophet is not applicable.
*   **Data Leakage:** Always fit transformers (Scalers, Encoders) *only* on the training data.
