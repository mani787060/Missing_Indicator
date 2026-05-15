# Titanic Feature Engineering: Missing Indicator Strategy
[![Machine Learning](https://img.shields.io/badge/Domain-Feature%20Engineering-blue)](https://scikit-learn.org/)
[![Workflow](https://img.shields.io/badge/Workflow-Scikit--Learn%20Pipelines-orange)](https://scikit-learn.org/stable/modules/impute.html#missing-indicator)
[![Dataset](https://img.shields.io/badge/Dataset-Titanic-green)](./Titanic-Dataset.csv)

## 🏗️ Project Overview
Most Machine Learning workflows treat missing values as a problem to be "fixed" via imputation. However, this project explores the **Missing Indicator** technique, which treats missingness as a **feature**. 

By creating a binary flag (True/False) that indicates whether a value was originally missing, we allow the model to distinguish between a "real" value and an "imputed" value. This is particularly effective in the Titanic dataset, where missing data is often **Missing Not At Random (MNAR)** and contains hidden survival signals.

---

## 🛠️ Technical Implementations

### 1. Data Imputation vs. Data Preservation
*   **Standard Imputation:** Replacing `NaN` with Mean/Median values, which can accidentally "mask" the fact that data was ever missing.
*   **Missing Indicator:** Generating an auxiliary binary column for every column with missing values. If 'Age' is missing, `Age_nan` becomes `1`.

### 2. Scikit-Learn Pipeline Integration
The project utilizes `SimpleImputer(strategy='mean', add_indicator=True)` to automate two tasks in one step:
1.  **Imputation:** Filling the gaps in the original column.
2.  **Indicator Creation:** Appending a new column to the feature set that marks the original location of the missing values.

### 3. Comparison & Visualization
*   **Manual vs. Automated:** Comparative analysis of manual Pandas implementation versus the optimized Scikit-Learn `MissingIndicator` class.
*   **Pattern Recognition:** Visualizing how the presence of a missing indicator helps the model identify sub-groups within the passenger list that standard imputation would have ignored.

---

## 💻 Tech Stack
*   **Language:** Python 3.9+
*   **Libraries:** Scikit-Learn, Pandas, NumPy, Matplotlib
*   **Dataset:** Titanic-Dataset.csv
*   **Environment:** Jupyter Notebook

---

## 🚀 Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/titanic-missing-indicator-pipeline.git](https://github.com/your-username/titanic-missing-indicator-pipeline.git)

2. **Install Dependencies:**
   ```bash
   pip install scikit-learn pandas numpy matplotlib

3. **Run the Analysis:**

   Open `missing-indicator.ipynb` to explore how preserving missingness signals affects model interpretability.   
