# Titanic Feature Engineering: Missing Indicator Strategy

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Machine Learning](https://img.shields.io/badge/Domain-Feature%20Engineering-orange)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-red)
![Dataset](https://img.shields.io/badge/Dataset-Titanic-green)

A practical Machine Learning feature engineering project exploring how missing-value indicators can preserve useful information during data preprocessing.

## Project Overview

Missing values are common in real-world datasets. A standard preprocessing approach is to replace missing values using statistical techniques such as mean, median, or mode imputation.

However, simply replacing a missing value can remove information about whether that value was originally unavailable.

The **Missing Indicator** technique addresses this by creating an additional binary feature that records whether a value was missing.

For example:

| Original Age | Imputed Age | Age Missing Indicator |
|---:|---:|---:|
| 22 | 22 | 0 |
| NaN | 30 | 1 |
| 35 | 35 | 0 |
| NaN | 30 | 1 |

Here, `1` indicates that the original value was missing, while `0` indicates that it was available.

This project uses the Titanic dataset to explore manual and Scikit-Learn-based approaches to missing-value indicator creation.

## Project Objectives

- Understand how missing values affect Machine Learning preprocessing.
- Learn the difference between imputation and missing-value indicators.
- Create missing indicators manually using Pandas.
- Explore Scikit-Learn's `MissingIndicator` transformer.
- Use `SimpleImputer` with `add_indicator=True`.
- Understand how missingness can provide additional information to downstream models.
- Compare manual and automated approaches to missing-value handling.

## Dataset

The project uses the **Titanic Dataset**, which contains passenger-related information.

Dataset file:

`Titanic-Dataset.csv`

The dataset is used to explore missing values and demonstrate how additional indicator features can preserve information during preprocessing.

Common Titanic dataset fields include:

- `Age` – Passenger age.
- `Cabin` – Cabin information.
- `Embarked` – Port of embarkation.
- `Fare` – Passenger fare.
- `Survived` – Survival outcome.

Not every column necessarily contains missing values. The notebook explores the missingness present in the supplied dataset.

## Technical Implementation

### 1. Understanding Missing Values

Missing values can occur for several reasons, such as incomplete records, unavailable measurements, or data collection limitations.

Before preprocessing, it is useful to inspect:

- The number of missing values in each column.
- The percentage of missing values.
- The distribution of missing values across features.

### 2. Data Imputation

Imputation replaces missing values with estimated or predefined values.

Common strategies include:

| Strategy | Description |
|---|---|
| Mean | Replaces missing numerical values with the mean |
| Median | Replaces missing numerical values with the median |
| Most frequent | Uses the most frequently occurring value |
| Constant | Replaces missing values with a specified value |

For example, median imputation can replace missing passenger ages with the median age calculated from the training data.

### 3. Missing Indicator Technique

A missing indicator creates an additional binary feature to record whether the original value was missing.

For example:

```python
df['Age_missing'] = df['Age'].isnull().astype(int)
```

This creates a new column:

- `1` – Original value was missing.
- `0` – Original value was available.

The original feature can then be imputed while the indicator preserves information about its missingness.

### 4. Manual Implementation Using Pandas

The manual approach uses Pandas to identify missing values and create corresponding indicator columns.

```python
import pandas as pd

# Create a missing indicator
df['Age_missing'] = df['Age'].isnull().astype(int)

# Replace missing values with the median
df['Age'] = df['Age'].fillna(df['Age'].median())
```

This approach provides direct control over indicator creation and imputation.

### 5. Scikit-Learn MissingIndicator

Scikit-Learn provides the `MissingIndicator` transformer to generate binary features representing missing values.

```python
from sklearn.impute import MissingIndicator

indicator = MissingIndicator(features='missing-only')

missing_features = indicator.fit_transform(X)
```

The transformer identifies features containing missing values during fitting and produces a corresponding missing-value mask.

**Important:** `MissingIndicator` creates indicator features; it does not fill missing values. Imputation must be handled separately.

### 6. SimpleImputer with add_indicator=True

Scikit-Learn's `SimpleImputer` can combine imputation and indicator generation.

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(
    strategy='mean',
    add_indicator=True
)

X_transformed = imputer.fit_transform(X)
```

This approach performs two operations:

1. Replaces missing values using the selected imputation strategy.
2. Adds binary indicator features for the features that had missing values during fitting.

This is useful when building structured preprocessing workflows.

### 7. Manual vs. Scikit-Learn Approach

| Aspect | Manual Pandas | Scikit-Learn |
|---|---|---|
| Indicator creation | `isnull()` | `MissingIndicator` |
| Imputation | `fillna()` | `SimpleImputer` |
| Flexibility | High | Configurable |
| Automation | Requires manual steps | Built-in transformers |
| Pipeline integration | Requires additional setup | Supports preprocessing pipelines |

Both approaches can be useful depending on the complexity and requirements of the project.

## Why Are Missing Indicators Useful?

Imputation alone can make two observations appear similar even when one originally had a missing value.

A missing indicator preserves that distinction.

For example, a model may learn that the absence of a particular feature is associated with a specific outcome. Whether this relationship is useful depends on the dataset and should be evaluated using appropriate validation.

Missing indicators are especially worth exploring when the reason a value is missing may carry information.

However, missingness patterns should not automatically be assumed to be Missing Completely At Random (MCAR), Missing At Random (MAR), or Missing Not At Random (MNAR). These mechanisms require separate investigation.

## Project Workflow

1. Load the Titanic dataset.
2. Inspect the dataset and identify missing values.
3. Explore missing-value distributions.
4. Create missing indicators manually using Pandas.
5. Apply Scikit-Learn's `MissingIndicator`.
6. Explore `SimpleImputer` with `add_indicator=True`.
7. Compare the resulting preprocessing approaches.
8. Examine how missingness information is represented in the transformed features.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and missing-value analysis |
| NumPy | Numerical operations |
| Scikit-Learn | Missing-value preprocessing |
| Matplotlib | Data visualization |
| Jupyter Notebook | Interactive experimentation |

## Repository Structure

```text
Missing_Indicator/
│
├── Missing-Indicator.ipynb
├── Titanic-Dataset.csv
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/Missing_Indicator.git
cd Missing_Indicator
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

`Missing-Indicator.ipynb`

Run the notebook cells sequentially to explore the missing-value analysis and feature engineering techniques.

## Key Concepts Learned

- Missing Data Analysis
- Mean and Median Imputation
- Missing Value Indicators
- Pandas `isnull()` and `fillna()`
- Scikit-Learn `MissingIndicator`
- Scikit-Learn `SimpleImputer`
- Feature Engineering
- Data Preprocessing
- Machine Learning Pipelines

## Future Improvements

- Compare model performance with and without missing indicators.
- Experiment with different imputation strategies.
- Investigate missingness patterns across different passenger groups.
- Evaluate indicator features using cross-validation.
- Integrate missing-value handling into a complete preprocessing and prediction pipeline.

## Author

**Mani Ratan**

- GitHub: [mani787060](https://github.com/mani787060)
- LinkedIn: [Mani Ratan](https://linkedin.com/in/mani-ratan-159963289)
- Kaggle: [mani787060](https://www.kaggle.com/mani787060)

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.

**Note:** This repository is a practical demonstration of missing-value feature engineering. The presence of a missing indicator does not guarantee improved model performance; its usefulness should be tested on the target dataset.
