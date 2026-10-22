# Credit Card Fraud Detection

A machine learning project that identifies fraudulent credit card transactions using **Random Forest classification** and **SMOTE oversampling**. The notebook explores a highly imbalanced dataset, prepares transaction features, and trains a classifier to distinguish fraud from normal transactions.

## Dataset

The notebook reads a local file named `creditcard.csv`. Its saved exploratory outputs show:

| Transaction type | Count |
| --- | ---: |
| Normal (`Class = 0`) | 284,315 |
| Fraudulent (`Class = 1`) | 492 |
| **Total** | **284,807** |

Fraud accounts for approximately **0.173%** of transactions, making class imbalance a central challenge.

The input contains 31 columns: `Time`, `V1`–`V28`, `Amount`, and the target `Class`. The notebook reports no missing values.

**The dataset is not included in this repository.** Supply the matching `creditcard.csv` file and place it alongside the notebook.

## Workflow

1. **Explore the data:** inspect column types, summary statistics, missing values, and class counts.
2. **Visualize class imbalance:** plot normal and fraudulent transaction counts with Seaborn.
3. **Prepare features:** standardize `Amount`, remove `Time`, and separate `Class` from the predictors.
4. **Split the data:** use an 80/20 train-test split with `stratify=y` and `random_state=42`.
5. **Balance the training set:** apply SMOTE only to the training data, leaving the test set at its original class distribution.
6. **Train the model:** fit a Random Forest with 100 trees and `random_state=42`.
7. **Evaluate predictions:** calculate a confusion matrix and classification report on the test set.

## Technology Stack

- **Python**
- **pandas and NumPy** — data handling
- **Matplotlib and Seaborn** — visualization
- **scikit-learn** — preprocessing, data splitting, classification, and evaluation
- **imbalanced-learn** — SMOTE oversampling
- **Jupyter Notebook** — interactive analysis

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Kamal-Thapa-112/Fraud_detection_project_datascience.git
cd Fraud_detection_project_datascience
```

### 2. Install dependencies

Use a Python environment with compatible versions of the following packages:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn notebook
```

### 3. Add the dataset

Place `creditcard.csv` in the same directory as `Fraud_detection.ipynb`. If you store it elsewhere, update the path in `pd.read_csv()`.

### 4. Add the missing evaluation import

Before running the evaluation cells, add this line to the notebook's import cell:

```python
from sklearn.metrics import confusion_matrix, classification_report
```

The current notebook calls these functions but does not import them.

### 5. Run the notebook

```bash
jupyter notebook Fraud_detection.ipynb
```

Run the cells from top to bottom. SMOTE increases the training-set size, so model training may take time depending on available CPU and memory.

## Evaluation

The notebook includes code for:

- **Confusion matrix:** counts correct predictions, false alarms, and missed fraud cases.
- **Precision:** measures how many transactions flagged as fraud are actually fraudulent.
- **Recall:** measures how many actual fraud cases the model detects.
- **F1-score:** balances precision and recall.

**Model evaluation outputs are not saved in the current notebook**, so no numerical performance claims are reported here. Run the notebook after adding the missing import to obtain the results.

Because fraud is rare, a model that predicts every transaction as normal would achieve about **99.83% accuracy** on the full dataset. Fraud-class precision, recall, and F1-score therefore provide more useful context than accuracy alone.

## Current Limitations and Next Steps

- **Fit preprocessing on training data only.** The current notebook fits `StandardScaler` before splitting the data. Split first, fit the scaler on training amounts, and use it to transform both sets to avoid using test-set information during preprocessing.
- **Record evaluation results.** Save the confusion matrix and classification report after a complete run.
- **Compare approaches.** Evaluate class-weighted Random Forest and other classifiers alongside the SMOTE approach.
- **Tune and validate.** Add stratified cross-validation and hyperparameter tuning, keeping SMOTE inside each training fold.
- **Evaluate fraud probabilities.** Add precision-recall curves, average precision, and threshold tuning to explore the trade-off between missed fraud and false alarms.

## Author

**Kamal Thapa**

[GitHub Profile](https://github.com/Kamal-Thapa-112)

