# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using an extremely imbalanced dataset. The project explores why accuracy can be misleading and evaluates models using precision, recall, F1-score, Average Precision, threshold tuning, and cost-based analysis.

**Status:** Model comparison, threshold tuning, cost analysis, and error analysis completed.

## Highlights

- Evaluated multiple machine learning models using stratified 5-fold cross-validation.
- Handled class imbalance using class weights and random undersampling.
- Tuned the classification threshold using out-of-fold training predictions.
- Compared model performance using precision, recall, F1-score, and Average Precision.
- Cost-based evaluation, assuming a review cost of 5 per flagged transaction, showed about 68% lower estimated cost than flagging nothing.

## Problem

Credit card fraud detection is challenging because fraudulent transactions represent a very small percentage of all transactions.

In this dataset, only about 0.17% of transactions are fraudulent. A model that predicts every transaction as legitimate can achieve approximately 99.8% accuracy while detecting no fraud.

Therefore, accuracy alone is not a suitable evaluation metric for this problem.

## Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle.

- Original records: 284,807
- Records after removing duplicates: 283,726
- Features: 30
- Target column: `Class`
- `Class = 0`: Legitimate transaction
- `Class = 1`: Fraudulent transaction

The features include `Time`, `Amount`, and anonymized PCA-transformed features `V1` to `V28`.

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.17% of the records.

## Approach

### 1. Data Exploration and Preprocessing

- Loaded and explored the dataset.
- Checked missing values and duplicate records.
- Removed duplicate records.
- Examined the class distribution.
- Split the data into training and testing sets using stratified sampling.
- Applied StandardScaler to the `Amount` and `Time` columns.
- Fitted the scaler only on training data to prevent data leakage.

### 2. Baseline Model

Started with a Dummy Classifier and Logistic Regression to establish baseline performance.

The Dummy Classifier predicted every transaction as legitimate, demonstrating why accuracy is misleading for an imbalanced dataset.

### 3. Handling Class Imbalance and Model Comparison

Compared four models:

- Logistic Regression with class weights.
- Logistic Regression with Random Under Sampling.
- Random Forest with Random Under Sampling.
- HistGradientBoosting with Random Under Sampling.

Used an imbalanced-learn Pipeline and StratifiedKFold with 5 folds for cross-validation.

Scaling and undersampling were performed inside the pipeline to prevent data leakage during cross-validation.

### 4. Threshold Tuning

The default classification threshold of 0.50 was compared with a tuned threshold.

Out-of-fold predictions on the training data were used to select the threshold by minimizing an estimated transaction cost.

The selected threshold was then evaluated on the unseen test set.

### 5. Cost and Error Analysis

Compared the estimated cost of flagging transactions with the cost of flagging nothing.

Also examined the transaction amounts of caught and missed fraudulent transactions to understand the model's errors.

## Baseline Results

The baseline models were evaluated on the test set containing 56,746 transactions, including 95 fraudulent transactions.

| Model | Accuracy | Precision | Recall | F1-score | Average Precision |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 99.83% | 0.00 | 0.00 | 0.00 | - |
| Logistic Regression | 99.91% | 0.85 | 0.59 | 0.70 | 0.69 |

The Dummy Classifier achieved high accuracy but failed to detect any fraudulent transactions.

Logistic Regression performed better at detecting fraud, although it still missed some fraudulent transactions.

### Logistic Regression Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,641 | 10 |
| Actual Fraud | 39 | 56 |

## Model Comparison

The following results were obtained using stratified 5-fold cross-validation.

| Model | Average Precision | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| HistGradientBoosting (Under Sampling) | 0.7773 | 0.4672 | 0.8598 | 0.6051 |
| Logistic Regression (Class Weights) | 0.7541 | 0.0606 | 0.9179 | 0.1135 |
| Random Forest (Under Sampling) | 0.7520 | 0.5731 | 0.8518 | 0.6837 |
| Logistic Regression (Under Sampling) | 0.7312 | 0.3168 | 0.8703 | 0.4622 |

**Observations:**

- HistGradientBoosting achieved the highest Average Precision.
- Random Forest achieved the highest precision and F1-score.
- Logistic Regression with class weights achieved the highest recall but produced many false positives.
- The top three models are close in Average Precision, and with about 378 frauds in the training set, those differences may be noise.

## Final Model Evaluation

The HistGradientBoosting model with Random Under Sampling was selected for further evaluation.

The model was evaluated on the unseen test set using a threshold of 0.57.

| Metric | Result |
|---|---:|
| Average Precision | 0.7037 |
| Precision | 0.4118 |
| Recall | 0.8105 |
| F1-score | 0.5461 |
| True Positives | 77 |
| False Positives | 110 |
| False Negatives | 18 |

The model detected 77 out of 95 fraudulent transactions in the test set.

The test Average Precision (0.70) is lower than the cross-validated value (0.78) and only slightly above the Logistic Regression baseline (0.69). With 95 frauds in the test set, these differences are subject to sampling variation. The two models also operate at different precision-recall trade-offs: the baseline has higher precision (0.85) and lower recall (0.59), while the final model has lower precision (0.41) and higher recall (0.81).

## Threshold Tuning and Cost Analysis

The default threshold of 0.50 was compared with the tuned threshold of 0.57.

| Threshold | Precision | Recall | F1-score | True Positives | False Positives | False Negatives | Total Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default 0.50 | 0.4041 | 0.8211 | 0.5417 | 78 | 115 | 17 | 4,746.79 |
| Tuned 0.57 | 0.4118 | 0.8105 | 0.5461 | 77 | 110 | 18 | 4,720.58 |

The tuned threshold reduced the estimated cost by 26.21 compared with the default threshold.
The chart shows out-of-fold cost on the training set, not test cost. The minimum at 0.57 sits immediately before a jump of about 750 in cost. A check showed that a single fraud of 776.83 has an out-of-fold score between 0.57 and 0.58, so it becomes a missed fraud just above the chosen threshold. The selected threshold is therefore sensitive to individual transactions, and the difference between 0.50 and 0.57 is small.

### Cost Comparison

The estimated cost was calculated using the following assumptions:

- Every flagged transaction incurs a review cost of 5.
- Every missed fraudulent transaction incurs a cost equal to its transaction amount.
- Flagged transactions include both legitimate and fraudulent transactions.

| Evaluation | Estimated Cost |
|---|---:|
| Flagging nothing | 14,766.31 |
| Model with threshold 0.57 | 4,720.58 |

Under these assumptions, the model reduced the estimated cost by approximately 68% compared with flagging nothing.

These costs are illustrative and are not actual bank losses or monetary values in a specific currency.

## Error Analysis

The transaction amounts of caught and missed fraudulent transactions were examined.

### Caught Fraudulent Transactions

| Statistic | Amount |
|---|---:|
| Count | 77 |
| Mean | 142.61 |
| Median | 19.04 |
| Minimum | 0.00 |
| Maximum | 1,809.68 |

### Missed Fraudulent Transactions

| Statistic | Amount |
|---|---:|
| Count | 18 |
| Mean | 210.31 |
| Median | 2.79 |
| Minimum | 0.00 |
| Maximum | 1,096.99 |

The mean amount of missed frauds was higher than the mean amount of caught frauds. However, the median missed amount was much lower, indicating that a few larger transactions increased the average.

### Prediction Analysis

Only 6 transactions had predicted probabilities between 0.50 and 0.57.

Changing the threshold from 0.50 to 0.57 changed the classification of these 6 transactions:

- 5 fewer legitimate transactions were flagged.
- 1 additional fraudulent transaction was missed.

This explains why the reduction in estimated cost was relatively small.

## Limitations

- The dataset contains anonymized PCA-transformed features, which limits feature-level interpretation.
- The dataset is highly imbalanced.
- The test set contains a relatively small number of fraudulent transactions.
- The cost function ignores customer inconvenience, and it uses a flat review cost rather than one that varies by transaction.
- Probability calibration has not been evaluated.
- Results on this dataset may not represent performance on real-world, continuously changing transaction data.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Joblib
- VS Code
- Git and GitHub

## Project Structure

```text
credit-card-fraud-detection/
│
├── data/
│   ├── creditcard_cleaned.csv
│   └── sample_transactions.csv
│
├── models/
│   └── fraud_model.joblib
│
├── outputs/
│   ├── class_distribution.png
│   ├── precision_recall_curve.png
│   ├── pr_curve_final.png
│   ├── threshold_tuning.png
│   └── threshold_results.csv
│
├── src/
│   ├── data_exploration.py
│   ├── model_training.py
│   ├── model_comparison.py
│   └── threshold_tuning.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/riddhipatil1079-ux/credit-card-fraud-detection.git
```

2. Navigate to the project directory:

```bash
cd credit-card-fraud-detection
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the Python scripts in order:

```bash
python src/data_exploration.py
python src/model_training.py
python src/model_comparison.py
python src/threshold_tuning.py
```

The threshold tuning script saves the trained model and a sample transaction dataset for further use.

## Future Improvements

- Build an interactive fraud detection dashboard using Streamlit.
- Allow users to enter transaction details and receive fraud predictions.
- Improve model evaluation using additional datasets.
- Explore probability calibration and further threshold optimization.

## Author

**Riddhi Patil**

GitHub: [riddhipatil1079-ux](https://github.com/riddhipatil1079-ux)

LinkedIn: [Riddhi Patil](https://www.linkedin.com/in/riddhi-patil-)
