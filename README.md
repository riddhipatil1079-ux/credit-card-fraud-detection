# Credit Card Fraud Detection

Machine learning project on highly imbalanced credit card transaction data. It shows why accuracy is a misleading metric when fraud is rare, and evaluates models with precision, recall, F1 and precision-recall curves.

Status: In progress. Baselines are complete. Model comparison and threshold tuning are next.

## Problem

Only about 0.17% of transactions in this dataset are fraudulent. A model that labels every transaction as legitimate reaches about 99.8% accuracy while catching no fraud at all. The goal is to detect fraud while keeping false alarms manageable, and to evaluate it with metrics that reflect that goal.

## Dataset

- Source: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) on Kaggle (Machine Learning Group, ULB). Check the dataset page for its license and terms.
- Size: 284,807 transactions in the original file; 283,726 remain after removing duplicate rows.
- Features: `V1` to `V28` (anonymized, PCA-transformed), `Time`, `Amount`
- Target: `Class` (0 = legitimate, 1 = fraud)
- The dataset is not included in this repository because of its size. See "How to run" for where to place it.

![Class distribution](outputs/class_distribution.png)

## Approach

1. Load the data, check for missing values, and remove duplicate rows.
2. Split the data 80/20 into train and test sets with stratification, so both keep the same fraud rate.
3. Scale `Amount` and `Time`, fitting the scaler on the training set only to avoid data leakage.
4. Evaluate a majority-class baseline, then logistic regression.
5. Evaluate with precision, recall, F1, a confusion matrix, and the precision-recall curve.

## Results so far

Test set: 56,746 transactions, of which 95 are fraud.

Model results:

- Always predict "legitimate"
  - Accuracy: 99.83%
  - Fraud precision: n/a
  - Fraud recall: 0.00
  - Fraud F1: n/a

- Logistic regression
  - Accuracy: 99.91%
  - Fraud precision: 0.85
  - Fraud recall: 0.59
  - Fraud F1: 0.70

Logistic regression average precision (PR-AUC): 0.69

Confusion matrix (logistic regression):

- Actually legitimate, predicted legitimate: 56,641
- Actually legitimate, predicted fraud: 10
- Actually fraud, predicted legitimate: 39
- Actually fraud, predicted fraud: 56

![Precision-recall curve](outputs/precision_recall_curve.png)

### Key takeaways

- Accuracy is nearly identical for a useless model (99.83%) and a reasonable one (99.91%), so it can't separate them.
- Logistic regression catches 56 of 95 frauds with 10 false alarms, but misses 39.
- The precision-recall curve stays at around 0.8 to 0.85 precision until recall reaches about 0.77, which suggests the decision threshold may be worth tuning.

## Next steps

- [ ] Compare logistic regression, random forest and a boosted model with stratified cross-validation
- [ ] Handle class imbalance with class weights and undersampling, applied inside pipelines to avoid leakage
- [ ] Tune the decision threshold with a cost-based analysis, using validation data only
- [ ] Error analysis on missed fraud cases
- [ ] Streamlit demo

## Project structure

```text
credit-card-fraud-detection/
├── src/
│   ├── data_exploration.py
│   └── model_training.py
├── outputs/
│   ├── class_distribution.png
│   └── precision_recall_curve.png
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
git clone https://github.com/riddhipatil1079-ux/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
```

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Create a folder named `data` in the project root and put `creditcard.csv` inside it.
3. Run the scripts in order:

```bash
python src/data_exploration.py
python src/model_training.py
```

## Limitations

- The features `V1` to `V28` are anonymized, so the model's decisions can't be explained in business terms.
- The test set contains only 95 fraud cases, so metrics are noisy and could shift with a different split.
- Results come from a single train/test split. Cross-validation is planned.
- The data covers only two days of transactions and may not represent real-world fraud patterns.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn

## Author

Riddhi Patil

GitHub: [riddhipatil1079-ux](https://github.com/riddhipatil1079-ux) | LinkedIn: [your-profile](https://www.linkedin.com/in/your-profile)

