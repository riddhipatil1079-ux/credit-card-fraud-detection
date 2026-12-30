import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve
)

from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler

REVIEW_COST = 5
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

#load dataset
df = pd.read_csv("data/creditcard_cleaned.csv")
x = df.drop("Class", axis=1)
y = df["Class"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

pipe = Pipeline([
    ("prep" , ColumnTransformer(
        [("scale" , StandardScaler() , ["Amount" , "Time"])],
        remainder="passthrough"
    )),

    ("under" , RandomUnderSampler(
        sampling_strategy=0.1,
        random_state = 42
    )),

    ("model" , HistGradientBoostingClassifier(
        random_state=42
    ))
])

def total_cost(y_true, prob , amount , thr) :
    flagged = prob>=thr
    missed = (y_true==1) & (~flagged)
    return amount[missed].sum() + REVIEW_COST * flagged.sum()

cv = StratifiedKFold(
    n_splits = 5,
    shuffle=True,
    random_state=42
)

oof = cross_val_predict(
    pipe , 
    x_train ,
    y_train ,
    cv = cv,
    method = "predict_proba"
)[:,1]

#Choose threshold using training data 
thresholds = np.linspace(0.05,0.99,95)
amt_tr = x_train["Amount"].values 
y_tr = y_train.values 

costs = np.array([
    total_cost(y_tr , oof , amt_tr , thr)
    for thr in thresholds 
])

best_thr = thresholds[costs.argmin()]
print("Best Threshold : " , round(best_thr , 2))

plt.plot(thresholds , costs , label = "Total Cost")
plt.axvline(best_thr , color = "green" , linestyle = "--" , label="Best Threshold")
plt.xlabel("Threshold")
plt.ylabel("Total cost")
plt.title("Threshold Tuning")
plt.legend()
plt.savefig("outputs/threshold_tuning.png")
plt.close()

pipe.fit(x_train , y_train)
test_prob = pipe.predict_proba(x_test)[:,1]
y_test_pred = y_test.values
amt_test = x_test["Amount"].values 

print("Average precision : " , round(average_precision_score(y_test_pred , test_prob ),4))




