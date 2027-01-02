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

plt.figure(figsize=(7, 5))
plt.plot(thresholds, costs, label="Total cost (training, out-of-fold)")
plt.axvline(0.5, color="gray", linestyle=":", label="Default 0.50")
plt.axvline(best_thr, color="green", linestyle="--", label=f"Chosen {best_thr:.2f}")
plt.xlabel("Decision threshold")
plt.ylabel("Total cost (training, cross-validated)")
plt.title("Cost vs decision threshold")
plt.legend()
plt.savefig("outputs/threshold_tuning.png", dpi=200, bbox_inches="tight")
plt.close()

pipe.fit(x_train , y_train)
test_prob = pipe.predict_proba(x_test)[:,1]
y_true_test = y_test.values
amt_test = x_test["Amount"].values 

print("Average precision : " , round(average_precision_score(y_true_test , test_prob ),4))
rows = []

for label, thr in [
    ("Default 0.5", 0.5),
    (f"Tuned {best_thr:.2f}", best_thr)
]:
    pred = (test_prob >= thr).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true_test, pred
    ).ravel()

    rows.append({
        "Threshold": label,
        "Precision": round(precision_score(y_true_test, pred), 4),
        "Recall": round(recall_score(y_true_test, pred), 4),
        "F1": round(f1_score(y_true_test, pred), 4),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Total Cost": round(
            total_cost(y_true_test, test_prob, amt_test, thr), 2
        )
    })

results = pd.DataFrame(rows)

print("\nThreshold Comparison:")
print(results)

results.to_csv("outputs/threshold_results.csv", index=False)

p, r, _ = precision_recall_curve(y_true_test, test_prob)
plt.plot(r, p)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.savefig("outputs/pr_curve_final.png", dpi=200, bbox_inches="tight")
plt.close()

fraud = x_test[y_true_test==1].copy()
fraud["prob"] = test_prob[y_true_test == 1]
caught = fraud[fraud["prob"] >= best_thr]
missed = fraud[fraud["prob"] < best_thr]

print(
    "\nCaught frauds, Amount summary:\n",
    caught["Amount"].describe().round(2)
)

print(
    "\nMissed frauds, Amount summary:\n",
    missed["Amount"].describe().round(2)
)

joblib.dump(
    {"model" : pipe ,
    "threshold" : float(best_thr)},
    "models/fraud_model.joblib"
)

sample = x_test.copy()
sample["Class"] = y_test 

demo = pd.concat([
    sample[sample["Class"]==1],
    sample[sample["Class"]==0].sample(400 , random_state=42)
])

demo.sample(frac=1, random_state=42).to_csv("data/sample_transactions.csv", index = False)
print("Saved model and sample")

def cost_rc(y_true, prob, amount, thr, rc):
    flagged = prob >= thr
    missed = (y_true == 1) & (~flagged)
    return amount[missed].sum() + rc * flagged.sum()

print("\nCost with no model (flag nothing):", round(amt_test[y_true_test == 1].sum(), 2))

for rc in [2, 5, 10, 20]:

    # Choose the best threshold using training predictions
    c = [
        cost_rc(y_tr, oof, amt_tr, t, rc)
        for t in thresholds
    ]

    thr_rc = thresholds[int(np.argmin(c))]

    # Evaluate the selected threshold on unseen test data
    test_c = cost_rc(
        y_true_test,
        test_prob,
        amt_test,
        thr_rc,
        rc
    )

    print(
        f"Review cost {rc}: "
        f"threshold {thr_rc:.2f} "
        f"(chosen on training), "
        f"test cost {test_c:.2f}"
    )

extreme = ((test_prob < 0.05) | (test_prob > 0.95)).mean()
print("Share of test probabilities below 0.05 or above 0.95:", round(extreme, 3))

# Compare predictions at thresholds 0.50 and 0.57

pred_05 = (test_prob >= 0.5).astype(int)
pred_057 = (test_prob >= 0.57).astype(int)

print("\nThreshold Prediction Analysis:")

print("Predictions changed:", (pred_05 != pred_057).sum())

print(
    "Transactions between 0.50 and 0.57:",
    ((test_prob >= 0.5) & (test_prob < 0.57)).sum()
)

mask = (oof >= 0.57) & (oof < 0.58) & (y_tr == 1)
print("Fraud amounts with out-of-fold score between 0.57 and 0.58:", amt_tr[mask])