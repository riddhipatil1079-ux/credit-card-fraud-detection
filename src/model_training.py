import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    recall_score,
    average_precision_score,
    precision_recall_curve
)

#load train test split
x_train = pd.read_csv("data/x_train.csv")
x_test = pd.read_csv("data/x_test.csv")
y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

print("Training data : " , x_train.shape)
print("Testing data : " , x_test.shape)

#feature scaling 
cols = ["Amount" , "Time"]
scaler = StandardScaler()
x_train[cols] = scaler.fit_transform(x_train[cols])
x_test[cols] = scaler.transform(x_test[cols])

#dummy classifier 
dummy = DummyClassifier(strategy = "most_frequent")
dummy.fit(x_train , y_train)
dummy_pred = dummy.predict(x_test)

print("DUMMY CLASSIFIER RESULTS")
print("Accuracy : " , accuracy_score(y_test , dummy_pred))
print("Fraud Recall : " , recall_score(y_test , dummy_pred , zero_division =0))

#logistic regression 
lr = LogisticRegression(max_iter = 1000)
lr.fit(x_train , y_train)
lr_pred = lr.predict(x_test)
lr_prob = lr.predict_proba(x_test)[:, 1]

print("\nLOGISTIC REGRESSION RESULTS")
print(classification_report(y_test , lr_pred))
print("Accuracy : " , accuracy_score(y_test , lr_pred))
print("Fraud recall : " , recall_score(y_test , lr_pred , zero_division =0))
print("Confusion Matrix : \n" , confusion_matrix(y_test,lr_pred))
print("Average Precision score : " , average_precision_score(y_test , lr_prob))

precision, recall, thresholds = precision_recall_curve(
    y_test, lr_prob
)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve: Logistic Regression")

plt.tight_layout()
plt.savefig("outputs/precision_recall_curve.png")
plt.show()