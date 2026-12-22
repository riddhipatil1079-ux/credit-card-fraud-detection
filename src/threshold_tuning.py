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