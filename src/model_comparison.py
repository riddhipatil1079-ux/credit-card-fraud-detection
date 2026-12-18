import pandas as pd
from sklearn.model_selection import train_test_split , StratifiedKFold , cross_validate
from sklearn.preprocessing import StandardScaler 
from sklearn.compose import ColumnTransformer
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier , HistGradientBoostingClassifier
from imblearn.pipeline import Pipeline 

#load cleaned dataset
df = pd.read_csv("data/creditcard_cleaned.csv")

x = df.drop("Class" , axis=1)
y = df["Class"]

#split into training and testing
x_train , x_test , y_train , y_test = train_test_split(x,y,test_size = 0.2,stratify=y, random_state=42)
print("Training records : " , x_train.shape)
print("Testing records : " , x_test.shape)

print("\nTraining class distribution : " )
print(y_train.value_counts())
print("\nTesting class distribution : " )
print(y_test.value_counts())

def prep() :
    return ColumnTransformer(
        transformers = [
            ("scale" , StandardScaler() , ["Amount" , "Time"])
        ],
        remainder = "passthrough"
    )

def under() :
    return RandomUnderSampler(
        sampling_strategy = 0.1 , 
        random_state = 42
    )

models = {
    "Logistic Regression (Class Weights)" : Pipeline([
        ("prep" , prep()),
        ("model" , LogisticRegression(
            class_weight = "balanced" ,
            max_iter = 1000
        ))
    ]),

    "Logistic Regression(Under Sampling)" : Pipeline([
        ("prep" , prep()),
        ("under" , under()),
        ("model" , LogisticRegression(
            max_iter=1000,
        ))
    ]),

    "Random Forest(Under Sampling)" : Pipeline([
        ("prep" , prep()),
        ("under" , under()),
        ("model" , RandomForestClassifier(
            n_estimators=100,
            n_jobs = -1,
            random_state =42
        ))
    ]),

    "HistGradientBoosting (Under Sampling)" : Pipeline([
        ("prep" , prep()),
        ("under" , under()),
        ("model" , HistGradientBoostingClassifier(
            random_state=42
        ))
    ])
}

print("\nModels created succesfully : " , len(models))


cv = StratifiedKFold(
    n_splits =5,
    random_state =42,
    shuffle = True
)

scoring = {
    "avg_precision" :  "average_precision",
    "precision" : "precision",
    "recall" : "recall" ,
    "f1" : "f1"
}

rows=[]

for name , pipe in models.items() :
    print("Running cross validation for : " , name)
    res = cross_validate(
        pipe , x_train , y_train , cv=cv,scoring=scoring )

    rows.append({
        "model" : name ,
        "avg_precision" : res["test_avg_precision"].mean(),
        "precision" : res["test_precision"].mean(),
        "recall" : res["test_recall"].mean(),
        "f1" : res["test_f1"].mean() 
    })

results = pd.DataFrame(rows)

results = results.sort_values(
    by = "avg_precision" , ascending = False
)

print("Model comparison results\n")
print(results.round(4))

results.to_csv("outputs/model_comparison.csv", index=False)
