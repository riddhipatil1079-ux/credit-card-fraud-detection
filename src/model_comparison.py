import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.compose import ColumnTransformer
from sklearn.under_sampling import RandomUnderSampler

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
        reminder = "passthrough"
    )

def under() :
    return RandomUnderSampler(
        sampling_strategy = 0.1 , 
        random_state = 42
    )
