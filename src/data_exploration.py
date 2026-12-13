import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler 
import seaborn as sns
from sklearn.model_selection import train_test_split

#load dataset
df = pd.read_csv("data/creditcard.csv")
print("First five rows")
print(df.head())

print("Dataset information")
df.info()

print("Dataset shape : " , df.shape)

#data cleaning
print("\nDuplicate records : " , df.duplicated().sum())
df = df.drop_duplicates()
print("Duplicates removed")

print("\nMissing values : ")
print(df.isnull().sum())

#train test split
x = df.drop("Class" , axis =1)
y = df["Class"]
x_train , x_test , y_train , y_test = train_test_split(x,y,test_size = 0.2,stratify=y, random_state=42)

#save cleaned dataset
df.to_csv("creditcard_cleaned.csv" , index = False)

#save train test split
x_train.to_csv("x_train.csv" , index= False)
y_train.to_csv("y_train.csv" , index= False)
x_test.to_csv("x_test.csv" , index= False)
y_test.to_csv("y_test.csv" , index= False)


print("\nStatistical summary : ")
print(df.describe())

print("\nClass Distribution")
print(df["Class"].value_counts())
#0 = legitimate transaction
#1 = fraud transaction 

print("\nClass Distribution (%):")
print(df["Class"].value_counts(normalize=True) * 100)

#visualization
plt.figure(figsize=(7,5))
ax = sns.countplot(x = df["Class"])
ax.bar_label(ax.containers[0])
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Frequency")
plt.xticks([0,1] , ["Legitimate" , "Fraud"])
plt.tight_layout()
plt.show()
plt.savefig("outputs/class_distribution.png")