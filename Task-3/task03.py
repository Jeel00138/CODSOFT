import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("Current Folder:", os.getcwd())
print("Files:", os.listdir())

df = pd.read_csv("Churn_Modelling.csv")

print("\nDataset Loaded Successfully")
print(df.head())

df = df.drop(["RowNumber","CustomerId","Surname"], axis=1)

df = pd.get_dummies(df, drop_first=True)

X = df.drop("Exited", axis=1)
y = df["Exited"]

df_small = df.sample(5000, random_state=42)
X = df_small.drop("Exited", axis=1)
y = df_small["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=40000)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, pred))
print("\nClassification Report:\n")
print(classification_report(y_test, pred))

print("\nTask-3 Completed Successfully!")
