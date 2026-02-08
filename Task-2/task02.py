import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

train = pd.read_csv("fraudTrain.csv")
test = pd.read_csv("fraudTest.csv")

print("Train rows:",len(train))
print("Test rows:",len(test))

train = train.sample(30000, random_state=42)
test = test.sample(10000, random_state=42)

drop_cols = ["trans_date_trans_time","cc_num","merchant","first","last","street","city","state","zip","job","dob","trans_num","unix_time"]

train = train.drop(columns=drop_cols)
test = test.drop(columns=drop_cols)

train = pd.get_dummies(train)
test = pd.get_dummies(test)

train, test = train.align(test, join="left", axis=1, fill_value=0)

X_train = train.drop("is_fraud",axis=1)
y_train = train["is_fraud"]

X_test = test.drop("is_fraud",axis=1)
y_test = test["is_fraud"]

model = LogisticRegression(max_iter=500)
model.fit(X_train,y_train)

pred = model.predict(X_test)

print("\nAccuracy:",accuracy_score(y_test,pred))
print("\nReport:\n")
print(classification_report(y_test,pred))
