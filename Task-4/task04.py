import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("spam.csv", encoding="latin-1")

df = df[['v1','v2']]
df.columns = ['label','message']

print(df.head())

df['label'] = df['label'].map({'ham':0,'spam':1})

def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-z ]','',text)
    return text

df['message'] = df['message'].apply(clean)

X = df['message']
y = df['label']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

vectorizer = TfidfVectorizer(stop_words="english",max_features=3000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec,y_train)

pred = model.predict(X_test_vec)

print("\nAccuracy:",accuracy_score(y_test,pred))
print("\nReport:\n")
print(classification_report(y_test,pred))

while True:
    msg = input("\nEnter SMS (exit to stop): ")
    if msg=="exit":
        break
    msg = clean(msg)
    vec = vectorizer.transform([msg])
    res = model.predict(vec)[0]

    if res==1:
        print("SPAM MESSAGE")
    else:
        print("NORMAL MESSAGE")
