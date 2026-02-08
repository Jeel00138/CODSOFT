import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

def load_plot(file):
    plots = []

    with open(file, encoding="utf-8") as f:
        for line in f:
            parts = line.split(":::")
            if len(parts)>=3:
                plots.append(parts[2].strip())
    return plots

def load_genre(file):
    genres = []

    with open(file, encoding="utf-8") as f:
        for line in f:
            parts = line.split(":::")
            if len(parts)>=3:
                genres.append(parts[2].strip())
    return genres

X = load_plot("train_data.txt")
y = load_genre("test_data_solution.txt")

# reduce size
X = X[:20000]
y = y[:20000]

print("Samples:",len(X))

def clean(t):
    return re.sub(r'[^a-z ]','',t.lower())

X = [clean(i) for i in X]

vec = TfidfVectorizer(stop_words="english",max_features=3000)
X_vec = vec.fit_transform(X)

model = MultinomialNB()
model.fit(X_vec,y)

print("Model trained")

while True:
    text = input("\nEnter movie plot: ")
    if text=="exit":
        break
    text = clean(text)
    v = vec.transform([text])
    print("Predicted Genre:",model.predict(v)[0])
