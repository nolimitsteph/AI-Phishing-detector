import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


#here am loading the dataset
#df is the name i gave to the dataframe

df = pd.read_csv("dataset/SpamAssasin.csv")


#created a better dataframe with just the columns i need for my model(subject and body)
df["text"] = df["subject"].fillna("") + " " + df["body"].fillna("")


X = df["text"]
y = df["label"]


#Spliting the dataset into training and testing data (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


#Creating the TF-IDF vectorizer
vectorizer = TfidfVectorizer()


#Learning the vocabulary from the training emails
#and converting the training emails into TF-IDF vectors
X_train = vectorizer.fit_transform(X_train)


#Using the same vocabulary to transform the test emails
X_test = vectorizer.transform(X_test)


#creating and training the Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)


#saving the trained model and vectorizer
joblib.dump(model, "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")


#predicting the labels of the test emails
predictions = model.predict(X_test)


#the accuracy
accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy * 100:.2f}%")


"""notes
# print(X.head())
# print(df.info())
# print(df.describe())
# print(df.isnull().sum())
# print(df["label"].value_counts())
# print(df[df["label"] == 0][["subject", "body"]].head())
# print(df[df["label"] == 1][["subject", "body"]].head())
"""