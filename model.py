

import pickle
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


#  Preprocess text
def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    return text.lower().strip()


#  Load dataset
def load_dataset(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    df = pd.read_csv(filepath)

    required_columns = ['text', 'category']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df.dropna(subset=['text', 'category'])

    if df.empty:
        raise ValueError("Dataset is empty after cleaning")

    return df


#  Train model
def train_model(df: pd.DataFrame):

    # Preprocess
    df['processed_text'] = df['text'].apply(preprocess_text)

    # TF-IDF with stopwords + bigrams
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words='english'
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'],
    df['category'],
    test_size=0.2,
    random_state=42
    )

    # Transform text
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train model
    model = LogisticRegression(max_iter=300)
    model.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    return model, vectorizer, accuracy


#  Save model
def save_artifacts(model, vectorizer):
    pickle.dump(model, open("model.pkl", "wb"))
    pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
    print("Model and vectorizer saved!")


#  Load model
def load_artifacts():
    if not os.path.exists("model.pkl") or not os.path.exists("vectorizer.pkl"):
        raise FileNotFoundError("Model or vectorizer not found")

    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

    return model, vectorizer


#  Predict function
def predict_category(text: str):

    if not text or not isinstance(text, str):
        raise ValueError("Enter valid text")

    model, vectorizer = load_artifacts()

    processed = preprocess_text(text)
    vec = vectorizer.transform([processed])

    prediction = model.predict(vec)[0]

    #  Confidence score (extra feature)
    confidence = max(model.predict_proba(vec)[0])

    return prediction, round(confidence * 100, 2)


#  Main function
def main():

    print("Starting Training...")

    df = load_dataset("data.csv")
    print(f"Loaded {len(df)} rows")

    model, vectorizer, accuracy = train_model(df)

    print(f"Accuracy: {accuracy * 100:.2f}%")

    save_artifacts(model, vectorizer)

    print("\n Testing Prediction:")

    test = "swiggy pizza order"
    category, confidence = predict_category(test)

    print(f"Input: {test}")
    print(f"Prediction: {category} ({confidence}%)")


if __name__ == "__main__":
    main()