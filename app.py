import streamlit as st
import pickle
from lime.lime_text import LimeTextExplainer

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

explainer = LimeTextExplainer(class_names=model.classes_)

st.title("💸 Smart Expense Categorizer")

st.write("Enter your expense description below 👇")

user_input = st.text_input("Enter your expense:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter something")
    else:
        # Prediction
        vec = vectorizer.transform([user_input])
        prediction = model.predict(vec)[0]
        confidence = max(model.predict_proba(vec)[0])

        st.success(f"Category: {prediction}")
        st.info(f"Confidence: {confidence*100:.2f}%")

        # LIME Explanation
        exp = explainer.explain_instance(
            user_input,
            lambda x: model.predict_proba(vectorizer.transform(x)),
            num_features=5
        )

        st.write("### 🔍 Why this prediction?")
        st.components.v1.html(exp.as_html(), height=400)