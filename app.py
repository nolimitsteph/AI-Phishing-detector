import streamlit as st
import joblib 

st.title("Phishing Email detector")

model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")   

st.write(
    "Paste an email below and let the AI determine whether it is phishing or legitimate."
)

subject = st.text_input("Email Subject")
body = st.text_area("Email Body")

if st.button("Analyze Email"):
    text = subject + " " + body

    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)

    probabilities = model.predict_proba(text_vector)

    if prediction[0] == 1:
        confidence = probabilities[0][1]
        st.error(" Phishing Email Detected!!!")
        st.write(f"Confidence: {confidence * 100:.2f}%")

    else:
        confidence = probabilities[0][0]
        st.success(" Legitimate Email")
        st.write(f"Confidence: {confidence * 100:.2f}%")