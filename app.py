
import streamlit as st
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Customer Support Ticket Classifier",
    page_icon="🎫",
    layout="centered"
)

# Load saved models
category_model = joblib.load("models/category_model.pkl")
category_vectorizer = joblib.load("models/category_vectorizer.pkl")

priority_model = joblib.load("models/priority_model.pkl")
priority_vectorizer = joblib.load("models/priority_vectorizer.pkl")

# Application title
st.title("🎫 Intelligent Customer Support Ticket Classification")

st.write(
    "Enter a customer support ticket to predict its category and priority."
)

# User inputs
ticket_subject = st.text_input("Ticket Subject")

ticket_description = st.text_area(
    "Ticket Description",
    height=150,
    placeholder="Describe your issue here..."
)

# Prediction button
if st.button("Predict Ticket"):

    if ticket_subject.strip() and ticket_description.strip():

        # Combine input text
        ticket_text = (
            ticket_subject + " " + ticket_description
        ).lower()

        # Transform text
        category_features = category_vectorizer.transform([ticket_text])
        priority_features = priority_vectorizer.transform([ticket_text])

        # Predictions
        predicted_category =  category_model.predict(category_features)[0]
        predicted_priority = priority_model.predict(priority_features)[0]

        # Prediction probabilities
        category_probabilities = category_model.predict_proba(category_features)[0]
        priority_probabilities = priority_model.predict_proba(priority_features)[0]

        category_confidence = max(category_probabilities) * 100
        priority_confidence = max(priority_probabilities) * 100

        # Display results
        st.success("Prediction completed!")

        st.subheader("Prediction Results")

        st.write("**Ticket Category:**", predicted_category)
        st.write("**Category Model Confidence:**", f"{category_confidence:.2f}%")

        st.write("**Ticket Priority:**", predicted_priority)
        st.write("**Priority Model Confidence:**", f"{priority_confidence:.2f}%")

    else:
        st.warning("Please enter both subject and description.")

st.divider()

st.header("Batch Ticket Prediction")

uploaded_file = st.file_uploader(
    "Upload a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    import pandas as pd

    batch_df = pd.read_csv(uploaded_file)

    required_columns = ["Ticket_Subject", "Ticket_Description"]

    if not all(col in batch_df.columns for col in required_columns):
        st.error(
            "CSV must contain Ticket_Subject and Ticket_Description columns."
        )

    elif batch_df[required_columns].isnull().any().any():
        st.error("CSV contains missing ticket subjects or descriptions.")

    else:
        batch_text = (
            batch_df["Ticket_Subject"].astype(str)
            + " "
            + batch_df["Ticket_Description"].astype(str)
        ).str.lower()

        category_features = category_vectorizer.transform(batch_text)
        priority_features = priority_vectorizer.transform(batch_text)

        batch_df["Predicted_Category"] = category_model.predict(
            category_features
        )

        batch_df["Predicted_Priority"] = priority_model.predict(
            priority_features
        )

        st.success("Batch prediction completed!")

        st.dataframe(batch_df)

        csv_output = batch_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Predictions",
            data=csv_output,
            file_name="ticket_predictions.csv",
            mime="text/csv"
        )
