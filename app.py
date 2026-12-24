
import streamlit as st
import pandas as pd
import joblib
import re
from pathlib import Path


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Customer Support Ticket Classification",
    page_icon="🎫",
    layout="wide"
)


# =========================================================
# CUSTOM THEME - NATIVE STREAMLIT ONLY
# =========================================================

st.title("🎫 Customer Support Ticket Classification")

st.caption(
    "An AI-powered application to classify customer support tickets "
    "into the appropriate issue categories."
)

st.divider()


# =========================================================
# LOAD TRAINED MODEL AND VECTORIZER
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "category_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "category_vectorizer.pkl"


@st.cache_resource
def load_models():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


try:
    model, vectorizer = load_models()
    models_loaded = True

except FileNotFoundError:
    models_loaded = False
    st.error(
        "Model files not found. Please check that these files exist:\n\n"
        "- models/category_model.pkl\n"
        "- models/category_vectorizer.pkl"
    )

except Exception as e:
    models_loaded = False
    st.error(f"Error loading model files: {e}")


# =========================================================
# TEXT PREPROCESSING
# =========================================================

def preprocess_text(subject, description):

    text = str(subject) + " " + str(description)

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_category(subject, description):

    text = preprocess_text(subject, description)

    transformed_text = vectorizer.transform([text])

    prediction = model.predict(transformed_text)[0]

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(transformed_text)[0]
        confidence = float(max(probabilities)) * 100

    return prediction, confidence


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Single Ticket",
        "Batch Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Customer Support Ticket Classification System"
)


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.header("Dashboard")

    st.write(
        "Welcome to the Customer Support Ticket Classification System. "
        "This application uses a Machine Learning model to automatically "
        "identify the issue category of customer support tickets."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Total Dataset Records",
            value="20,000"
        )

    with col2:
        st.metric(
            label="Issue Categories",
            value="5"
        )

    with col3:
        st.metric(
            label="Classification Model",
            value="Logistic Regression"
        )

    st.divider()

    st.subheader("Available Features")

    feature_col1, feature_col2 = st.columns(2)

    with feature_col1:
        st.markdown("### 🎫 Single Ticket Classification")

        st.write(
            "Enter an individual ticket subject and description "
            "to predict its issue category."
        )

    with feature_col2:
        st.markdown("### 📁 Batch Ticket Classification")

        st.write(
            "Upload a CSV file containing multiple customer support "
            "tickets and classify them together."
        )

    st.divider()

    st.subheader("Supported Issue Categories")

    categories = [
        "Technical",
        "Billing",
        "Account",
        "General Inquiry",
        "Fraud"
    ]

    category_cols = st.columns(5)

    for col, category in zip(category_cols, categories):
        with col:
            st.info(category)


# =========================================================
# SINGLE TICKET CLASSIFICATION
# =========================================================

elif page == "Single Ticket":

    st.header("Single Ticket Classification")

    st.write(
        "Enter the ticket details below to predict the issue category."
    )

    with st.form("single_ticket_form"):

        ticket_subject = st.text_input(
            "Ticket Subject",
            placeholder="Enter ticket subject"
        )

        ticket_description = st.text_area(
            "Ticket Description",
            placeholder="Enter ticket description",
            height=150
        )

        submit_ticket = st.form_submit_button(
            "Classify Ticket",
            use_container_width=True
        )

    if submit_ticket:

        if not ticket_subject.strip() or not ticket_description.strip():

            st.warning(
                "Please enter both the ticket subject and description."
            )

        elif models_loaded:

            try:

                prediction, confidence = predict_category(
                    ticket_subject,
                    ticket_description
                )

                st.divider()

                st.subheader("Classification Result")

                st.success(
                    f"Predicted Category: {prediction}"
                )

                if confidence is not None:

                    st.metric(
                        label="Model Confidence",
                        value=f"{confidence:.2f}%"
                    )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# =========================================================
# BATCH TICKET CLASSIFICATION
# =========================================================

elif page == "Batch Analysis":

    st.header("Batch Ticket Classification")

    st.write(
        "Upload a CSV file containing customer support tickets "
        "to classify multiple tickets at once."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.write(
                f"Total records uploaded: {len(input_df):,}"
            )

            st.dataframe(
                input_df.head(),
                use_container_width=True
            )

            required_columns = [
                "Ticket_Subject",
                "Ticket_Description"
            ]

            missing_columns = [
                column
                for column in required_columns
                if column not in input_df.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif input_df.empty:

                st.warning("The uploaded CSV file is empty.")

            else:

                if st.button(
                    "Classify All Tickets",
                    use_container_width=True
                ):

                    if not models_loaded:

                        st.error(
                            "Models are not loaded. "
                            "Please check the model files."
                        )

                    else:

                        result_df = input_df.copy()

                        # Validate ticket fields
                        valid_rows = (
                            result_df["Ticket_Subject"]
                            .fillna("")
                            .astype(str)
                            .str.strip()
                            .ne("")
                            &
                            result_df["Ticket_Description"]
                            .fillna("")
                            .astype(str)
                            .str.strip()
                            .ne("")
                        )

                        if not valid_rows.all():

                            st.error(
                                "Some rows have empty ticket subjects "
                                "or descriptions. Please correct the CSV "
                                "and upload it again."
                            )

                        else:

                            try:

                                # Prepare ticket text
                                combined_text = (
                                    result_df["Ticket_Subject"]
                                    .astype(str)
                                    + " "
                                    + result_df["Ticket_Description"]
                                    .astype(str)
                                )

                                combined_text = (
                                    combined_text
                                    .str.lower()
                                    .str.replace(
                                        r"\s+",
                                        " ",
                                        regex=True
                                    )
                                    .str.strip()
                                )

                                # Transform text
                                transformed_data = (
                                    vectorizer.transform(combined_text)
                                )

                                # Predict categories
                                predictions = model.predict(
                                    transformed_data
                                )

                                result_df["Predicted_Category"] = (
                                    predictions
                                )

                                st.success(
                                    "All tickets classified successfully!"
                                )

                                st.divider()

                                # -------------------------------------
                                # CLASSIFICATION SUMMARY
                                # -------------------------------------

                                st.markdown(
                                    "### Classification Summary"
                                )

                                category_counts = (
                                    result_df["Predicted_Category"]
                                    .value_counts()
                                )

                                category_order = [
                                    "Technical",
                                    "Billing",
                                    "Account",
                                    "General Inquiry",
                                    "Fraud"
                                ]

                                # Display category counts
                                # Using native Streamlit components
                                for start in range(
                                    0,
                                    len(category_order),
                                    3
                                ):

                                    categories = category_order[
                                        start:start + 3
                                    ]

                                    cols = st.columns(3)

                                    for col, category in zip(
                                        cols,
                                        categories
                                    ):

                                        count = int(
                                            category_counts.get(
                                                category,
                                                0
                                            )
                                        )

                                        with col:

                                            st.markdown(
                                                f"**{category}**"
                                            )

                                            st.subheader(
                                                f"{count:,}"
                                            )

                                st.divider()

                                # -------------------------------------
                                # CLASSIFIED TICKET RESULTS
                                # -------------------------------------

                                st.markdown(
                                    "### Classified Ticket Results"
                                )

                                st.dataframe(
                                    result_df,
                                    use_container_width=True
                                )

                                # -------------------------------------
                                # DOWNLOAD RESULTS
                                # -------------------------------------

                                csv_data = result_df.to_csv(
                                    index=False
                                ).encode("utf-8")

                                st.download_button(
                                    label="Download Classified Results",
                                    data=csv_data,
                                    file_name="ticket_predictions.csv",
                                    mime="text/csv",
                                    use_container_width=True
                                )

                            except Exception as e:

                                st.error(
                                    f"Classification failed: {e}"
                                )

        except Exception as e:

            st.error(
                f"Unable to read the uploaded CSV file: {e}"
            )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Customer Support Ticket Classification | "
    "Machine Learning Project"
)
