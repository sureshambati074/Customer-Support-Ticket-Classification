
import streamlit as st
import pandas as pd
import joblib
import re

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="TicketIQ | Support Intelligence",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F4F7FB;
}

.stApp .main {
    color: #142541;
}

[data-testid="stSidebar"] {
    background-color: #101D35;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: #192B49;
    padding: 12px;
    border-radius: 8px;
    margin-bottom: 6px;
}

.main-title {
    color: #142541 !important;
    font-size: 32px;
    font-weight: 800;
}

.subtitle {
    color: #68778D !important;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    color: #142541 !important;
    font-size: 21px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

.hero {
    background: linear-gradient(120deg, #142541, #087F8C);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 30px;
    font-weight: 800;
}

.hero p {
    color: #E0F2F4 !important;
    font-size: 15px;
}

.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
.stMarkdown h4 {
    color: #142541 !important;
}

.stMarkdown p,
.stMarkdown li {
    color: #52627A !important;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E4EAF2;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(20, 37, 65, 0.04);
}

div[data-testid="stMetricLabel"] {
    color: #68778D !important;
}

div[data-testid="stMetricValue"] {
    color: #142541 !important;
    font-weight: 700;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #087F8C;
    color: white !important;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 600;
    min-height: 44px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #066B76;
    color: white !important;
}

.stDownloadButton > button {
    background: #142541;
    color: white !important;
    border-radius: 8px;
    border: none;
}

div[data-testid="stForm"] {
    background: white;
    padding: 20px;
    border: 1px solid #E4EAF2;
    border-radius: 12px;
}

.stTextInput label,
.stTextArea label,
.stFileUploader label {
    color: #142541 !important;
}

.stTextInput input,
.stTextArea textarea {
    color: #142541 !important;
    background-color: white !important;
    border: 1px solid #CBD5E1;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #94A3B8 !important;
}

[data-testid="stDataFrame"] {
    background: white;
}

.stProgress > div > div > div {
    background-color: #087F8C;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD CATEGORY MODEL
# ==========================================

@st.cache_resource
def load_category_model():
    model = joblib.load("models/category_model.pkl")
    vectorizer = joblib.load("models/category_vectorizer.pkl")
    return model, vectorizer


try:
    category_model, category_vectorizer = load_category_model()

except Exception as e:
    st.error("Unable to load the category model.")
    st.code(str(e))
    st.stop()


# ==========================================
# TEXT PREPROCESSING
# ==========================================

def prepare_ticket_text(subject, description):

    text = str(subject) + " " + str(description)

    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🎫 TicketIQ")
    st.caption("CUSTOMER SUPPORT INTELLIGENCE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Single Ticket",
            "Batch Analysis"
        ]
    )

    st.divider()

    st.markdown("### AI Model Information")
    st.markdown("**Category Model:** Loaded")
    st.markdown("**Text Processing:** TF-IDF")
    st.markdown("**Classification:** 5 Categories")

    st.divider()

    st.caption("TicketIQ | Machine Learning Project")


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Customer Support Intelligence</h1>
        <p>
        Intelligent customer support ticket classification
        using machine learning. Automatically identify ticket
        categories to support efficient ticket management.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="main-title">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Your centralized customer support classification platform.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Classification Models", "1")
    c2.metric("Text Processing", "TF-IDF")
    c3.metric("Prediction Modes", "2")

    st.markdown(
        '<div class="section-title">Platform Capabilities</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🎯 Category Classification")

        st.write(
            "Automatically identify the category of customer "
            "support tickets using a trained machine learning model."
        )

        st.markdown("### 📁 Batch Processing")

        st.write(
            "Upload multiple tickets through a CSV file "
            "and classify them together."
        )

    with col2:

        st.markdown("### 🔍 Single Ticket Analysis")

        st.write(
            "Enter an individual ticket's subject and description "
            "to obtain its predicted category."
        )

        st.markdown("### 📥 Export Results")

        st.write(
            "Download classified tickets in CSV format "
            "for further analysis and reporting."
        )

    st.info(
        "The application predicts ticket categories. "
        "Predictions should be reviewed before important "
        "customer-support decisions."
    )


# ==========================================
# SINGLE TICKET PREDICTION
# ==========================================

elif page == "Single Ticket":

    st.markdown(
        '<div class="main-title">Single Ticket Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter ticket information to predict its category.</div>',
        unsafe_allow_html=True
    )

    with st.form("ticket_prediction_form"):

        st.markdown("### Ticket Information")

        ticket_subject = st.text_input(
            "Ticket Subject",
            placeholder="Example: Unable to access my account"
        )

        ticket_description = st.text_area(
            "Ticket Description",
            height=180,
            placeholder="Describe the customer's issue in detail..."
        )

        submitted = st.form_submit_button(
            "Analyze Ticket",
            use_container_width=True
        )

    if submitted:

        if not ticket_subject.strip() or not ticket_description.strip():

            st.warning(
                "Please enter both ticket subject and description."
            )

        else:

            try:

                ticket_text = prepare_ticket_text(
                    ticket_subject,
                    ticket_description
                )

                features = category_vectorizer.transform(
                    [ticket_text]
                )

                predicted_category = category_model.predict(
                    features
                )[0]

                st.divider()

                st.markdown("### Prediction Results")

                st.metric(
                    "Predicted Category",
                    str(predicted_category)
                )

                st.success("Ticket category prediction completed!")

                st.caption(
                    "This is a machine learning prediction, "
                    "not a guarantee of correctness."
                )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# ==========================================
# BATCH TICKET ANALYSIS
# ==========================================

elif page == "Batch Analysis":

    st.markdown(
        '<div class="main-title">Batch Ticket Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Classify multiple customer support tickets using a CSV file.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Upload Ticket Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Required columns: Ticket_Subject and Ticket_Description"
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            required_columns = [
                "Ticket_Subject",
                "Ticket_Description"
            ]

            missing_columns = [
                col for col in required_columns
                if col not in batch_df.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif batch_df.empty:

                st.warning("The uploaded CSV contains no tickets.")

            elif batch_df[required_columns].isnull().any().any():

                st.error(
                    "CSV contains missing ticket subjects "
                    "or descriptions. Please correct them and upload again."
                )

            elif (
                batch_df["Ticket_Subject"].astype(str).str.strip().eq("").any()
                or
                batch_df["Ticket_Description"].astype(str).str.strip().eq("").any()
            ):

                st.error(
                    "CSV contains blank ticket subjects "
                    "or descriptions."
                )

            else:

                st.markdown("### Dataset Preview")

                c1, c2 = st.columns(2)

                c1.metric("Total Tickets", len(batch_df))
                c2.metric("Total Columns", len(batch_df.columns))

                st.dataframe(
                    batch_df.head(10),
                    use_container_width=True
                )

                if st.button(
                    "Classify All Tickets",
                    use_container_width=True
                ):

                    try:

                        batch_text = [
                            prepare_ticket_text(subject, description)
                            for subject, description in zip(
                                batch_df["Ticket_Subject"],
                                batch_df["Ticket_Description"]
                            )
                        ]

                        features = category_vectorizer.transform(
                            batch_text
                        )

                        result_df = batch_df.copy()

                        result_df["Predicted_Category"] = (
                            category_model.predict(features)
                        )

                        st.success(
                            "Batch classification completed!"
                        )

                        st.markdown("### Classification Summary")

                        category_counts = (
                            result_df["Predicted_Category"]
                            .value_counts()
                        )

                        for category, count in category_counts.items():

                            st.metric(
                                str(category),
                                int(count)
                            )

                        st.markdown("### Classified Ticket Results")

                        st.dataframe(
                            result_df,
                            use_container_width=True
                        )

                        csv_output = result_df.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="Download Classification Report",
                            data=csv_output,
                            file_name="ticket_predictions.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

                    except Exception as e:

                        st.error(
                            f"Batch classification failed: {e}"
                        )

        except Exception as e:

            st.error(f"Unable to read CSV file: {e}")
