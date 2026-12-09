
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nLoading customer support dataset...")

df = pd.read_csv("dataset/customer_support_tickets.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 2. DATA VALIDATION
# ==========================================

required_columns = [
    "Ticket_Subject",
    "Ticket_Description",
    "Issue_Category",
    "Priority_Level"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in required columns.")

print("\nData validation completed!")


# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

print("\nPreprocessing ticket text...")

df["Text"] = (
    df["Ticket_Subject"].astype(str)
    + " "
    + df["Ticket_Description"].astype(str)
)

df["Text"] = (
    df["Text"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

X = df["Text"]

y_category = df["Issue_Category"]
y_priority = df["Priority_Level"]

print("Text preprocessing completed!")
print("Total records:", len(X))


# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

print("\nSplitting dataset...")

(
    X_train_cat,
    X_test_cat,
    y_train_cat,
    y_test_cat
) = train_test_split(
    X,
    y_category,
    test_size=0.2,
    random_state=42,
    stratify=y_category
)

(
    X_train_pri,
    X_test_pri,
    y_train_pri,
    y_test_pri
) = train_test_split(
    X,
    y_priority,
    test_size=0.2,
    random_state=42,
    stratify=y_priority
)

print("Training samples:", len(X_train_cat))
print("Testing samples:", len(X_test_cat))


# ==========================================
# 5. CATEGORY CLASSIFICATION
# ==========================================

print("\nTraining category classification model...")

category_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_cat_tfidf = category_vectorizer.fit_transform(
    X_train_cat
)

X_test_cat_tfidf = category_vectorizer.transform(
    X_test_cat
)

category_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

category_model.fit(
    X_train_cat_tfidf,
    y_train_cat
)

y_pred_cat = category_model.predict(
    X_test_cat_tfidf
)


# ==========================================
# 6. CATEGORY MODEL EVALUATION
# ==========================================

print("\n========== CATEGORY RESULTS ==========")

print(
    "\nAccuracy:",
    accuracy_score(y_test_cat, y_pred_cat)
)

print("\nClassification Report:")

print(
    classification_report(
        y_test_cat,
        y_pred_cat,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test_cat,
        y_pred_cat,
        labels=category_model.classes_
    )
)


# ==========================================
# 7. PRIORITY CLASSIFICATION
# ==========================================

print("\nTraining priority classification model...")

priority_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_pri_tfidf = priority_vectorizer.fit_transform(
    X_train_pri
)

X_test_pri_tfidf = priority_vectorizer.transform(
    X_test_pri
)

priority_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

priority_model.fit(
    X_train_pri_tfidf,
    y_train_pri
)

y_pred_pri = priority_model.predict(
    X_test_pri_tfidf
)


# ==========================================
# 8. PRIORITY MODEL EVALUATION
# ==========================================

print("\n========== PRIORITY RESULTS ==========")

print(
    "\nAccuracy:",
    accuracy_score(y_test_pri, y_pred_pri)
)

print("\nClassification Report:")

print(
    classification_report(
        y_test_pri,
        y_pred_pri,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test_pri,
        y_pred_pri,
        labels=priority_model.classes_
    )
)


# ==========================================
# 9. SAVE TRAINED MODELS
# ==========================================

print("\nSaving trained models...")

os.makedirs("models", exist_ok=True)

joblib.dump(
    category_model,
    "models/category_model.pkl"
)

joblib.dump(
    category_vectorizer,
    "models/category_vectorizer.pkl"
)

joblib.dump(
    priority_model,
    "models/priority_model.pkl"
)

joblib.dump(
    priority_vectorizer,
    "models/priority_vectorizer.pkl"
)


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

category_accuracy = accuracy_score(
    y_test_cat,
    y_pred_cat
)

priority_accuracy = accuracy_score(
    y_test_pri,
    y_pred_pri
)

print("\n===================================")
print("CUSTOMER SUPPORT TICKET PROJECT")
print("===================================")

print(f"Total records: {len(df)}")

print(f"Category Accuracy: {category_accuracy:.4f}")

print(f"Priority Accuracy: {priority_accuracy:.4f}")

print("\nAll models and vectorizers saved successfully!")

print("\nSaved files:")

print("1. models/category_model.pkl")
print("2. models/category_vectorizer.pkl")
print("3. models/priority_model.pkl")
print("4. models/priority_vectorizer.pkl")

print("\nTraining pipeline completed!")

# ==========================================
# 11. PRIORITY MODEL WITH CATEGORY FEATURE
# ==========================================

from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack

print("\nTraining improved priority model...")

# Encode actual categories for training
category_encoder = OneHotEncoder(handle_unknown="ignore")

train_category_encoded = category_encoder.fit_transform(
    y_train_cat.to_frame()
)

# Predict categories for test records
# Do not use actual test categories as model inputs
test_predicted_categories = category_model.predict(
    X_test_cat_tfidf
)

test_category_encoded = category_encoder.transform(
    pd.Series(
        test_predicted_categories,
        name="Issue_Category"
    ).to_frame()
)

# Combine text features and category features
X_train_combined = hstack([
    X_train_pri_tfidf,
    train_category_encoded
])

X_test_combined = hstack([
    X_test_pri_tfidf,
    test_category_encoded
])

# Train experimental priority model
priority_model_with_category = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

priority_model_with_category.fit(
    X_train_combined,
    y_train_pri
)

# Predict priority
improved_predictions = priority_model_with_category.predict(
    X_test_combined
)

# Evaluate
improved_accuracy = accuracy_score(
    y_test_pri,
    improved_predictions
)

print("\nPRIORITY MODEL WITH CATEGORY RESULTS")

print("Accuracy:", improved_accuracy)

print("\nClassification Report:")

print(
    classification_report(
        y_test_pri,
        improved_predictions,
        zero_division=0
    )
)

# Save experimental model and encoder
joblib.dump(
    priority_model_with_category,
    "models/priority_model_with_category.pkl"
)

joblib.dump(
    category_encoder,
    "models/priority_category_encoder.pkl"
)

print("\nExperimental priority model saved!")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Use only Issue_Category to predict Priority_Level
X_category = df[["Issue_Category"]]
y_priority = df["Priority_Level"]

X_train, X_test, y_train, y_test = train_test_split(
    X_category,
    y_priority,
    test_size=0.2,
    random_state=42,
    stratify=y_priority
)

category_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ("model", LogisticRegression(max_iter=1000))
])

category_pipeline.fit(X_train, y_train)

category_predictions = category_pipeline.predict(X_test)

print("\nCATEGORY-ONLY PRIORITY BASELINE")
print("Accuracy:", accuracy_score(y_test, category_predictions))
print(classification_report(y_test, category_predictions))

# Rule-based priority baseline
rule_predictions = X_test["Issue_Category"].map({
    "Account": "Low",
    "Billing": "Low",
    "Fraud": "Critical",
    "General Inquiry": "Low",
    "Technical": "Medium"
})

print("\nRULE-BASED PRIORITY BASELINE")
print("Accuracy:", accuracy_score(y_test, rule_predictions))

print(classification_report(
    y_test,
    rule_predictions,
    zero_division=0
))
