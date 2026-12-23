# Customer Support Ticket Classification & Priority Prediction

## 🚀 Live Demo

Try the deployed application here:

[Customer Support Ticket Classification - Live App](https://sureshambati074-customer-support-ticket-classificati-app-dqrmot.streamlit.app/)


## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify customer support tickets into issue categories and predict their priority levels.

The application helps demonstrate how machine learning can assist support teams in organizing and reviewing incoming customer tickets.

## Objectives

- Automatically classify customer support tickets.
- Predict ticket priority levels.
- Process ticket subject and description using NLP.
- Provide individual and batch predictions through a Streamlit application.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLP
- TF-IDF Vectorization
- Logistic Regression
- Joblib
- Streamlit
- Matplotlib
- Seaborn

## Dataset

The project uses a customer support ticket dataset containing 20,000 records and 12 columns.

Important features:

- Ticket Subject
- Ticket Description
- Issue Category
- Priority Level
- Resolution Time
- Customer Satisfaction Score

The dataset contains five issue categories:

- Account
- Billing
- Fraud
- General Inquiry
- Technical

Priority levels:

- Critical
- High
- Medium
- Low

## Project Workflow

1. Load the customer support dataset.
2. Perform data validation and exploratory data analysis.
3. Combine ticket subjects and descriptions.
4. Apply text preprocessing.
5. Convert text into numerical features using TF-IDF.
6. Train Logistic Regression classification models.
7. Evaluate models using accuracy, precision, recall and F1-score.
8. Save trained models using Joblib.
9. Build an interactive Streamlit application.

## Machine Learning Models

### 1. Ticket Category Classification

Predicts the issue category based on the ticket subject and description.

### 2. Ticket Priority Prediction

Predicts the priority level of a customer support ticket.

Priority prediction is experimental and has limited performance on this dataset. Predictions should be reviewed by a human support agent.

## Model Evaluation

| Model                             | Accuracy |
| --------------------------------- | -------: |
| Ticket Category Classification    |     100% |
| Text-only Priority Classification |   39.93% |
| Category-only Priority Baseline   |   46.75% |

**Note:** The category model achieved 100% accuracy on the held-out test split, but this result may reflect patterns in the generated dataset and should not be interpreted as guaranteed real-world performance. Priority prediction is comparatively weak.

## Streamlit Application Features

- Individual ticket classification.
- Ticket category prediction.
- Priority prediction.
- Model confidence display.
- Batch ticket prediction using CSV upload.
- Download predictions as CSV.

## Project Structure

```text
Customer_Support_Ticket_Classification/
│
├── dataset/
├── models/
├── notebooks/
├── data_analysis.py
├── train_models.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/USERNAME/Customer-Support-Ticket-Classification.git
```

Replace USERNAME with your GitHub username.

### 2. Navigate to the project

```bash
cd Customer-Support-Ticket-Classification
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows CMD)

```cmd
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Add the dataset

Place your `customer_support_tickets.csv` file inside the `dataset/` folder.

### 7. Train the models

```bash
python train_models.py
```

### 8. Run the Streamlit application

```bash
streamlit run app.py
```

## Future Improvements

- Improve priority prediction using better features and model evaluation.
- Explore alternative classification algorithms.
- Test on real-world customer support datasets.
- Improve text cleaning and feature engineering.
- Add human review and feedback mechanisms.

## Author

Developed as a Machine Learning and NLP project.
