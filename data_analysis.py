
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/customer_support_tickets.csv")

# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

print("\nTicket Category Distribution:")
print(df["Issue_Category"].value_counts())

print("\nPriority Level Distribution:")
print(df["Priority_Level"].value_counts())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nUnique Categories:")
print(df["Issue_Category"].unique())

print("\nUnique Priority Levels:")
print(df["Priority_Level"].unique())

# Inspect 20 random ticket examples
print("\n20 Random Ticket Examples:")
print(
    df.sample(20, random_state=42)[
        ["Ticket_Subject", "Ticket_Description", "Issue_Category", "Priority_Level"]
    ].to_string(index=False)
)

# Check description length
df["Description_Length"] = df["Ticket_Description"].str.len()

print("\nDescription Length Statistics:")
print(df["Description_Length"].describe())

# Check empty descriptions
print("\nEmpty Descriptions:")
print((df["Ticket_Description"].str.strip() == "").sum())


# Create a combined text column
df["Text"] = (
    df["Ticket_Subject"].astype(str) + " " +
    df["Ticket_Description"].astype(str)
)

# Convert text to lowercase
df["Text"] = df["Text"].str.lower()

# Remove unnecessary spaces
df["Text"] = df["Text"].str.replace(r"\s+", " ", regex=True).str.strip()

# Display prepared text
print("\nPrepared Text Examples:")
print(df[["Text", "Issue_Category", "Priority_Level"]].head(10).to_string(index=False))

# Check text column
print("\nText column created successfully!")
print("Total records:", len(df["Text"]))


# Check repeated ticket descriptions
print("\nRepeated Description Analysis:")

print(
    "Unique descriptions:",
    df["Ticket_Description"].nunique()
)

print(
    "Total descriptions:",
    len(df)
)

print(
    "Repeated descriptions:",
    df["Ticket_Description"].duplicated().sum()
)

# Check whether the same description has different categories
category_counts = df.groupby(
    "Ticket_Description"
)["Issue_Category"].nunique()

print(
    "\nDescriptions associated with multiple categories:",
    (category_counts > 1).sum()
)

# Display the most repeated descriptions
print("\nTop 10 Repeated Descriptions:")
print(df["Ticket_Description"].value_counts().head(10))

# Analyse relationship between category and priority

print("\nPriority Distribution by Category:")

priority_table = pd.crosstab(
    df["Issue_Category"],
    df["Priority_Level"],
    normalize="index"
) * 100

print(priority_table.round(2))

# Average resolution time by priority
print("\nAverage Resolution Time by Priority:")

print(
    df.groupby("Priority_Level")["Resolution_Time_Hours"]
    .mean()
    .round(2)
)

# Average satisfaction by priority
print("\nAverage Satisfaction by Priority:")

print(
    df.groupby("Priority_Level")["Satisfaction_Score"]
    .mean()
    .round(2)
)
