#!/usr/bin/env python
# coding: utf-8

# In[5]:


# Simple Finance Fraud ML Project
# This script demonstrates classification, regression, and clustering.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the CSV file. Keep it in the same folder as this script.
data = pd.read_csv(r"C:\Users\Ashish Malviya\OneDrive\Desktop\finance_fraud_detection\data\finance_fraud_transactions.csv")
print(data.head(10))
# These columns are transaction details used to make predictions.
# transaction_id is left out because it is only an identifier.
columns = [
    "hour",
    "amount",
    "transactions_last_24h",
    "distance_from_home_km",
    "international",
    "card_present",
    "account_age_days",
    "prior_declines",
]

# ---------------- CLASSIFICATION ----------------
# Predict the fraud label: 1 = simulated fraud, 0 = simulated normal.
X = data[columns]
y = data["fraud"]

# Keep some data aside to check the model on examples it did not train on.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Scaling makes the numeric columns easier for the model to compare.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the classification model. Balanced weights help account for fewer fraud rows.
classifier = LogisticRegression(class_weight="balanced", max_iter=1000)
classifier.fit(X_train_scaled, y_train)

# Check how the model predicts the held-out transactions.
predictions = classifier.predict(X_test_scaled)
print("CLASSIFICATION: fraud or normal")
print(classification_report(y_test, predictions, zero_division=0))
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))

# ---------------- REGRESSION ----------------
# Predict a numeric value: the transaction amount.
# Here we use the other transaction details to predict amount.
regression_features = [
    "hour",
    "transactions_last_24h",
    "distance_from_home_km",
    "international",
    "card_present",
    "account_age_days",
    "prior_declines",
]
X_amount = data[regression_features]
y_amount = data["amount"]

X_train, X_test, y_train, y_test = train_test_split(
    X_amount, y_amount, test_size=0.25, random_state=42
)

amount_scaler = StandardScaler()
X_train_scaled = amount_scaler.fit_transform(X_train)
X_test_scaled = amount_scaler.transform(X_test)

regressor = Ridge()
regressor.fit(X_train_scaled, y_train)
amount_predictions = regressor.predict(X_test_scaled)
print("\nREGRESSION: estimate transaction amount")
print("Average prediction error (MAE):", round(mean_absolute_error(y_test, amount_predictions), 2))
print("R-squared:", round(r2_score(y_test, amount_predictions), 2))

# ---------------- CLUSTERING ----------------
# Group similar transactions. This step does not use the fraud label.
cluster_scaler = StandardScaler()
transactions_scaled = cluster_scaler.fit_transform(data[columns])

cluster_model = KMeans(n_clusters=4, random_state=42, n_init=10)
data["cluster"] = cluster_model.fit_predict(transactions_scaled)
print("\nCLUSTERING: transaction groups")
print(data["cluster"].value_counts().sort_index())
print("Cluster numbers are groups, not fraud predictions.")


# In[ ]:




