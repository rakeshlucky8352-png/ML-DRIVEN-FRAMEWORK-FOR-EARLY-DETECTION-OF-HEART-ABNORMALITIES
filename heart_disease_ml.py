
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np

# Load the dataset
# The dataset has no header, so we'll provide column names based on the UCI documentation (14 attributes)
# The 'num' attribute (diagnosis) is the target variable
column_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach',
    'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]
data = pd.read_csv('heart_disease_dataset/processed.cleveland.data', names=column_names)

# Replace '?' with NaN for missing values
data = data.replace('?', np.nan)

# Convert relevant columns to numeric
# 'ca' and 'thal' are object type due to '?' values, convert after imputation
data['ca'] = pd.to_numeric(data['ca'])
data['thal'] = pd.to_numeric(data['thal'])

# Impute missing values with the most frequent value (mode) for each column
imputer = SimpleImputer(strategy='most_frequent')
data_imputed = pd.DataFrame(imputer.fit_transform(data), columns=data.columns)

# Convert all columns to numeric after imputation
for col in data_imputed.columns:
    data_imputed[col] = pd.to_numeric(data_imputed[col])

# Define features (X) and target (y)
# The 'target' column has values 0, 1, 2, 3, 4. We'll convert it to a binary classification problem:
# 0 for no heart disease, 1 for heart disease (values 1, 2, 3, 4)
y = data_imputed['target'].apply(lambda x: 1 if x > 0 else 0)
X = data_imputed.drop('target', axis=1)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train a Logistic Regression model
model = LogisticRegression(random_state=42, solver='liblinear')
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"ROC AUC: {roc_auc:.4f}")

# Save evaluation metrics to a file
with open('model_evaluation.txt', 'w') as f:
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1-score: {f1:.4f}\n")
    f.write(f"ROC AUC: {roc_auc:.4f}\n")

print("Model evaluation metrics saved to model_evaluation.txt")


