from flask import Blueprint, jsonify, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np
import os

heart_disease_bp = Blueprint('heart_disease', __name__)

def run_heart_disease_prediction():
    """
    Run the heart disease prediction model and return results
    """
    try:
        # Get the path to the dataset relative to the Flask app
        dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                   'heart_disease_dataset', 'processed.cleveland.data')
        
        # Load the dataset
        column_names = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach',
            'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
        ]
        data = pd.read_csv(dataset_path, names=column_names)

        # Replace '?' with NaN for missing values
        data = data.replace('?', np.nan)

        # Convert relevant columns to numeric
        data['ca'] = pd.to_numeric(data['ca'])
        data['thal'] = pd.to_numeric(data['thal'])

        # Impute missing values with the most frequent value (mode) for each column
        imputer = SimpleImputer(strategy='most_frequent')
        data_imputed = pd.DataFrame(imputer.fit_transform(data), columns=data.columns)

        # Convert all columns to numeric after imputation
        for col in data_imputed.columns:
            data_imputed[col] = pd.to_numeric(data_imputed[col])

        # Define features (X) and target (y)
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

        # Prepare results
        results = {
            'status': 'success',
            'dataset_info': {
                'total_samples': len(data),
                'features': len(X.columns),
                'training_samples': len(X_train),
                'testing_samples': len(X_test)
            },
            'model_performance': {
                'accuracy': round(accuracy, 4),
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'f1_score': round(f1, 4),
                'roc_auc': round(roc_auc, 4)
            },
            'feature_names': X.columns.tolist(),
            'model_type': 'Logistic Regression'
        }
        
        return results
        
    except Exception as e:
        return {
            'status': 'error',
            'message': str(e)
        }

@heart_disease_bp.route('/predict', methods=['POST'])
def predict_heart_disease():
    """
    Run the heart disease prediction model
    """
    results = run_heart_disease_prediction()
    return jsonify(results)

@heart_disease_bp.route('/info', methods=['GET'])
def get_model_info():
    """
    Get information about the heart disease prediction model
    """
    info = {
        'model_name': 'ML-Driven Framework for Early Detection of Heart Abnormalities',
        'dataset': 'UCI Heart Disease Dataset (Cleveland)',
        'algorithm': 'Logistic Regression',
        'features': [
            'age', 'sex', 'cp (chest pain type)', 'trestbps (resting blood pressure)',
            'chol (cholesterol)', 'fbs (fasting blood sugar)', 'restecg (resting ECG)',
            'thalach (max heart rate)', 'exang (exercise induced angina)',
            'oldpeak (ST depression)', 'slope (ST segment slope)', 
            'ca (number of major vessels)', 'thal (thalassemia)'
        ],
        'target': 'Heart disease presence (0: no disease, 1: disease present)',
        'description': 'This model predicts the presence of heart disease based on various health parameters.'
    }
    return jsonify(info)

