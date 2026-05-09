import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from flask_cors import CORS  # <--- NEW IMPORT
import warnings
import os

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)  # <--- NEW LINE: Initialize CORS to allow all origins (*) for local development

# --- Model Training Function ---
# NOTE: Place your 'diabetes.csv' file in the same directory as this script.
def train_model():
    """Loads data, trains a Logistic Regression model, and returns the trained model."""
    try:
        # Check if the dataset file exists
        file_path = 'diabetes.csv'
        if not os.path.exists(file_path):
            print("--- ERROR: 'diabetes.csv' not found. Please download the Pima Indians Diabetes Dataset and place it here. ---")
            return None 

        df = pd.read_csv(file_path)
        
        # Define features (X) and target (y)
        X = df[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]
        y = df['Outcome']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Initialize and train the Logistic Regression model
        model = LogisticRegression(solver='liblinear', random_state=42)
        model.fit(X_train, y_train)
        
        # Simple accuracy check for console output
        accuracy = model.score(X_test, y_test)
        print(f"\n--- Logistic Regression Model Trained Successfully ---")
        print(f"Model Accuracy on Test Set: {accuracy:.2f}\n")
        
        return model
    
    except Exception as e:
        print(f"An error occurred during model training: {e}")
        return None

# Train the model once when the application starts
model = train_model()

# --- Flask Routes ---

@app.route('/')
def home():
    """Renders the single-page HTML frontend."""
    return "Diabetes Detection API is running. Access the frontend via the index.html file."

@app.route('/predict', methods=['POST'])
def predict():
    """Receives user input via POST and returns a prediction."""
    if model is None:
        return jsonify({'error': 'Model not loaded or dataset missing. Check app.py console output.'}), 500
        
    try:
        data = request.get_json(force=True)# it is going to convert input values in python dictionary. here required keys are used just to check 
        #which inputs are compulsory in data=python dictionary.
        required_keys = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
        ]
        
        features = [float(data[key]) for key in required_keys]# here it recives those input values and store thhem in python list[feautres].
        final_features = np.array([features])# conerting feautres array in numerical array.
        
        prediction = model.predict(final_features)
        prediction_proba = model.predict_proba(final_features)
        
        result = int(prediction[0])
        confidence = prediction_proba[0][result] * 100
        
        return jsonify({
            'prediction': result,
            'confidence': f"{confidence:.2f}%"
        })
        
    except KeyError as e:
        return jsonify({'error': f'Missing data field: {e}. Please ensure all 8 fields are provided.'}), 400
    except ValueError:
        return jsonify({'error': 'Invalid data type. All inputs must be numerical.'}), 400
    except Exception as e:
        return jsonify({'error': f'An unknown error occurred: {e}'}), 500

if __name__ == "__main__":
    app.run(port=5000, debug=True)
