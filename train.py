import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def train_disease_model(data_path):
    # 1. Load the Dataset
    try:
        df = pd.read_csv(data_path)
        print("✅ Dataset loaded successfully!")
    except FileNotFoundError:
        print("❌ Error: 'dataset.csv' not found. Please place the file in the same folder.")
        return

    # 2. Prepare Data
    # 'prognosis' is the target (Y), everything else is a symptom (X)
    X = df.drop('prognosis', axis=1)
    y = df['prognosis']

    # Split into Training (80%) and Testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Initialize and Train Model
    # We use 100 trees (n_estimators) for a good balance of speed and accuracy
    print("Training the Random Forest model... please wait.")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. Evaluate the Model
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"🎯 Model Accuracy: {accuracy * 100:.2f}%")

    # 5. Save the Model and Feature Names
    # We save the column names so the UI knows which symptoms to show the user
    model_data = {
        'model': model,
        'symptoms': list(X.columns)
    }

    with open('disease_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("💾 Model saved as 'disease_model.pkl'")

if __name__ == "__main__":
    # Make sure your CSV file is named 'dataset.csv' or change the name below
    train_disease_model('dataset.csv')