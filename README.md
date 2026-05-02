# 🩺 AI-Powered Disease Prediction System

A professional, high-performance medical diagnostic dashboard built with **Python**, **Scikit-Learn**, and **Streamlit**. This application processes user-reported symptoms through a trained Machine Learning model to provide preliminary health insights.

## 🚀 Key Features
* **Intelligent Diagnosis:** Powered by a **Random Forest Classifier** trained on 132 unique symptoms across 41 distinct diseases[cite: 1, 2].
* **Modern UI/UX:** A sleek healthcare dashboard with a custom dark-navy theme for professional clarity[cite: 2].
* **Three-Stage Clinical Workflow:**
    1. **Patient Registration:** Secure entry for Name, Age, and Blood Group[cite: 1, 2].
    2. **Data Verification:** A review phase to ensure patient record accuracy before analysis[cite: 1, 2].
    3. **Real-Time Diagnosis:** Interactive multi-selection of symptoms with instant AI results[cite: 1, 2].

## 🛠️ Technology Stack
* **Backend Logic:** Python
* **Machine Learning:** Scikit-Learn (Random Forest)[cite: 1, 2]
* **User Interface:** Streamlit (Custom CSS)[cite: 1, 2]
* **Data Handling:** Pandas & NumPy[cite: 1]
* **Model Persistence:** Pickle[cite: 1]

## 📂 Project Structure
* `app.py`: The main application script featuring the UI logic and dashboard design[cite: 1, 2].
* `train.py`: The training pipeline used to develop and export the ML model[cite: 1, 2].
* `dataset.csv`: The medical dataset containing symptom-disease mappings[cite: 1, 2].
* `disease_model.pkl`: The serialized machine learning model file[cite: 1, 2].
* `Disease_Prediction_System_Report.pdf`: Comprehensive project documentation and performance analysis[cite: 1].

## ⚙️ Installation & Usage
1. **Clone the project:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/Disease-Prediction-System.git](https://github.com/YOUR_USERNAME/Disease-Prediction-System.git)
