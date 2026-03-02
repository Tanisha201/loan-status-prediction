# 🏦 Loan Status Prediction System

A production-ready, locally runnable machine learning web application to predict loan approvals. 

## 📂 Project Structure

- `loan.csv`: The dataset containing applicant information and loan status.
- `train_model.py`: Automates data preprocessing, trains multiple models, evaluates them, and saves the best performing model.
- `app.py`: A Streamlit web application providing a user-friendly interface for predictions.
- `model.pkl`: The saved machine learning model (generated after running `train_model.py`).
- `requirements.txt`: List of dependencies required to run the project.

## 🚀 Setup Instructions

1. **Install Dependencies**
   Ensure you have Python installed. Then, run the following command to install the required packages:
   ```sh
   pip install -r requirements.txt
   ```

2. **Train the Model**
   Run the training script to preprocess the data, evaluate models, and save the best one as `model.pkl`.
   ```sh
   python train_model.py
   ```

3. **Run the Web Application**
   Launch the Streamlit app to make predictions through a clean UI.
   ```sh
   python -m streamlit run app.py
   ```

## ✨ Features
- Fully functional offline on localhost
- Clean, centered, and responsive Streamlit UI
- Handles missing data automatically via an `sklearn` ColumnTransformer pipeline
- Displays model accuracy and feature importance dynamically in the application
