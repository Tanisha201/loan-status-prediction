import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
import joblib
import os

def main():
    print("Loading data...")
    # Get current dir
    dir_path = os.path.dirname(os.path.realpath(__file__))
    data_path = os.path.join(dir_path, 'loan.csv')
    df = pd.read_csv(data_path)
    
    # Drop Loan_ID as it's not useful for prediction
    if 'Loan_ID' in df.columns:
        df = df.drop('Loan_ID', axis=1)
        
    print("Separating features and target...")
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status']
    
    # Encode target
    le = LabelEncoder()
    y = le.fit_transform(y) # Y gets mapped to 1, N gets mapped to 0
    
    print("Preprocessing data...")
    numeric_features = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define models to test
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
    }
    
    best_model = None
    best_acc = 0
    best_name = ""
    
    print("Training and evaluating models...\n")
    for name, model in models.items():
        # Create full pipeline
        clf = Pipeline(steps=[('preprocessor', preprocessor),
                              ('classifier', model)])
        
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"--- {name} ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"Confusion Matrix:\n{cm}\n")
        
        if acc > best_acc:
            best_acc = acc
            best_model = clf
            best_name = name
            
    print(f"Selected Best Model: {best_name} with Accuracy {best_acc:.4f}")
    
    # Save the best model along with metadata for Streamlit
    model_path = os.path.join(dir_path, "model.pkl")
    model_data = {
        'model': best_model,
        'accuracy': best_acc,
        'model_name': best_name
    }
    
    if best_name == 'Random Forest':
        # Safely extract feature importance
        try:
            rf = best_model.named_steps['classifier']
            ohe = best_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
            cat_feature_names = ohe.get_feature_names_out(categorical_features)
            all_feature_names = numeric_features + list(cat_feature_names)
            importances = rf.feature_importances_
            feature_importance_df = pd.DataFrame({'Feature': all_feature_names, 'Importance': importances})
            feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)
            model_data['feature_importance'] = feature_importance_df
        except Exception as e:
            print(f"Could not extract feature importances: {e}")
    
    joblib.dump(model_data, model_path)
    print(f"Model successfully saved to {model_path}!")

if __name__ == "__main__":
    main()
