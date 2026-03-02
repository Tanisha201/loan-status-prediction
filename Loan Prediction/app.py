import streamlit as st
import pandas as pd
import joblib
import os

# Set page config
st.set_page_config(page_title="Loan Status Prediction", page_icon="🏦", layout="centered")

def load_model():
    dir_path = os.path.dirname(os.path.realpath(__file__))
    model_path = os.path.join(dir_path, "model.pkl")
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

def main():
    st.title("🏦 Loan Status Prediction System")
    st.markdown("Enter the applicant's details below to predict whether their loan will be **Approved** or **Rejected**.")
    
    # Load model
    model_data = load_model()
    
    if model_data is None:
        st.error("⚠️ Model not found. Please train the model first by running `python train_model.py`.")
        st.stop()
        
    # Extract pipeline and metadata
    if isinstance(model_data, dict):
        pipeline = model_data.get('model')
        acc = model_data.get('accuracy')
        model_name = model_data.get('model_name')
        feature_importance = model_data.get('feature_importance', None)
    else:
        # Fallback if just the model was directly saved
        pipeline = model_data
        acc = None
        model_name = "Trained Model"
        feature_importance = None
        
    # Display accuracy in the sidebar
    if acc:
        st.sidebar.success(f"🔋 **Active Model:** {model_name}\n\n🎯 **Accuracy:** {acc*100:.2f}%")
        
    if feature_importance is not None:
        with st.sidebar.expander("📊 Feature Importance"):
            st.dataframe(feature_importance.head(10))
            
    # Form for user input
    with st.form("prediction_form"):
        st.subheader("Applicant Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        
        with col2:
            applicant_income = st.number_input("Applicant Income ($)", min_value=0, value=5000)
            coapplicant_income = st.number_input("Coapplicant Income ($)", min_value=0, value=0)
            loan_amount = st.number_input("Loan Amount (Thousands $)", min_value=1, value=150)
            loan_amount_term = st.selectbox("Loan Amount Term (Days)", [12, 36, 60, 84, 120, 180, 240, 300, 360, 480], index=8)
            credit_history = st.selectbox("Credit History", [1.0, 0.0], format_func=lambda x: "Good (1.0)" if x == 1.0 else "Bad (0.0)")
            property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
            
        submit_button = st.form_submit_button("Predict Loan Status")
        
    if submit_button:
        # Create input dataframe matching training data format
        input_data = pd.DataFrame([{
            'Gender': gender,
            'Married': married,
            'Dependents': dependents,
            'Education': education,
            'Self_Employed': self_employed,
            'ApplicantIncome': applicant_income,
            'CoapplicantIncome': coapplicant_income,
            'LoanAmount': loan_amount,
            'Loan_Amount_Term': loan_amount_term,
            'Credit_History': credit_history,
            'Property_Area': property_area
        }])
        
        try:
            # Predict
            prediction = pipeline.predict(input_data)
            
            st.markdown("---")
            st.subheader("Prediction Result")
            
            # The LabelEncoder transformed 'Y' to 1 and 'N' to 0
            if prediction[0] == 1:
                st.success("🎉 **Approved!** The applicant is likely to repay the loan.")
            else:
                st.error("❌ **Rejected!** The applicant is deemed high-risk for this loan.")
                
        except Exception as e:
            st.warning(f"An error occurred during prediction: {str(e)}")

if __name__ == "__main__":
    main()
