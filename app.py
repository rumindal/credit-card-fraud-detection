import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load the trained model and scaler
model = joblib.load('random_forest_model.joblib')
scaler = joblib.load('scaler.joblib')

# Streamlit app title and description
st.title('Fraud Detection Application')
st.write('Enter the transaction details to predict if it is fraudulent or not.')

# Create input fields for all features (30 features: Time, V1-V28, Amount)
# We'll create a dictionary to store inputs
input_data = {}

# Time and Amount are scaled, V1-V28 are already scaled (PCA transformed)

st.header('Transaction Details')

# Input for Time and Amount (will be scaled later)
input_data['Time'] = st.number_input('Time (seconds elapsed since first transaction)', value=0.0, format="%.4f")
input_data['Amount'] = st.number_input('Amount (USD)', value=0.0, format="%.4f")

st.subheader('PCA Transformed Features (V1-V28)')
for i in range(1, 29):
    input_data[f'V{i}'] = st.number_input(f'V{i}', value=0.0, format="%.6f")

# Prediction button
if st.button('Predict Transaction'):
    # Create a DataFrame from the input data
    # Ensure the order of columns matches the training data
    # The order was X = df.drop('Class', axis=1)
    # df.columns were Time, V1, V2, ..., V28, Amount
    
    # Manually create the ordered list of columns based on how X was created.
    # df.columns[0] is 'Time'
    # df.columns[1:29] are 'V1' through 'V28'
    # df.columns[29] is 'Amount'
    
    feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    input_df = pd.DataFrame([input_data])
    
    # Reorder columns to match the model's expected input
    input_df = input_df[feature_names]

    # Scale 'Time' and 'Amount' features using the loaded scaler
    # The scaler was fitted on df[['Amount', 'Time']], so it expects these two columns
    # The order of columns in the scaler's transform input needs to match how it was fitted.
    # Based on the earlier notebook, df[['Amount', 'Time']] was used, so it's Amount then Time.
    # However, for consistency with the input_df creation and feature_names, let's assume scaler expects ['Time', 'Amount']
    # We need to be careful here. Looking at the notebook, df[['Amount', 'Time']] = scaler.fit_transform(df[['Amount', 'Time']])
    # This implies the scaler handles [Amount, Time]. Let's re-verify the columns in X and the original df.
    # Original df columns: Time, V1, ..., V28, Amount, Class
    # X columns: Time, V1, ..., V28, Amount
    # When scaler was applied: df[['Amount', 'Time']] = scaler.fit_transform(df[['Amount', 'Time']])
    # This means the scaler *internally* learned on [Amount, Time] as its 0th and 1st features. 
    # So, when transforming, we should pass input_df[['Amount', 'Time']] to it.
    
    # Create a copy to avoid SettingWithCopyWarning
    scaled_input_df = input_df.copy()
    scaled_input_df[['Time', 'Amount']] = scaler.transform(input_df[['Time', 'Amount']])

    # Make prediction
    prediction = model.predict(scaled_input_df)
    prediction_proba = model.predict_proba(scaled_input_df)

    st.subheader('Prediction Result:')
    if prediction[0] == 0:
        st.success('Transaction is likely legitimate.')
        st.write(f'Fraud Probability: {prediction_proba[0][1]:.4f}')
    else:
        st.error('Transaction is likely fraudulent!')
        st.write(f'Fraud Probability: {prediction_proba[0][1]:.4f}')
