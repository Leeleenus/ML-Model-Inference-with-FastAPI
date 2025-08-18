# streamlit_app.py
import streamlit as st
import requests
import json

# FastAPI endpoint (update this when you deploy your API)
FASTAPI_URL = "http://localhost:8000"  # Change to your deployed URL

st.title("Iris Flower Classification")
st.write("Interact with the ML model through FastAPI")

# Input form
with st.form("prediction_form"):
    st.header("Enter Iris Features")
    col1, col2 = st.columns(2)
    
    with col1:
        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.1)
        sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.5)
    
    with col2:
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.4)
        petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 0.2)
    
    submitted = st.form_submit_button("Predict")

if submitted:
    # Prepare data for API request
    data = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width
    }
    
    try:
        # Make request to FastAPI
        response = requests.post(f"{FASTAPI_URL}/predict", json=data)
        
        if response.status_code == 200:
            result = response.json()
            st.success(f"Prediction: {result['species']}")
            st.metric("Confidence", f"{result['confidence']:.2%}")
            
            st.subheader("Details")
            st.json(result)
        else:
            st.error(f"Error: {response.text}")
    
    except requests.exceptions.RequestException as e:
        st.error(f"Connection error: {e}")

# Display model info
if st.button("Show Model Info"):
    try:
        response = requests.get(f"{FASTAPI_URL}/model-info")
        if response.status_code == 200:
            st.subheader("Model Information")
            st.json(response.json())
        else:
            st.error(f"Error: {response.text}")
    except requests.exceptions.RequestException as e:
        st.error(f"Connection error: {e}")