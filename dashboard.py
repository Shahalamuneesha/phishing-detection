import streamlit as st
import joblib
import pandas as pd
# Import your feature extraction logic
from feature_extraction import extract_features_from_url

# --- Configuration ---
MODEL_PATH = 'logreg_model.joblib'
st.set_page_config(
    page_title="Phishing URL Detector Dashboard",
    layout="centered",
)

# --- Load Model (Cached for performance) ---
@st.cache_resource
def load_model(path):
    """Loads the model once and caches it."""
    try:
        model = joblib.load(path)
        return model
    except FileNotFoundError:
        st.error(f"Error: Model file not found at '{path}'. Please ensure 'logreg_model.joblib' is in the current directory.")
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model(MODEL_PATH)

# --- Prediction Function ---
def explain_prediction(url, model):
    """Extracts features, predicts, and formats the result."""
    try:
        # 1. Extract features
        feats = extract_features_from_url(url)
        
        # 2. Prepare data for model (remove 'url' column)
        X = pd.DataFrame([feats]).drop(columns=['url'])
        
        # 3. Predict
        pred = model.predict(X)[0]
        
        # 4. Get probability
        prob = None
        try:
            # Probability of being Phishing (label 1)
            prob = model.predict_proba(X)[0, 1]
        except AttributeError:
            pass

        # 5. Format results
        is_phishing = pred == 1
        result = "PHISHING" if is_phishing else "LEGITIMATE"
        
        explanation = f"Confidence (Probability of Phishing): **{prob:.2f}**" if prob is not None else "No probability score available."
            
        return result, explanation, is_phishing, feats

    except Exception as e:
        st.error(f"An error occurred during feature extraction or prediction: {e}")
        return None, None, None, None

# --- Streamlit UI ---

st.title("🛡️ Phishing URL Detector Dashboard")
st.markdown("Enter a URL below to check if it's likely a phishing site.")

# Input form
url_input = st.text_input(
    "URL to check:", 
    placeholder="e.g., https://www.google.com or http://fake-login-security.com",
    key="url_input"
)

# Prediction Button
if st.button("Analyze URL", type="primary") and model is not None:
    if url_input:
        with st.spinner('Analyzing features and predicting...'):
            result, explanation, is_phishing, feats = explain_prediction(url_input, model)
            
            if result:
                st.subheader("Analysis Result")
                
                # Use a prominent colored box to display the verdict
                if is_phishing:
                    st.error(f"🚨 **{result}**")
                    st.markdown(f"This URL is classified as **Phishing**.")
                else:
                    st.success(f"✅ **{result}**")
                    st.markdown(f"This URL is classified as **Legitimate**.")
                
                st.markdown(explanation)
                
                st.divider()
                
                # Optional: Display extracted features for a dashboard feel
                with st.expander("Show Extracted Features"):
                    # Convert the features dict to a DataFrame for clean display
                    st.dataframe(pd.DataFrame([feats]).T, use_container_width=True)
                
    else:
        st.warning("Please enter a URL to analyze.")

st.markdown("---")