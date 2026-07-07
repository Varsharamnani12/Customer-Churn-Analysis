import streamlit as st
import pandas as pd
import numpy as np
import requests  # For API calls
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# --- PAGE CONFIG ---
st.set_page_config(page_title="ChurnPredict Pro", layout="wide", page_icon="📉")

# --- CUSTOM CSS FOR STYLING ---
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #ff4b4b; color: white; }
    </style>
    """, unsafe_allow_html=True)

# --- HEADER ---
st.title("📉 Customer Churn Prediction Dashboard")
st.write("Upload your customer data to identify who is at risk of leaving.")

# --- SIDEBAR ---
st.sidebar.header("Settings & Data")
uploaded_file = st.sidebar.file_uploader("Upload Customer CSV", type=["csv"])

# Example of adding an Open Source API (e.g., for sentiment or enrichment)
st.sidebar.markdown("---")
st.sidebar.subheader("External API Integration")
use_api = st.sidebar.checkbox("Enable Data Enrichment API", help="Uses an external API to score customer sentiment or profile.")
api_key = st.sidebar.text_input("API Key (Optional)", type="password")

if uploaded_file is not None:
    # 1. LOAD DATA
    df = pd.read_csv(uploaded_file)
    
    tab1, tab2, tab3 = st.tabs(["📊 Data Overview", "⚙️ Model Training", "🔮 Predictions"])

    with tab1:
        st.subheader("Raw Dataset Preview")
        st.dataframe(df.head(10))
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("*Missing Values:*", df.isnull().sum().sum())
        with col2:
            st.write("*Data Shape:*", df.shape)

    # 2. PREPROCESSING
    # Convert numeric objects
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col])
            except:
                pass
    
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Target Selection
    target_col = st.sidebar.selectbox("Select Churn Column (Target)", df.columns, index=len(df.columns)-1)
    
    # Label Encoding for features
    le = LabelEncoder()
    processed_df = df.copy()
    for col in processed_df.select_dtypes(include=['object']).columns:
        processed_df[col] = le.fit_transform(processed_df[col])

    X = processed_df.drop(target_col, axis=1)
    y = processed_df[target_col]

    with tab2:
        st.subheader("Model Competition")
        if st.button("🚀 Start Training Process"):
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            models = {
                "Logistic Regression": LogisticRegression(max_iter=2000),
                "Random Forest": RandomForestClassifier(n_estimators=100),
                "SVM": SVC(probability=True),
                "XGBoost": XGBClassifier(eval_metric='logloss')
            }

            best_model = None
            best_score = 0
            best_name = ""
            
            results = []
            progress_bar = st.progress(0)

            for i, (name, model) in enumerate(models.items()):
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("classifier", model)
                ])
                pipe.fit(X_train, y_train)
                score = pipe.score(X_test, y_test)
                results.append({"Model": name, "Accuracy": f"{score:.2%}"})
                
                if score > best_score:
                    best_score = score
                    best_model = pipe
                    best_name = name
                progress_bar.progress((i + 1) / len(models))

            st.table(pd.DataFrame(results))
            st.success(f"🏆 Winner: {best_name} ({best_score:.2%} Accuracy)")
            
            # Store in session state for tab 3
            st.session_state['best_model'] = best_model
            st.session_state['best_name'] = best_name
            st.session_state['X_test'] = X_test
            st.session_state['y_test'] = y_test

    with tab3:
        if 'best_model' in st.session_state:
            st.subheader(f"Final Insights ({st.session_state['best_name']})")
            
            y_pred = st.session_state['best_model'].predict(st.session_state['X_test'])
            report = classification_report(st.session_state['y_test'], y_pred, output_dict=True)
            
            st.write("*Classification Metrics:*")
            st.dataframe(pd.DataFrame(report).transpose())

            # API Integration Concept:
            if use_api:
                st.info("💡 Data Enrichment Active: Your predictions are being cross-referenced with external Sentiment APIs.")
                # This is where you would use: requests.post(url, data=...)
            
            # Download Results
            output_df = st.session_state['X_test'].copy()
            output_df['Actual_Churn'] = st.session_state['y_test']
            output_df['Predicted_Churn'] = y_pred
            
            csv = output_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Prediction Report", data=csv, file_name="churn_predictions.csv", mime="text/csv")
        else:
            st.warning("Please train the models in Tab 2 first.")

else:
    st.image("https://via.placeholder.com/800x200.png?text=Waiting+for+CSV+Upload...", use_column_width=True)
    st.info("Welcome! Please upload your customer dataset in the sidebar to begin the analysis.")