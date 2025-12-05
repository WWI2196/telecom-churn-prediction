"""
Streamlit Dashboard for Customer Churn Prediction
=================================================

Interactive dashboard for churn analysis and prediction.
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import joblib
from catboost import CatBoostClassifier

# Page config
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
    <style>
    .big-font {
        font-size: 24px !important;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .high-risk {
        color: #e74c3c;
    }
    .medium-risk {
        color: #f39c12;
    }
    .low-risk {
        color: #27ae60;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Load the trained model."""
    model_dir = project_root / "models" / "best_model"

    model_path_cbm = model_dir / "best_model.cbm"
    model_path_pkl = model_dir / "best_model.pkl"

    if model_path_cbm.exists():
        model = CatBoostClassifier()
        model.load_model(str(model_path_cbm))
        return model
    elif model_path_pkl.exists():
        return joblib.load(model_path_pkl)
    else:
        return None


@st.cache_data
def load_sample_data():
    """Load sample data for visualization."""
    data_path = project_root / "data" / "processed" / "cleaned_data.csv"
    if data_path.exists():
        return pd.read_csv(data_path)
    return None


def create_gauge_chart(value, title="Churn Risk"):
    """Create a gauge chart for churn probability."""
    if value < 0.4:
        color = "green"
    elif value < 0.7:
        color = "orange"
    else:
        color = "red"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value * 100,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": title, "font": {"size": 24}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, 40], "color": "lightgreen"},
                    {"range": [40, 70], "color": "lightyellow"},
                    {"range": [70, 100], "color": "lightcoral"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 4},
                    "thickness": 0.75,
                    "value": value * 100,
                },
            },
        )
    )

    fig.update_layout(height=300)
    return fig


def preprocess_input(data: dict) -> pd.DataFrame:
    """Preprocess input data for prediction."""
    df = pd.DataFrame([data])

    # Create derived features
    df["tenure_months"] = df["tenure"]

    tenure_bins = [0, 12, 24, 36, 48, 60, float("inf")]
    tenure_labels = ["0-12", "13-24", "25-36", "37-48", "49-60", "60+"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=tenure_bins, labels=tenure_labels)

    service_cols = [
        "PhoneService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["service_count"] = sum(
        df[col].apply(lambda x: 1 if x == "Yes" else 0)
        for col in service_cols if col in df.columns
    )

    df["has_internet"] = df["InternetService"].apply(
        lambda x: 0 if x == "No" else 1
    )

    # Encode categoricals
    binary_cols = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0, "Male": 1, "Female": 0})

    categorical_cols = [
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaymentMethod", "tenure_group",
    ]

    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    return df


def main():
    """Main dashboard function."""
    st.title("📊 Customer Churn Prediction Dashboard")
    st.markdown("---")

    # Load model
    model = load_model()
    data = load_sample_data()

    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Overview", "🔮 Single Prediction", "📈 Batch Analysis", "📊 Data Insights"],
    )

    if page == "🏠 Overview":
        st.header("Overview")

        if data is not None:
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Customers", f"{len(data):,}")

            with col2:
                churn_rate = data["Churn"].mean() * 100
                st.metric("Churn Rate", f"{churn_rate:.1f}%")

            with col3:
                avg_tenure = data["tenure"].mean()
                st.metric("Avg Tenure", f"{avg_tenure:.1f} months")

            with col4:
                avg_charges = data["MonthlyCharges"].mean()
                st.metric("Avg Monthly Charges", f"${avg_charges:.2f}")

            st.markdown("---")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Churn Distribution")
                fig = px.pie(
                    data,
                    names="Churn",
                    title="Customer Churn Distribution",
                    color_discrete_sequence=["#3498db", "#e74c3c"],
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("Churn by Contract Type")
                if "Contract" in data.columns:
                    contract_churn = data.groupby("Contract")["Churn"].mean().reset_index()
                    fig = px.bar(
                        contract_churn,
                        x="Contract",
                        y="Churn",
                        title="Churn Rate by Contract Type",
                        color="Churn",
                        color_continuous_scale=["green", "red"],
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data available. Please train the model first.")

    elif page == "🔮 Single Prediction":
        st.header("Single Customer Prediction")

        if model is None:
            st.error("Model not loaded. Please train the model first.")
        else:
            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("Demographics")
                gender = st.selectbox("Gender", ["Male", "Female"])
                senior_citizen = st.selectbox("Senior Citizen", [0, 1])
                partner = st.selectbox("Partner", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["Yes", "No"])

            with col2:
                st.subheader("Services")
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox(
                    "Multiple Lines",
                    ["Yes", "No", "No phone service"],
                )
                internet_service = st.selectbox(
                    "Internet Service",
                    ["DSL", "Fiber optic", "No"],
                )
                online_security = st.selectbox(
                    "Online Security",
                    ["Yes", "No", "No internet service"],
                )
                online_backup = st.selectbox(
                    "Online Backup",
                    ["Yes", "No", "No internet service"],
                )
                device_protection = st.selectbox(
                    "Device Protection",
                    ["Yes", "No", "No internet service"],
                )
                tech_support = st.selectbox(
                    "Tech Support",
                    ["Yes", "No", "No internet service"],
                )
                streaming_tv = st.selectbox(
                    "Streaming TV",
                    ["Yes", "No", "No internet service"],
                )
                streaming_movies = st.selectbox(
                    "Streaming Movies",
                    ["Yes", "No", "No internet service"],
                )

            with col3:
                st.subheader("Account")
                tenure = st.slider("Tenure (months)", 0, 72, 12)
                contract = st.selectbox(
                    "Contract",
                    ["Month-to-month", "One year", "Two year"],
                )
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
                monthly_charges = st.slider("Monthly Charges", 0.0, 120.0, 50.0)
                total_charges = st.slider("Total Charges", 0.0, 9000.0, 500.0)

            if st.button("Predict Churn", type="primary"):
                input_data = {
                    "gender": gender,
                    "SeniorCitizen": senior_citizen,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless_billing,
                    "PaymentMethod": payment_method,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                }

                try:
                    df = preprocess_input(input_data)
                    proba = model.predict_proba(df)[0, 1]

                    st.markdown("---")
                    st.subheader("Prediction Results")

                    col1, col2 = st.columns([1, 2])

                    with col1:
                        fig = create_gauge_chart(proba, "Churn Probability")
                        st.plotly_chart(fig, use_container_width=True)

                    with col2:
                        if proba < 0.4:
                            risk_level = "Low Risk"
                            risk_color = "low-risk"
                            recommendation = "Customer appears stable. Focus on retention programs to maintain loyalty."
                        elif proba < 0.7:
                            risk_level = "Medium Risk"
                            risk_color = "medium-risk"
                            recommendation = "Customer shows some churn signals. Consider proactive engagement and special offers."
                        else:
                            risk_level = "High Risk"
                            risk_color = "high-risk"
                            recommendation = "Customer is at high risk of churning. Immediate intervention recommended."

                        st.markdown(
                            f"<h2 class='{risk_color}'>{risk_level}</h2>",
                            unsafe_allow_html=True,
                        )
                        st.write(f"**Churn Probability:** {proba:.1%}")
                        st.write(f"**Recommendation:** {recommendation}")

                except Exception as e:
                    st.error(f"Prediction error: {e}")

    elif page == "📈 Batch Analysis":
        st.header("Batch Prediction Analysis")

        st.write("Upload a CSV file with customer data for batch prediction.")

        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

        if uploaded_file is not None and model is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write(f"Uploaded {len(df)} records")
                st.dataframe(df.head())

                if st.button("Run Batch Prediction", type="primary"):
                    with st.spinner("Processing..."):
                        # Placeholder for batch prediction logic
                        st.success("Batch prediction complete!")
                        st.info("Feature to be fully implemented with the trained model.")

            except Exception as e:
                st.error(f"Error processing file: {e}")

    elif page == "📊 Data Insights":
        st.header("Data Insights")

        if data is not None:
            st.subheader("Churn Analysis by Features")

            feature = st.selectbox(
                "Select Feature",
                ["Contract", "InternetService", "PaymentMethod", "tenure"],
            )

            if feature == "tenure":
                fig = px.histogram(
                    data,
                    x="tenure",
                    color="Churn",
                    nbins=20,
                    title="Tenure Distribution by Churn Status",
                    barmode="overlay",
                    opacity=0.7,
                )
            else:
                churn_by_feature = data.groupby(feature)["Churn"].mean().reset_index()
                fig = px.bar(
                    churn_by_feature,
                    x=feature,
                    y="Churn",
                    title=f"Churn Rate by {feature}",
                    color="Churn",
                    color_continuous_scale=["green", "red"],
                )

            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Correlation Analysis")
            numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]
            if all(col in data.columns for col in numerical_cols):
                corr = data[numerical_cols].corr()
                fig = px.imshow(
                    corr,
                    text_auto=True,
                    title="Feature Correlation Matrix",
                    color_continuous_scale="RdBu_r",
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data available. Please train the model first.")


if __name__ == "__main__":
    main()
