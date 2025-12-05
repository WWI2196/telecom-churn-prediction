"""
FastAPI Application for Customer Churn Prediction
=================================================

REST API for serving churn predictions.
"""

import os
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any
import time

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
import uvicorn
import joblib
from catboost import CatBoostClassifier

# Rate limiting
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

# Security constants
MAX_BATCH_SIZE = 100  # Maximum customers per batch request
MAX_REQUEST_SIZE = 1024 * 1024  # 1MB max request size

# Create FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn probability",
    version="1.0.0",
)

# Rate limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Allowed origins for CORS (your frontend domains)
ALLOWED_ORIGINS = [
    "https://churn-prediction-frontend-wwi2196s-projects.vercel.app",
    "https://churn-prediction-frontend.vercel.app",
    "https://*.vercel.app",  # All Vercel preview deployments
    "http://localhost:3000",  # Local development
    "http://localhost:3001",
    "http://localhost:3002",
]

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


# Security headers middleware
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    return response


# Global model storage
model = None
encoders = None
scaler = None
feature_names = None


# Pydantic models for request/response
class CustomerData(BaseModel):
    """Customer data for prediction."""

    customerID: Optional[str] = Field(None, description="Customer ID")
    gender: str = Field(..., description="Gender (Male/Female)")
    SeniorCitizen: int = Field(..., description="Senior citizen (0/1)")
    Partner: str = Field(..., description="Has partner (Yes/No)")
    Dependents: str = Field(..., description="Has dependents (Yes/No)")
    tenure: float = Field(..., description="Tenure in months")
    PhoneService: str = Field(..., description="Has phone service (Yes/No)")
    MultipleLines: str = Field(
        ..., description="Has multiple lines (Yes/No/No phone service)"
    )
    InternetService: str = Field(
        ..., description="Internet service (DSL/Fiber optic/No)"
    )
    OnlineSecurity: str = Field(
        ..., description="Has online security (Yes/No/No internet service)"
    )
    OnlineBackup: str = Field(
        ..., description="Has online backup (Yes/No/No internet service)"
    )
    DeviceProtection: str = Field(
        ..., description="Has device protection (Yes/No/No internet service)"
    )
    TechSupport: str = Field(
        ..., description="Has tech support (Yes/No/No internet service)"
    )
    StreamingTV: str = Field(
        ..., description="Has streaming TV (Yes/No/No internet service)"
    )
    StreamingMovies: str = Field(
        ..., description="Has streaming movies (Yes/No/No internet service)"
    )
    Contract: str = Field(
        ..., description="Contract type (Month-to-month/One year/Two year)"
    )
    PaperlessBilling: str = Field(..., description="Paperless billing (Yes/No)")
    PaymentMethod: str = Field(..., description="Payment method")
    MonthlyCharges: float = Field(..., description="Monthly charges")
    TotalCharges: float = Field(..., description="Total charges")

    class Config:
        schema_extra = {
            "example": {
                "customerID": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        }


class PredictionResponse(BaseModel):
    """Prediction response."""

    customer_id: Optional[str]
    churn_probability: float
    churn_prediction: str
    risk_level: str
    confidence: float


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""

    customers: List[CustomerData] = Field(..., max_length=MAX_BATCH_SIZE)
    
    @field_validator('customers')
    @classmethod
    def validate_batch_size(cls, v):
        if len(v) > MAX_BATCH_SIZE:
            raise ValueError(f'Maximum {MAX_BATCH_SIZE} customers per batch request')
        if len(v) == 0:
            raise ValueError('At least one customer required')
        return v


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    predictions: List[PredictionResponse]
    total_customers: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_type: Optional[str]


def load_model():
    """Load the trained model."""
    global model, encoders, scaler, feature_names

    model_dir = project_root / "models" / "best_model"

    # Try loading different model formats
    model_path_pkl = model_dir / "best_model.pkl"
    model_path_cbm = model_dir / "best_model.cbm"

    if model_path_cbm.exists():
        model = CatBoostClassifier()
        model.load_model(str(model_path_cbm))
    elif model_path_pkl.exists():
        model = joblib.load(model_path_pkl)
    else:
        raise FileNotFoundError("No model file found")

    # Load encoders if available
    encoders_path = project_root / "data" / "processed" / "encoders.pkl"
    if encoders_path.exists():
        encoders = joblib.load(encoders_path)

    # Load scaler if available
    scaler_path = project_root / "data" / "processed" / "scaler.pkl"
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)


def preprocess_customer(customer: CustomerData) -> pd.DataFrame:
    """Preprocess customer data for prediction - matching training preprocessing."""
    # Convert to dictionary
    data = customer.dict()

    # Remove customerID for prediction
    customer_id = data.pop("customerID", None)

    # Create DataFrame
    df = pd.DataFrame([data])

    # =========================================================================
    # ENCODE BINARY COLUMNS (same as training)
    # =========================================================================
    binary_cols = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0, "Male": 1, "Female": 0})

    # =========================================================================
    # ONE-HOT ENCODE CATEGORICAL COLUMNS (must match training exactly)
    # =========================================================================
    # Define expected columns after one-hot encoding
    categorical_mappings = {
        "MultipleLines": ["No phone service", "Yes"],
        "InternetService": ["Fiber optic", "No"],
        "OnlineSecurity": ["No internet service", "Yes"],
        "OnlineBackup": ["No internet service", "Yes"],
        "DeviceProtection": ["No internet service", "Yes"],
        "TechSupport": ["No internet service", "Yes"],
        "StreamingTV": ["No internet service", "Yes"],
        "StreamingMovies": ["No internet service", "Yes"],
        "Contract": ["One year", "Two year"],
        "PaymentMethod": ["Credit card (automatic)", "Electronic check", "Mailed check"],
    }

    for col, categories in categorical_mappings.items():
        for cat in categories:
            col_name = f"{col}_{cat}"
            df[col_name] = (df[col] == cat).astype(int)
    
    # Drop original categorical columns
    df = df.drop(columns=list(categorical_mappings.keys()))

    # =========================================================================
    # CREATE DERIVED FEATURES (same as FeatureEngineer)
    # =========================================================================
    # avg_monthly_charges
    df["avg_monthly_charges"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"]
    )

    # tenure_to_charge_ratio
    df["tenure_to_charge_ratio"] = np.where(
        df["MonthlyCharges"] > 0,
        df["tenure"] / df["MonthlyCharges"],
        0
    )

    # total_to_monthly_ratio
    df["total_to_monthly_ratio"] = np.where(
        df["MonthlyCharges"] > 0,
        df["TotalCharges"] / df["MonthlyCharges"],
        0
    )

    # is_high_value (customers with high monthly charges)
    df["is_high_value"] = (df["MonthlyCharges"] > 70).astype(int)

    # Tenure groups (matching training exactly)
    def get_tenure_group(tenure):
        if tenure <= 12:
            return "0-1yr"
        elif tenure <= 24:
            return "1-2yr"
        elif tenure <= 48:
            return "2-4yr"
        elif tenure <= 72:
            return "4-6yr"
        else:
            return "6+yr"

    tenure_group = get_tenure_group(df["tenure"].iloc[0])
    for grp in ["0-1yr", "1-2yr", "2-4yr", "4-6yr", "6+yr"]:
        df[f"tenure_group_{grp}"] = 1 if tenure_group == grp else 0

    # contract_tenure_interaction
    contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    # Since we already dropped Contract, we need to recreate the value
    contract_value = 0  # Default: Month-to-month
    if df.get("Contract_One year", pd.Series([0])).iloc[0] == 1:
        contract_value = 1
    elif df.get("Contract_Two year", pd.Series([0])).iloc[0] == 1:
        contract_value = 2
    df["contract_tenure_interaction"] = contract_value * df["tenure"]

    # =========================================================================
    # ENSURE CORRECT COLUMN ORDER (must match training features)
    # =========================================================================
    expected_features = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "PaperlessBilling", "MonthlyCharges", "TotalCharges",
        "MultipleLines_No phone service", "MultipleLines_Yes",
        "InternetService_Fiber optic", "InternetService_No",
        "OnlineSecurity_No internet service", "OnlineSecurity_Yes",
        "OnlineBackup_No internet service", "OnlineBackup_Yes",
        "DeviceProtection_No internet service", "DeviceProtection_Yes",
        "TechSupport_No internet service", "TechSupport_Yes",
        "StreamingTV_No internet service", "StreamingTV_Yes",
        "StreamingMovies_No internet service", "StreamingMovies_Yes",
        "Contract_One year", "Contract_Two year",
        "PaymentMethod_Credit card (automatic)", "PaymentMethod_Electronic check", "PaymentMethod_Mailed check",
        "avg_monthly_charges", "tenure_to_charge_ratio", "total_to_monthly_ratio",
        "is_high_value",
        "tenure_group_0-1yr", "tenure_group_1-2yr", "tenure_group_2-4yr", "tenure_group_4-6yr", "tenure_group_6+yr",
        "contract_tenure_interaction"
    ]

    # Add missing columns with 0
    for col in expected_features:
        if col not in df.columns:
            df[col] = 0

    # Select only expected features in correct order
    df = df[expected_features]

    return df, customer_id


def get_risk_level(probability: float) -> str:
    """Determine risk level based on probability."""
    if probability >= 0.7:
        return "High"
    elif probability >= 0.4:
        return "Medium"
    else:
        return "Low"


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    try:
        load_model()
        print("Model loaded successfully")
    except Exception as e:
        print(f"Warning: Could not load model: {e}")


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        model_type=type(model).__name__ if model else None,
    )


@app.post("/predict", response_model=PredictionResponse)
@limiter.limit("30/minute")
async def predict(request: Request, customer: CustomerData):
    """
    Predict churn probability for a single customer.
    
    Rate limit: 30 requests per minute per IP address.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Preprocess
        df, customer_id = preprocess_customer(customer)

        # Get prediction
        proba = model.predict_proba(df)[0, 1]
        prediction = "Yes" if proba >= 0.5 else "No"

        return PredictionResponse(
            customer_id=customer_id,
            churn_probability=round(float(proba), 4),
            churn_prediction=prediction,
            risk_level=get_risk_level(proba),
            confidence=round(abs(proba - 0.5) * 2, 4),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
@limiter.limit("10/minute")
async def predict_batch(request: Request, batch_request: BatchPredictionRequest):
    """
    Predict churn probability for multiple customers.
    
    Rate limit: 10 requests per minute per IP address.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        predictions = []
        risk_counts = {"High": 0, "Medium": 0, "Low": 0}

        for customer in batch_request.customers:
            df, customer_id = preprocess_customer(customer)
            proba = model.predict_proba(df)[0, 1]
            prediction = "Yes" if proba >= 0.5 else "No"
            risk_level = get_risk_level(proba)
            risk_counts[risk_level] += 1

            predictions.append(
                PredictionResponse(
                    customer_id=customer_id,
                    churn_probability=round(float(proba), 4),
                    churn_prediction=prediction,
                    risk_level=risk_level,
                    confidence=round(abs(proba - 0.5) * 2, 4),
                )
            )

        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            high_risk_count=risk_counts["High"],
            medium_risk_count=risk_counts["Medium"],
            low_risk_count=risk_counts["Low"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info")
async def model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "model_type": type(model).__name__,
        "feature_count": getattr(model, "n_features_in_", None),
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
