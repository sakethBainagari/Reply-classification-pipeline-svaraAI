import pandas as pd
import numpy as np
import re
import joblib
from pathlib import Path

# ML Libraries
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb

# API Libraries
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import json

# Configuration
import warnings
warnings.filterwarnings('ignore')

# Text preprocessing function
def advanced_preprocess_text(text):
    """Enhanced text preprocessing for email replies"""
    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove email-specific patterns
    text = re.sub(r'sent from my \w+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'best regards.*$', '', text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r'sincerely.*$', '', text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r'from:.*?subject:', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'on \w+.*?wrote:', '', text, flags=re.IGNORECASE)

    # Remove URLs and emails
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)

    # Remove phone numbers
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)

    # Clean special characters
    text = re.sub(r'[^a-zA-Z\s.,!?-]', '', text)

    # Remove extra whitespace
    text = ' '.join(text.split())

    return text

# Load the best model - you'll need to determine this from the notebook
# For now, let's assume DistilBERT is best (update based on your results)
best_model_name = 'DistilBERT'  # Updated to match your best performing model

# API Models
class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    label: str
    confidence: float

class BatchPredictionRequest(BaseModel):
    texts: List[str]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]

# Create FastAPI app
app = FastAPI(
    title="SvaraAI Reply Classifier",
    description="Email reply classification API for sales teams",
    version="1.0.0"
)

# Global variables for models - load on demand
loaded_model = None
loaded_vectorizer = None
loaded_label_encoder = None
loaded_classifier = None
models_loaded = False

def load_models():
    """Load the best performing model"""
    global loaded_model, loaded_vectorizer, loaded_label_encoder, loaded_classifier, models_loaded

    print(f"🔄 Attempting to load {best_model_name} model...")

    if models_loaded:
        print("✅ Models already loaded")
        return  # Already loaded

    try:
        if best_model_name in ['Logistic Regression', 'LightGBM']:
            print("📁 Loading model files...")
            loaded_model = joblib.load('best_model.pkl')
            loaded_vectorizer = joblib.load('best_vectorizer.pkl')

            if best_model_name == 'LightGBM':
                loaded_label_encoder = joblib.load('best_label_encoder.pkl')

            print(f"✅ {best_model_name} model loaded successfully")
            models_loaded = True

        elif best_model_name == 'DistilBERT':
            from transformers import pipeline
            loaded_classifier = pipeline(
                'text-classification',
                model='./best_transformer_model',
                tokenizer='./best_transformer_model'
            )
            print("✅ DistilBERT model loaded successfully")
            models_loaded = True

    except Exception as e:
        print(f"❌ Error loading models: {e}")
        import traceback
        traceback.print_exc()
        raise

def predict_single(text: str) -> tuple:
    """Make prediction on single text"""
    global loaded_model, loaded_vectorizer, loaded_label_encoder, loaded_classifier

    # Load models if not already loaded
    if loaded_model is None and loaded_classifier is None:
        load_models()

    if not text or not text.strip():
        raise ValueError("Text cannot be empty")

    if best_model_name == 'DistilBERT' and loaded_classifier:
        # For DistilBERT, you'll need the label mapping from the notebook
        result = loaded_classifier(text)
        # Map the label indices to actual class names
        label_mapping = {0: 'negative', 1: 'neutral', 2: 'positive'}  # Based on your dataset
        pred_label_idx = int(result[0]['label'].split('_')[1])  # Extract number from 'label_2'
        pred_label = label_mapping.get(pred_label_idx, result[0]['label'])
        confidence = float(result[0]['score'])

    elif loaded_model and loaded_vectorizer:
        # Preprocess text
        cleaned_text = advanced_preprocess_text(text)
        
        # Vectorize
        text_vector = loaded_vectorizer.transform([cleaned_text])
        
        # Predict
        if best_model_name == 'LightGBM':
            pred_encoded = loaded_model.predict(text_vector)[0]
            pred_label = loaded_label_encoder.inverse_transform([pred_encoded])[0]
            pred_proba = loaded_model.predict_proba(text_vector)[0]
            confidence = float(max(pred_proba))
        else:
            pred_label = loaded_model.predict(text_vector)[0]
            pred_proba = loaded_model.predict_proba(text_vector)[0]
            confidence = float(max(pred_proba))
    else:
        raise ValueError("No model available")

    return pred_label, confidence

# Load models on startup
# load_models()  # Comment out to avoid startup issues

# API Endpoints
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "SvaraAI Reply Classifier API",
        "version": "1.0.0",
        "model": best_model_name,
        "endpoints": ["/predict", "/batch_predict", "/health"]
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Load models if not already loaded
        if not models_loaded:
            load_models()

        model_status = {
            "model_name": best_model_name,
            "model_loaded": loaded_model is not None or loaded_classifier is not None,
            "vectorizer_loaded": loaded_vectorizer is not None,
        }

        return {
            "status": "healthy" if model_status["model_loaded"] else "unhealthy",
            "model_info": model_status
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "model_info": {
                "model_name": best_model_name,
                "model_loaded": False,
                "vectorizer_loaded": False,
            }
        }

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Predict sentiment for a single email reply"""
    try:
        label, confidence = predict_single(request.text)
        return PredictionResponse(label=label, confidence=confidence)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_predict", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    """Predict sentiment for multiple email replies"""
    try:
        predictions = []

        for text in request.texts:
            label, confidence = predict_single(text)
            predictions.append(PredictionResponse(label=label, confidence=confidence))

        return BatchPredictionResponse(predictions=predictions)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)