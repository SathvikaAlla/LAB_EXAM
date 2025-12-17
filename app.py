# app.py
import os
import json
import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


MODEL_DIR = os.environ.get("MODEL_DIR", "./model/INPUT_model_path")         
FEATURE_COLUMNS_PATH = os.path.join("train_artifacts", "feature_columns.json")
LABEL_CLASSES_PATH = os.path.join("train_artifacts", "label_classes.json")

class PersonaInput(BaseModel):
    character_name: Optional[str] = None
    primary_role: Optional[str] = None
    region: Optional[str] = None
    status: Optional[str] = None
    alignment: Optional[str] = None
    species: Optional[str] = None
    honour_1to5: Optional[str] = None
    ruthlessness_1to5: Optional[int] = None
    intelligence_1to5: Optional[int] = None
    combat_skill_1to5: Optional[int] = None
    diplomacy_1to5: Optional[int] = None
    leadership_1to5: Optional[int] = None
    trait_loyal: Optional[bool] = None
    trait_scheming: Optional[bool] = None


app = FastAPI(title="GOT House Classifier")

with open(FEATURE_COLUMNS_PATH, "r", encoding="utf-8") as f:
    feature_columns = json.load(f)["columns"]

with open(LABEL_CLASSES_PATH, "r", encoding="utf-8") as f:
    label_classes = json.load(f)["classes"]

def load_model():
    """Load the MLflow model from Azure ML"""
    global model
    try:
        model_path = "./model/INPUT_model_path"
        model = mlflow.sklearn.load_model(model_path)
        logger.info(f"Model loaded successfully from {model_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        return False


def build_feature_df(payload: PersonaInput) -> pd.DataFrame:
    # Convert to DataFrame
    df = pd.DataFrame([payload.dict()])
    df_enc = pd.get_dummies(df, dummy_na=True)
    df_enc = df_enc.reindex(columns=feature_columns, fill_value=0)
    return df_enc

@app.on_event("startup")
async def startup_event():
    """Load model when API starts"""
    logger.info("Starting up API...")   
    success = load_model()
    if not success:
        logger.warning("Model not loaded. API running in degraded mode.")

@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "GOT House Classifying API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "docs": "/docs"
        }
    }

@app.post("/predict")
def predict_house(persona: PersonaInput) -> Dict:
    X = build_feature_df(persona)
    y_pred = model.predict(X)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        proba_dict = {label_classes[i]: float(p) for i, p in enumerate(proba)}
    else:
        proba_dict = {}

    return {
        "house": str(y_pred[0]),
        "probabilities": proba_dict
    }
