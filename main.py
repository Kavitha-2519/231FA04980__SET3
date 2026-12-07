
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any
import pandas as pd
import joblib
import os

app = FastAPI(
    title="Traffic Congestion Classification API",
    description="Predicts traffic congestion levels using Machine Learning",
    version="1.0.0"
)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "model",
    "traffic_model.joblib"
)

model = joblib.load(MODEL_PATH)

class TrafficInput(BaseModel):
    features: dict[str, Any]

@app.get("/")
def home():
    return {
        "message": "Traffic Congestion Classification API",
        "status": "Running"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: TrafficInput):
    try:
        input_df = pd.DataFrame([data.features])

        expected_columns = list(model.feature_names_in_)
        missing = set(expected_columns) - set(input_df.columns)

        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing features: {list(missing)}"
            )

        input_df = input_df[expected_columns]
        prediction = model.predict(input_df)[0]

        return {
            "predicted_congestion_level": str(prediction)
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
