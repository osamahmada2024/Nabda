from fastapi import Form
from pydantic import BaseModel, Field

class HeartPredictionRequest(BaseModel):
    age: int = Field(..., ge=29, le=77, description="Age in years")
    sex: int = Field(..., description="Sex (1 = male; 0 = female)")
    cp: int = Field(..., description="Chest pain type (0-3)")
    trestbps: int = Field(..., description="Resting blood pressure")
    chol: int = Field(..., description="Serum cholestoral in mg/dl")
    fbs: int = Field(..., description="Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)")
    restecg: int = Field(..., description="Resting electrocardiographic results (0-2)")
    thalach: int = Field(..., description="Maximum heart rate achieved")
    exang: int = Field(..., description="Exercise induced angina (1 = yes; 0 = no)")
    oldpeak: float = Field(..., description="ST depression induced by exercise")
    slope: int = Field(..., description="Slope of the peak exercise ST segment (0-2)")
    ca: int = Field(..., description="Number of major vessels (0-4) colored by flourosopy")
    thal: int = Field(..., description="Thal (0 = normal; 1 = fixed defect; 2 = reversable defect)")

def get_heart_prediction_form(
    age: int = Form(...),
    sex: int = Form(...),
    cp: int = Form(...),
    trestbps: int = Form(...),
    chol: int = Form(...),
    fbs: int = Form(...),
    restecg: int = Form(...),
    thalach: int = Form(...),
    exang: int = Form(...),
    oldpeak: float = Form(...),
    slope: int = Form(...),
    ca: int = Form(...),
    thal: int = Form(...)
) -> HeartPredictionRequest:
    """Dependency to extract form data and parse it into a Pydantic model."""
    return HeartPredictionRequest(
        age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
        restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak,
        slope=slope, ca=ca, thal=thal
    )
