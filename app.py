import joblib
import pandas as pd
from typing import Literal, Optional
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# attrition_pipeline_v2.pkl = {'pipeline': fitted sklearn Pipeline, 'threshold': 0.675}
bundle = joblib.load("attrition_pipeline_v2.pkl")
model = bundle["pipeline"]
DEFAULT_THRESHOLD = bundle["threshold"]

app = FastAPI(title="Employee Attrition Risk API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmployeeData(BaseModel):
    # Field names are the exact column names used in training.
    # Ranges and categories follow the IBM HR dataset; verify with df.describe() / df[col].unique().
    Age: int = Field(..., ge=18, le=60)
    BusinessTravel: Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    Department: Literal["Sales", "Research & Development", "Human Resources"]
    DistanceFromHome: int = Field(..., ge=1, le=29)
    Education: int = Field(..., ge=1, le=5)
    EducationField: Literal["Life Sciences", "Other", "Medical", "Marketing",
                            "Technical Degree", "Human Resources"]
    EnvironmentSatisfaction: int = Field(..., ge=1, le=4)
    Gender: Literal["Male", "Female"]
    JobInvolvement: int = Field(..., ge=1, le=4)
    JobLevel: int = Field(..., ge=1, le=5)
    JobRole: Literal["Sales Executive", "Research Scientist", "Laboratory Technician",
                     "Manufacturing Director", "Healthcare Representative", "Manager",
                     "Sales Representative", "Research Director", "Human Resources"]
    JobSatisfaction: int = Field(..., ge=1, le=4)
    MaritalStatus: Literal["Single", "Married", "Divorced"]
    NumCompaniesWorked: int = Field(..., ge=0, le=9)
    OverTime: Literal["Yes", "No"]
    PercentSalaryHike: int = Field(..., ge=11, le=25)
    PerformanceRating: int = Field(..., ge=1, le=4)
    RelationshipSatisfaction: int = Field(..., ge=1, le=4)
    StockOptionLevel: int = Field(..., ge=0, le=3)
    TotalWorkingYears: int = Field(..., ge=0, le=40)
    TrainingTimesLastYear: int = Field(..., ge=0, le=6)
    WorkLifeBalance: int = Field(..., ge=1, le=4)
    YearsAtCompany: int = Field(..., ge=0, le=40)
    YearsInCurrentRole: int = Field(..., ge=0, le=18)
    YearsSinceLastPromotion: int = Field(..., ge=0, le=15)
    YearsWithCurrManager: int = Field(..., ge=0, le=17)


class PredictionResponse(BaseModel):
    attrition_risk: Literal["Yes", "No"]
    risk_score: float
    threshold_used: float
    note: str


@app.get("/ui", include_in_schema=False)
def ui():
    return FileResponse("index.html")


@app.get("/")
def greet():
    return {"message": "Employee Attrition Risk API. Open /docs to try it, /ui for the web form."}


@app.post("/predict", response_model=PredictionResponse)
def predict(
    data: EmployeeData,
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
):
    thr = DEFAULT_THRESHOLD if threshold is None else threshold
    input_row = pd.DataFrame([data.model_dump()])[list(model.feature_names_in_)]
    score = float(model.predict_proba(input_row)[0, 1])
    return PredictionResponse(
        attrition_risk="Yes" if score >= thr else "No",
        risk_score=round(score, 3),
        threshold_used=round(thr, 3),
        note="Statistical risk score, not a decision about an individual employee.",
    )