"""FastAPI production wrapper for Insight-1-ERP-Analytics."""

import os
from fastapi import FastAPI
from pydantic import BaseModel
from inference import MODEL_NAME, predict

app = FastAPI(
    title="Softsasi Insight-1-ERP-Analytics API",
    description="FastAPI microservice for Insight-1-ERP-Analytics (4B) — Bilingual ERP BI & Text-to-SQL",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    prompt: str
    temperature: float = 0.1
    max_tokens: int = 512


class PredictResponse(BaseModel):
    model: str
    output: str


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "endpoint": "/v1/erp"}


@app.post("/v1/erp", response_model=PredictResponse)
@app.post("/v1/predict", response_model=PredictResponse)
def run_predict(req: PredictRequest):
    out = predict(req.prompt, temperature=req.temperature, max_tokens=req.max_tokens)
    return PredictResponse(model=MODEL_NAME, output=out)
