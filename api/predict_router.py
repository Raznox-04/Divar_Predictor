# app/api/predict_router.py
# -*- coding: utf-8 -*-

import pandas as pd
from fastapi import APIRouter, HTTPException

from app.schema.request import PredictRequest
from app.schema.response import (
    PredictResponse, PredictItemResult,
    ClusterResponse, ClusterItemResult
)

from app.ml.service import get_service

router = APIRouter(tags=["predict"])

@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        svc = get_service()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    df = pd.DataFrame([x.model_dump() for x in req.items])
    preds = svc.predict_price(df)
    return PredictResponse(results=[PredictItemResult(predicted_price=float(p)) for p in preds])

@router.post("/cluster", response_model=ClusterResponse)
def cluster(req: PredictRequest):
    try:
        svc = get_service()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    df = pd.DataFrame([x.model_dump() for x in req.items])

    try:
        labels, coords = svc.cluster(df)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    out = []
    for i, lab in enumerate(labels):
        if coords is None:
            out.append(ClusterItemResult(cluster=int(lab)))
        else:
            out.append(ClusterItemResult(cluster=int(lab), pc1=float(coords[i,0]), pc2=float(coords[i,1])))

    return ClusterResponse(results=out)
