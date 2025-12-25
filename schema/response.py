# app/schema/response.py
# -*- coding: utf-8 -*-

from typing import List, Optional, Dict
from pydantic import BaseModel

class PredictItemResult(BaseModel):
    predicted_price: float

class PredictResponse(BaseModel):
    results: List[PredictItemResult]

class ClusterItemResult(BaseModel):
    cluster: int
    pc1: Optional[float] = None
    pc2: Optional[float] = None

class ClusterResponse(BaseModel):
    results: List[ClusterItemResult]

class TrainResponse(BaseModel):
    status: str
    artifacts: Dict[str, bool]
    metrics: Dict[str, float]
    message: str
