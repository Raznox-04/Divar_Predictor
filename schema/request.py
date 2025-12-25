
from typing import Optional, List
from pydantic import BaseModel, Field

class HouseFeatures(BaseModel):
    Title: str = Field(..., examples=["آپارتمان 80 متری نوساز فول امکانات"])
    Neighborhood: str = Field(..., examples=["پونک"])
    Area: float = Field(..., gt=0, examples=[80])
    Construction: int = Field(..., examples=[1400])
    Rooms: int = Field(..., ge=0, examples=[2])
    Per_Price: Optional[float] = Field(None, examples=[110000000])
    Floor: Optional[str] = Field(None, examples=["3 از 5"])
    Elevator: Optional[str] = Field(None, examples=["دارد"])
    Parking: Optional[str] = Field(None, examples=["دارد"])
    Warehouse: Optional[str] = Field(None, examples=["دارد"])

class PredictRequest(BaseModel):
    items: List[HouseFeatures]

class TrainRequest(BaseModel):
    csv_path: Optional[str] = Field(None, description="CSV path (optional)")
    svd_components: int = Field(20, ge=2, le=500)
    kmeans_k: int = Field(3, ge=2, le=30)

    iterations: int = Field(1500, ge=100, le=50000)
    learning_rate: float = Field(0.05, gt=0.0, le=1.0)
    depth: int = Field(8, ge=2, le=16)

    log_target: bool = Field(False, description="Train on log1p(Price) and expm1 at inference")
