
from fastapi import APIRouter, HTTPException

from app.schema.request import TrainRequest
from app.schema.response import TrainResponse

from app.ml.trainer import train_from_csv
from app.ml.service import artifacts_status

router = APIRouter(prefix="/train", tags=["train"])

@router.post("", response_model=TrainResponse)
def train(req: TrainRequest):
    try:
        meta = train_from_csv(
            csv_path=req.csv_path,
            svd_components=req.svd_components,
            kmeans_k=req.kmeans_k,
            iterations=req.iterations,
            learning_rate=req.learning_rate,
            depth=req.depth,
            log_target=req.log_target,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Train failed: {e}")

    return TrainResponse(
        status="trained",
        artifacts=artifacts_status(),
        metrics=meta.get("metrics", {}),
        message="Training completed and artifacts saved to app/artificates/",
    )
