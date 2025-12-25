# app/api/visualize_router.py
import os
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(prefix="/visualize", tags=["Visualize"])

ARTIFACTS_DIR = "/home/sadra/Desktop/Divar_Predictor/app/artificates"
PLOTS_DIR = os.path.join(ARTIFACTS_DIR, "plots")


@router.get("/runs")
def list_runs():
    if not os.path.isdir(PLOTS_DIR):
        return {"runs": []}

    runs = sorted(
        [d for d in os.listdir(PLOTS_DIR)
         if os.path.isdir(os.path.join(PLOTS_DIR, d))]
    )
    return {"runs": runs}


@router.get("/runs/{run_id}/files")
def list_run_files(run_id: str):
    run_dir = os.path.join(PLOTS_DIR, run_id)

    if not os.path.isdir(run_dir):
        raise HTTPException(status_code=404, detail="Run not found")

    files = sorted([
        f for f in os.listdir(run_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    return {
        "run_id": run_id,
        "files": files
    }


@router.get("/runs/{run_id}/file/{filename}")
def get_plot_file(run_id: str, filename: str):
    file_path = os.path.join(PLOTS_DIR, run_id, filename)

    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        file_path,
        media_type="image/png",
        filename=filename
    )
