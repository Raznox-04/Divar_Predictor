
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.ml.service import artifacts_status, load_meta

router = APIRouter(tags=["main"])

@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(request: Request):
    return request.app.state.templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "title": "Divar Predictor",
        }
    )

@router.get("/health")
def health():
    st = artifacts_status()
    meta = load_meta()
    ok = st.get("model") and st.get("preprocessor")
    return {
        "status": "ok" if ok else "missing_artifacts",
        "artifacts": st,
        "meta": meta,
    }
