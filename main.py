
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.main_router import router as main_router
from app.api.train_router import router as train_router
from app.api.predict_router import router as predict_router
from app.api.visualize_router import router as visualize_router

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="Divar Predictor API", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# templates
app.mount("/templates", StaticFiles(directory=os.path.join(BASE_DIR, "templates")), name="templates")

# templates (global)
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))
app.state.templates = templates  # ⬅️ مهم

# routers
app.include_router(main_router)
app.include_router(train_router)
app.include_router(predict_router)
app.include_router(visualize_router)
