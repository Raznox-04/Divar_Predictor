import os
import json
import joblib
import numpy as np
import pandas as pd

from app.ml.preprocess import preprocess_dataframe

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../app
ART_DIR = os.path.join(BASE_DIR, "artificates")

STATIC_INDEX_PATH = os.path.join(BASE_DIR, "templates", "index.html")

PATHS = {
    "model": os.path.join(ART_DIR, "model_catboost.pkl"),
    "preprocessor": os.path.join(ART_DIR, "preprocessor.pkl"),
    "imputer": os.path.join(ART_DIR, "imputer.pkl"),
    "kmeans": os.path.join(ART_DIR, "kmeans.pkl"),
    "pca": os.path.join(ART_DIR, "pca.pkl"),
    "meta": os.path.join(ART_DIR, "meta.json"),
}

def ensure_artifacts_dir():
    os.makedirs(ART_DIR, exist_ok=True)

def artifacts_status():
    ensure_artifacts_dir()
    return {
        "model": os.path.exists(PATHS["model"]),
        "preprocessor": os.path.exists(PATHS["preprocessor"]),
        "imputer": os.path.exists(PATHS["imputer"]),
        "kmeans": os.path.exists(PATHS["kmeans"]),
        "pca": os.path.exists(PATHS["pca"]),
        "meta": os.path.exists(PATHS["meta"]),
    }

def load_meta():
    ensure_artifacts_dir()
    if not os.path.exists(PATHS["meta"]):
        return {}
    with open(PATHS["meta"], "r", encoding="utf-8") as f:
        return json.load(f)

class PredictorService:
    def __init__(self):
        self.reload()

    def reload(self):
        st = artifacts_status()
        if not (st["model"] and st["preprocessor"]):
            raise RuntimeError("Artifacts not ready. Train first to create files in app/artificates/")

        self.model = joblib.load(PATHS["model"])
        self.preprocessor = joblib.load(PATHS["preprocessor"])
        self.meta = load_meta()

        self.imputer = joblib.load(PATHS["imputer"]) if st["imputer"] else None
        self.kmeans = joblib.load(PATHS["kmeans"]) if st["kmeans"] else None
        self.pca = joblib.load(PATHS["pca"]) if st["pca"] else None

    def predict_price(self, df: pd.DataFrame):
        df_clean, _ = preprocess_dataframe(df)
        X = self.preprocessor.transform(df_clean)
        preds = self.model.predict(X)

        # اگر مدل روی log(Price) train شده باشد
        if self.meta.get("log_target"):
            preds = np.expm1(preds)

        return preds

    def cluster(self, df: pd.DataFrame):
        if self.imputer is None or self.kmeans is None:
            raise RuntimeError("Clustering artifacts not loaded. Train first (imputer/kmeans).")

        df_clean, _ = preprocess_dataframe(df)
        X = self.preprocessor.transform(df_clean)
        X_imp = self.imputer.transform(X)

        labels = self.kmeans.predict(X_imp)
        coords = self.pca.transform(X_imp) if self.pca is not None else None
        return labels, coords

_service = None

def get_service() -> PredictorService:
    global _service
    if _service is None:
        _service = PredictorService()
    return _service
