import os
import time
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from catboost import CatBoostRegressor
import joblib

from app.ml.preprocess import preprocess_dataframe
from app.ml.features import build_preprocessor


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../app
DATA_DIR = os.path.join(BASE_DIR, "data")
ART_DIR = os.path.join(BASE_DIR, "artificates")

DEFAULT_CSV = os.path.join(DATA_DIR, "/home/sadra/Desktop/Divar_Predictor/app/data/apartments-sells.csv")
TARGET_COL = "Price"

PATHS = {
    "model": os.path.join(ART_DIR, "model_catboost.pkl"),
    "preprocessor": os.path.join(ART_DIR, "preprocessor.pkl"),
    "imputer": os.path.join(ART_DIR, "imputer.pkl"),
    "kmeans": os.path.join(ART_DIR, "kmeans.pkl"),
    "pca": os.path.join(ART_DIR, "pca.pkl"),
    "meta": os.path.join(ART_DIR, "meta.json"),
    "clustered_csv": os.path.join(ART_DIR, "train_with_clusters.csv"),
    "test_preds": os.path.join(ART_DIR, "catboost_test_predictions.csv"),
}

def _ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(ART_DIR, exist_ok=True)

def train_from_csv(
    csv_path: str | None,
    svd_components: int = 20,
    kmeans_k: int = 3,
    iterations: int = 1500,
    learning_rate: float = 0.05,
    depth: int = 8,
    log_target: bool = False,
):
    _ensure_dirs()
    if not csv_path:
        csv_path = DEFAULT_CSV
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    t0 = time.time()

    df = pd.read_csv(csv_path, encoding="utf-8")
    df, numeric_cols = preprocess_dataframe(df)
    df = df.dropna(subset=[TARGET_COL])

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].values.astype(float)

    if log_target:
        y = np.log1p(y)

    preprocessor = build_preprocessor(numeric_cols, svd_components=svd_components)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train_feat = preprocessor.fit_transform(X_train)
    X_test_feat = preprocessor.transform(X_test)

    model = CatBoostRegressor(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        loss_function="MAE",
        random_seed=42,
        verbose=200
    )
    model.fit(X_train_feat, y_train)

    pred = model.predict(X_test_feat)

    # metrics in real scale
    if log_target:
        y_test_real = np.expm1(y_test)
        pred_real = np.expm1(pred)
    else:
        y_test_real = y_test
        pred_real = pred

    mae = float(mean_absolute_error(y_test_real, pred_real))
    mse = float(mean_squared_error(y_test_real, pred_real))
    rmse = float(mse ** 0.5)
    r2 = float(r2_score(y_test_real, pred_real))

    # save test preds for plots
    pd.DataFrame({"y_true": y_test_real, "y_pred": pred_real}).to_csv(PATHS["test_preds"], index=False, encoding="utf-8")

    # clustering
    X_all_feat = preprocessor.transform(X)
    imputer = SimpleImputer(strategy="median")
    X_all_imp = imputer.fit_transform(X_all_feat)

    kmeans = KMeans(n_clusters=kmeans_k, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(X_all_imp)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_all_imp)

    df_out = df.copy()
    df_out["Cluster"] = clusters
    df_out["PC1"] = coords[:, 0]
    df_out["PC2"] = coords[:, 1]
    df_out.to_csv(PATHS["clustered_csv"], index=False, encoding="utf-8")

    # save artifacts
    joblib.dump(model, PATHS["model"])
    joblib.dump(preprocessor, PATHS["preprocessor"])
    joblib.dump(imputer, PATHS["imputer"])
    joblib.dump(kmeans, PATHS["kmeans"])
    joblib.dump(pca, PATHS["pca"])

    meta = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "csv_path": csv_path,
        "svd_components": svd_components,
        "kmeans_k": kmeans_k,
        "iterations": iterations,
        "learning_rate": learning_rate,
        "depth": depth,
        "log_target": log_target,
        "rows": int(len(df)),
        "metrics": {"mae": mae, "rmse": rmse, "r2": r2},
        "train_seconds": round(time.time() - t0, 3),
        "paths": PATHS,
    }

    with open(PATHS["meta"], "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta
