import os
import time
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.cluster import KMeans

def project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def artifacts_dir() -> str:
    return os.path.join(project_root(), "artificates")


def get_plots_base_dir() -> str:
    return os.path.join(artifacts_dir(), "plots")


def make_run_id() -> str:
    # 20251224-225311 style
    return time.strftime("%Y%m%d-%H%M%S")


def resolve_out_dir(out_dir: str | None = None, run_id: str | None = None) -> tuple[str, str]:
    """
    Always returns an ABSOLUTE directory inside:
      /.../app/artificates/plots/<run_id>/
    """
    base = get_plots_base_dir()
    os.makedirs(base, exist_ok=True)

    if run_id is None or not str(run_id).strip():
        run_id = make_run_id()

    run_dir = os.path.join(base, run_id)

    # اگر out_dir داده شده ولی absolute نیست یا خارج از base است، نادیده بگیر
    # تا خروجی همیشه یک‌دست و قابل سرو باشد.
    if out_dir:
        out_dir = os.path.abspath(out_dir)
        base_abs = os.path.abspath(base)
        if out_dir.startswith(base_abs):
            run_dir = out_dir

    os.makedirs(run_dir, exist_ok=True)
    return run_dir, run_id


def _paths():
    art = artifacts_dir()
    return {
        "TRAIN_CLUSTERED_CSV": os.path.join(art, "train_with_clusters.csv"),
        "CATBOOST_PRED_CSV": os.path.join(art, "catboost_test_predictions.csv"),
        "MODEL_PATH": os.path.join(art, "model_catboost.pkl"),
        "PREPROCESSOR_PATH": os.path.join(art, "preprocessor.pkl"),
        "IMPUTER_PATH": os.path.join(art, "imputer.pkl"),
        "KMEANS_PATH": os.path.join(art, "kmeans.pkl"),
        "PCA_PATH": os.path.join(art, "pca.pkl"),
    }


def _check_required():
    P = _paths()
    required = [
        P["TRAIN_CLUSTERED_CSV"],
        P["CATBOOST_PRED_CSV"],
        P["PREPROCESSOR_PATH"],
        P["IMPUTER_PATH"],
        P["PCA_PATH"],
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")
    return P


# ----------------------------
# Helpers
# ----------------------------
def rmse(y_true, y_pred) -> float:
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def save_fig(fig: plt.Figure, out_dir: str, filename: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def safe_read_csv(path: str) -> pd.DataFrame:
    # اگر فایل با utf-8 مشکل داشت، یک fallback بگذار
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8-sig")


# ----------------------------
# Plots
# ----------------------------
def plot_catboost(out_dir: str) -> list[str]:
    P = _paths()
    files: list[str] = []

    dfp = safe_read_csv(P["CATBOOST_PRED_CSV"])
    y_true = dfp["y_true"].values
    y_pred = dfp["y_pred"].values
    resid = y_true - y_pred

    mae = mean_absolute_error(y_true, y_pred)
    r = rmse(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    # Pred vs True
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(y_true, y_pred)
    ax.set_title(f"CatBoost: Pred vs True | MAE={mae:,.0f} RMSE={r:,.0f} R2={r2:.3f}")
    ax.set_xlabel("True Price")
    ax.set_ylabel("Predicted Price")
    files.append(save_fig(fig, out_dir, "catboost_pred_vs_true.png"))

    # Residuals
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(y_pred, resid)
    ax.axhline(0)
    ax.set_title("CatBoost: Residuals vs Predicted")
    ax.set_xlabel("Predicted Price")
    ax.set_ylabel("Residual (True - Pred)")
    files.append(save_fig(fig, out_dir, "catboost_residuals.png"))

    # Feature importance
    try:
        if os.path.exists(P["MODEL_PATH"]) and os.path.exists(P["PREPROCESSOR_PATH"]):
            model = joblib.load(P["MODEL_PATH"])
            preprocessor = joblib.load(P["PREPROCESSOR_PATH"])

            importances = np.array(model.get_feature_importance(), dtype=float)

            # ساخت feature names
            svd_n = preprocessor.named_transformers_["text"].named_steps["svd"].n_components
            numeric_cols = [
                "Area", "Per_Price", "Rooms", "Construction",
                "FloorNum", "TotalFloors", "Elevator", "Parking", "Warehouse"
            ]
            feature_names = numeric_cols + [f"SVD_{i+1}" for i in range(svd_n)]

            n = min(len(importances), len(feature_names))
            importances = importances[:n]
            feature_names = feature_names[:n]

            top_n = min(20, n)
            idx = np.argsort(importances)[-top_n:]  # indices
            idx = idx[np.argsort(importances[idx])]  # sort within top

            fig = plt.figure()
            ax = fig.add_subplot(111)
            ax.barh([feature_names[i] for i in idx], importances[idx])
            ax.set_title("CatBoost Feature Importance (Top 20)")
            ax.set_xlabel("Importance")
            ax.set_ylabel("Feature")
            files.append(save_fig(fig, out_dir, "catboost_feature_importance_top20.png"))
    except Exception as e:
        # نگهش دار ولی نذار کل run خراب بشه
        print("Feature importance skipped:", repr(e))

    return files


def plot_clusters(out_dir: str) -> list[str]:
    P = _paths()
    files: list[str] = []

    dfc = safe_read_csv(P["TRAIN_CLUSTERED_CSV"])

    # PCA 2D clusters
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(dfc["PC1"], dfc["PC2"], c=dfc["Cluster"])
    ax.set_title("KMeans Clusters (PCA 2D)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    files.append(save_fig(fig, out_dir, "kmeans_clusters_pca2d.png"))

    # Price vs Area
    if "Area" in dfc.columns and "Price" in dfc.columns:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.scatter(dfc["Area"], dfc["Price"], c=dfc["Cluster"])
        ax.set_title("Price vs Area (colored by Cluster)")
        ax.set_xlabel("Area")
        ax.set_ylabel("Price")
        files.append(save_fig(fig, out_dir, "cluster_price_vs_area.png"))

    # Boxplot
    if "Price" in dfc.columns:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        dfc.boxplot(column="Price", by="Cluster", ax=ax)
        ax.set_title("Price distribution per Cluster")
        fig.suptitle("")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Price")
        files.append(save_fig(fig, out_dir, "cluster_price_boxplot.png"))

        # Summary CSV
        summary = dfc.groupby("Cluster").agg(
            count=("Price", "size"),
            mean_price=("Price", "mean"),
            median_price=("Price", "median"),
            mean_area=("Area", "mean"),
            mean_rooms=("Rooms", "mean"),
        ).sort_values("count", ascending=False)

        os.makedirs(out_dir, exist_ok=True)
        summary_path = os.path.join(out_dir, "cluster_summary.csv")
        summary.to_csv(summary_path, index=True, encoding="utf-8")
        files.append(summary_path)

    return files


def plot_pca_variance(out_dir: str) -> list[str]:
    P = _paths()
    files: list[str] = []

    pca = joblib.load(P["PCA_PATH"])
    vr = np.array(pca.explained_variance_ratio_, dtype=float)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(np.arange(1, len(vr) + 1), np.cumsum(vr), marker="o")
    ax.set_title("PCA: Cumulative Explained Variance")
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_ylim(0, 1.01)
    files.append(save_fig(fig, out_dir, "pca_cumulative_explained_variance.png"))

    return files


def plot_silhouette(out_dir: str, k_min=2, k_max=10, sample_size=5000) -> list[str]:
    P = _paths()
    files: list[str] = []

    preprocessor = joblib.load(P["PREPROCESSOR_PATH"])
    imputer = joblib.load(P["IMPUTER_PATH"])

    dfc = safe_read_csv(P["TRAIN_CLUSTERED_CSV"])

    if "TextAll" not in dfc.columns:
        dfc["TextAll"] = (dfc.get("Title", "").fillna("").astype(str) + " " +
                          dfc.get("Neighborhood", "").fillna("").astype(str)).str.strip()

    if len(dfc) > sample_size:
        dfc = dfc.sample(n=sample_size, random_state=42).reset_index(drop=True)

    X_base = dfc.drop(columns=[c for c in ["Price"] if c in dfc.columns], errors="ignore")
    X_feat = preprocessor.transform(X_base)

    # imputer ممکنه با sparse مشکل داشته باشه؛ اگر لازم شد dense کن
    try:
        X_imp = imputer.transform(X_feat)
    except Exception:
        X_imp = imputer.transform(X_feat.toarray())

    ks, scores = [], []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_imp)
        scores.append(float(silhouette_score(X_imp, labels)))
        ks.append(k)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(ks, scores, marker="o")
    ax.set_title(f"Silhouette Score vs K (sample_size={len(dfc)})")
    ax.set_xlabel("K")
    ax.set_ylabel("Silhouette Score")
    files.append(save_fig(fig, out_dir, "silhouette_score_vs_k.png"))

    csv_path = os.path.join(out_dir, "silhouette_scores.csv")
    pd.DataFrame({"k": ks, "silhouette": scores}).to_csv(csv_path, index=False, encoding="utf-8")
    files.append(csv_path)

    return files


# ----------------------------
# Runner
# ----------------------------
def run_all_plots(out_dir: str | None = None, run_id: str | None = None,
                  sample_size: int = 5000, k_min: int = 2, k_max: int = 10) -> dict:
    """
    Always saves plots under:
      .../app/artificates/plots/<run_id>/
    Returns:
      {"run_id": ..., "out_dir": ..., "files": [...], "errors": [...]}
    """
    _check_required()
    run_dir, run_id = resolve_out_dir(out_dir=out_dir, run_id=run_id)

    files: list[str] = []
    errors: list[str] = []

    for fn, name in [
        (lambda: plot_catboost(run_dir), "catboost"),
        (lambda: plot_clusters(run_dir), "clusters"),
        (lambda: plot_pca_variance(run_dir), "pca"),
        (lambda: plot_silhouette(run_dir, k_min=k_min, k_max=k_max, sample_size=sample_size), "silhouette"),
    ]:
        try:
            files += fn()
        except Exception as e:
            errors.append(f"{name}: {repr(e)}")

    return {"run_id": run_id, "out_dir": run_dir, "files": files, "errors": errors}


def list_runs() -> list[str]:
    base = get_plots_base_dir()
    if not os.path.isdir(base):
        return []
    return sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))], reverse=True)


def list_run_files(run_id: str) -> list[str] | None:
    base = get_plots_base_dir()
    run_dir = os.path.join(base, run_id)
    if not os.path.isdir(run_dir):
        return None
    return sorted([f for f in os.listdir(run_dir) if os.path.isfile(os.path.join(run_dir, f))])
