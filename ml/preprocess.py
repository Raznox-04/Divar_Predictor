import re
import numpy as np
import pandas as pd

def normalize_persian_text(s) -> str:
    if pd.isna(s):
        return ""
    s = str(s).replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"[^\w\s\u0600-\u06FF]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
def parse_floor(x):
    if pd.isna(x):
        return np.nan, np.nan
    s = str(x).strip()
    m = re.match(r"^\s*(\d+)\s*از\s*(\d+)\s*$", s)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.match(r"^\s*(\d+)\s*$", s)
    if m:
        return float(m.group(1)), np.nan
    return np.nan, np.nan

def map_yes_no(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s == "دارد": return 1
    if s == "ندارد": return 0
    return np.nan

def preprocess_dataframe(df: pd.DataFrame):
    df = df.copy()

    df["Title"] = df.get("Title", "").apply(normalize_persian_text)
    df["Neighborhood"] = df.get("Neighborhood", "").apply(normalize_persian_text)

    if "Floor" in df.columns:
        df[["FloorNum", "TotalFloors"]] = df["Floor"].apply(lambda v: pd.Series(parse_floor(v)))
    else:
        df["FloorNum"] = np.nan
        df["TotalFloors"] = np.nan

    for col in ["Elevator", "Parking", "Warehouse"]:
        df[col] = df.get(col, np.nan).apply(map_yes_no)

    numeric_cols = [
        "Area", "Construction", "Rooms", "Per_Price",
        "FloorNum", "TotalFloors", "Elevator", "Parking", "Warehouse"
    ]

    for col in numeric_cols + ["Price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["TextAll"] = (df["Title"].fillna("") + " " + df["Neighborhood"].fillna("")).str.strip()
    return df, numeric_cols
