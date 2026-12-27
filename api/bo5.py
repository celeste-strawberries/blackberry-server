from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from django.conf import settings
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from api.warehouse import read_warehouse
from models.train_artifacts import (
    BO5_CODE_COLUMNS,
    BO5_FLAG_COLUMNS,
    BO5_NOMINAL_COLUMNS,
    BO5_NUMERIC_COLUMNS,
    BO5_SQL,
)


USUAL_LOAD_SQL = """
WITH daily_load AS (
    SELECT l.police_force, d.full_date, COUNT_BIG(*) AS row_count
    FROM dbo.Fact_Collision AS f
    INNER JOIN dbo.Dim_Time AS t ON f.time_key = t.time_key
    INNER JOIN dbo.Dim_Date AS d ON t.date_key = d.date_key
    INNER JOIN dbo.Dim_Location AS l ON f.location_key = l.location_key
    WHERE d.year BETWEEN 2020 AND 2023
      AND f.police_attended IS NOT NULL
    GROUP BY l.police_force, d.full_date
)
SELECT
    police_force,
    SUM(CAST(row_count AS FLOAT) * CAST(row_count AS FLOAT))
        / SUM(CAST(row_count AS FLOAT)) AS usual_load
FROM daily_load
GROUP BY police_force
"""


HOLDOUT_SQL = f"""
SELECT *
FROM (
    SELECT source_rows.*,
        COUNT_BIG(*) OVER (PARTITION BY source_rows.police_force, source_rows.[date]) AS force_daily_load
    FROM (
        {BO5_SQL.replace("d.year BETWEEN 2020 AND 2024", "d.year = 2024").strip()}
    ) AS source_rows
) AS holdout_rows
ORDER BY collision_index
OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
"""


def _features_for_page(data: pd.DataFrame, usual_load: dict[Any, float], preprocessing: dict[str, Any]) -> pd.DataFrame:
    from sklearn.preprocessing import OrdinalEncoder

    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["hour"] = pd.to_numeric(frame["hour"], errors="coerce")
    frame["day"] = frame["date"].dt.dayofweek
    frame["month"] = frame["date"].dt.month
    frame["is_weekend"] = (frame["day"] >= 5).astype("int8")
    frame["is_night"] = ((frame["hour"] >= 22) | (frame["hour"] < 6)).astype("int8")
    frame["is_rush_hour"] = (
        (frame["day"] < 5) & frame["hour"].isin([7, 8, 9, 16, 17, 18])
    ).astype("int8")
    frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"] / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"] / 24)
    frame["month_sin"] = np.sin(2 * np.pi * frame["month"] / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame["month"] / 12)
    frame["casualties_per_vehicle"] = (
        frame["number_of_casualties"] / frame["number_of_vehicles"].replace(0, np.nan)
    )
    frame["high_speed_road"] = (pd.to_numeric(frame["speed_limit"], errors="coerce") >= 60).astype("int8")
    frame["load_vs_usual"] = frame["force_daily_load"] / frame["police_force"].map(usual_load)

    frame["junction_detail"] = frame["junction_detail"].astype("string")
    frame["junction_control"] = frame["junction_control"].astype("string")
    no_junction = (frame["junction_detail"] == "0") & (frame["junction_control"] == "-1")
    frame.loc[no_junction, "junction_control"] = "0"
    for column in BO5_CODE_COLUMNS + ["speed_limit"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.loc[frame[column] == -1, column] = np.nan
    for column in ["road_type", "junction_control", "weather_conditions", "road_surface_conditions"]:
        frame.loc[frame[column] == 9, column] = np.nan
    for column in ["junction_detail", "pedestrian_crossing", "carriageway_hazards"]:
        frame.loc[frame[column] == 99, column] = np.nan

    for column, value in preprocessing["numeric_medians"].items():
        frame[column] = frame[column].fillna(value)
    for column, value in preprocessing["category_modes"].items():
        frame[column] = frame[column].fillna(value)
    for column, cap in preprocessing["count_caps"].items():
        frame[column] = frame[column].clip(upper=cap)

    severity_encoder = preprocessing["severity_encoder"]
    frame["collision_severity"] = severity_encoder.transform(frame[["collision_severity"]].astype(str))
    for column in BO5_NOMINAL_COLUMNS:
        frame[column] = frame[column].round().astype(int).astype(str)

    encoder = preprocessing["onehot_encoder"]
    categorical = pd.DataFrame(
        encoder.transform(frame[BO5_NOMINAL_COLUMNS]),
        columns=encoder.get_feature_names_out(BO5_NOMINAL_COLUMNS),
        index=frame.index,
    )
    numeric = pd.DataFrame(
        preprocessing["numeric_scaler"].transform(frame[BO5_NUMERIC_COLUMNS]),
        columns=BO5_NUMERIC_COLUMNS,
        index=frame.index,
    )
    features = pd.concat(
        [frame[["collision_severity"]], numeric, categorical, frame[BO5_FLAG_COLUMNS]],
        axis=1,
    )
    return features[preprocessing["selected_features"]]


def score_bo5_holdout_page(
    page: int, page_size: int, summary_only: bool = False, source: str = "azure"
) -> dict[str, Any]:
    path = Path(settings.BO5_MODEL_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"BO5 XGBoost artifact not found: {path}")
    with path.open("rb") as artifact_file:
        artifact = pickle.load(artifact_file)
    if (
        not isinstance(artifact, dict)
        or not callable(getattr(artifact.get("model"), "predict_proba", None))
        or not isinstance(artifact.get("preprocessing"), dict)
        or not isinstance(artifact.get("metadata"), dict)
    ):
        raise ValueError("Invalid BO5 XGBoost artifact.")

    usual_rows = read_warehouse(USUAL_LOAD_SQL, source=source)
    usual_load = dict(zip(usual_rows["police_force"], usual_rows["usual_load"].astype(float)))
    rows = read_warehouse(
        HOLDOUT_SQL, ((page - 1) * page_size, page_size + 1), source=source
    )
    has_more = len(rows) > page_size
    rows = rows.iloc[:page_size].copy()
    if rows.empty:
        return {
            "algorithm": "Tuned XGBoost attendance classifier",
            "holdout_year": 2024,
            "page": page,
            "page_size": page_size,
            "source_rows": 0,
            "scored_rows": 0,
            "next_page": None,
            "performance": {},
            "results": [],
        }

    features = _features_for_page(rows, usual_load, artifact["preprocessing"])
    probability = artifact["model"].predict_proba(features)[:, 1]
    predicted = (probability >= 0.5).astype(int)
    actual = (~rows["police_attended"].astype(bool)).astype(int).to_numpy()
    classes = np.unique(actual)
    metrics = {
        "rows_in_page": len(rows),
        "actual_not_attended_rate": float(actual.mean()),
        "predicted_not_attended_rate": float(predicted.mean()),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_not_attended": float(precision_score(actual, predicted, zero_division=0)),
        "recall_not_attended": float(recall_score(actual, predicted, zero_division=0)),
        "f1_not_attended": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probability)) if len(classes) == 2 else None,
        "roc_auc_note": None if len(classes) == 2 else "AUC requires both outcome classes on this page.",
        "notebook_balanced_holdout_auc": artifact["metadata"]["metrics"]["holdout_auc"],
    }
    results = rows[["collision_index", "collision_year", "police_force", "police_attended"]].copy()
    results["actual_not_attended"] = actual
    results["predicted_not_attended"] = predicted
    results["probability_not_attended"] = probability
    if summary_only:
        results["correct_count"] = (actual == predicted).astype(int)
        results["true_positive_count"] = ((actual == 1) & (predicted == 1)).astype(int)
        summary = (
            results.groupby("police_force", as_index=False, dropna=False)
            .agg(
                actual_not_attended=("actual_not_attended", "sum"),
                predicted_not_attended=("predicted_not_attended", "sum"),
                holdout_count=("actual_not_attended", "size"),
                correct_count=("correct_count", "sum"),
                true_positive_count=("true_positive_count", "sum"),
            )
        )
        page_results = summary.to_dict(orient="records")
    else:
        page_results = results.to_dict(orient="records")
    return {
        "algorithm": "Tuned XGBoost attendance classifier",
        "holdout_year": 2024,
        "page": page,
        "page_size": page_size,
        "source_rows": len(rows),
        "scored_rows": len(rows),
        "next_page": page + 1 if has_more else None,
        "performance": metrics,
        "results": page_results,
    }
