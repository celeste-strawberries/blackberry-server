from __future__ import annotations

import pickle
import sys
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FEATURES = [
    "time_band",
    "day_name",
    "season",
    "light_label",
    "weather_label",
    "surface_label",
    "area_label",
    "severity_label",
]
KEY_COLUMNS = [
    "collision_index",
    "time_key",
    "location_key",
    "conditions_key",
    "severity_key",
]
DAY_LABELS = {
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
    7: "Saturday",
}
SEVERITY_LABELS = {1: "Fatal", 2: "Serious", 3: "Slight"}
LIGHT_LABELS = {
    1: "Daylight",
    4: "Darkness: lights lit",
    5: "Darkness: lights unlit",
    6: "Darkness: no lighting",
    7: "Darkness: lighting unknown",
}
WEATHER_LABELS = {
    1: "Fine no high winds",
    2: "Raining no high winds",
    3: "Snowing no high winds",
    4: "Fine + high winds",
    5: "Raining + high winds",
    6: "Snowing + high winds",
    7: "Fog or mist",
    8: "Other",
}
SURFACE_LABELS = {
    1: "Dry",
    2: "Wet or damp",
    3: "Snow",
    4: "Frost or ice",
    5: "Flood over 3cm deep",
}
AREA_LABELS = {1: "Urban", 2: "Rural"}
MONTH_SEASONS = {
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
    12: "Winter",
}


def _time_band(value: Any) -> str | float:
    if pd.isna(value):
        return np.nan
    hour = int(value)
    if 7 <= hour <= 9:
        return "1. Morning Peak (07-09)"
    if 10 <= hour <= 15:
        return "2. Daytime (10-15)"
    if 16 <= hour <= 18:
        return "3. Evening Peak (16-18)"
    if 19 <= hour <= 23:
        return "4. Night Evening (19-23)"
    if 0 <= hour <= 6:
        return "5. Late Night (00-06)"
    return np.nan


def _load_artifact(model_path: Path) -> dict[str, Any]:
    if not model_path.is_file():
        raise FileNotFoundError(f"BO1 K-Modes artifact not found: {model_path}")

    with model_path.open("rb") as artifact_file:
        artifact = pickle.load(artifact_file)

    if not isinstance(artifact, dict) or artifact.get("schema_version") != 1:
        raise ValueError("Unsupported or invalid BO1 K-Modes artifact schema.")
    if artifact.get("k") != 3 or artifact.get("features") != FEATURES:
        raise ValueError("The BO1 K-Modes artifact does not match the expected K=3 feature schema.")
    if artifact.get("python_version") != f"{sys.version_info.major}.{sys.version_info.minor}":
        raise RuntimeError(
            "BO1 model Python version mismatch: "
            f"artifact={artifact.get('python_version')}, runtime={sys.version_info.major}.{sys.version_info.minor}."
        )
    runtime_kmodes = package_version("kmodes")
    if artifact.get("kmodes_version") != runtime_kmodes:
        raise RuntimeError(
            f"BO1 model kmodes version mismatch: artifact={artifact.get('kmodes_version')}, runtime={runtime_kmodes}."
        )
    runtime_sklearn = package_version("scikit-learn")
    if artifact.get("scikit_learn_version") != runtime_sklearn:
        raise RuntimeError(
            "BO1 model scikit-learn version mismatch: "
            f"artifact={artifact.get('scikit_learn_version')}, runtime={runtime_sklearn}."
        )
    if artifact.get("pandas_version") != pd.__version__ or artifact.get("numpy_version") != np.__version__:
        raise RuntimeError("BO1 model pandas/numpy versions do not match the artifact's training environment.")
    if not hasattr(artifact.get("model"), "predict"):
        raise ValueError("BO1 model artifact does not contain a fitted estimator.")
    if not isinstance(artifact.get("scenario_labels"), dict):
        raise ValueError("BO1 model artifact has no scenario-label mapping.")
    return artifact


def score_bo1_kmodes(dataset: pd.DataFrame, model_path: str | Path) -> pd.DataFrame:
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Power Query must provide the DW rows as a pandas DataFrame.")

    required_columns = {
        *KEY_COLUMNS,
        "month",
        "day_of_week",
        "hour",
        "light_conditions",
        "weather_conditions",
        "road_surface_conditions",
        "urban_or_rural_area",
        "severity_code",
    }
    missing_columns = sorted(required_columns.difference(dataset.columns))
    if missing_columns:
        raise ValueError(f"BO1 DW input is missing required columns: {', '.join(missing_columns)}")

    artifact = _load_artifact(Path(model_path))
    frame = dataset.copy()
    month = pd.to_numeric(frame["month"], errors="coerce")
    hour = pd.to_numeric(frame["hour"], errors="coerce")
    day_of_week = pd.to_numeric(frame["day_of_week"], errors="coerce")
    frame["time_band"] = hour.map(_time_band)
    frame["day_name"] = day_of_week.map(DAY_LABELS)
    frame["season"] = month.map(MONTH_SEASONS)
    frame["light_label"] = pd.to_numeric(frame["light_conditions"], errors="coerce").map(LIGHT_LABELS)
    frame["weather_label"] = pd.to_numeric(frame["weather_conditions"], errors="coerce").map(WEATHER_LABELS)
    frame["surface_label"] = pd.to_numeric(frame["road_surface_conditions"], errors="coerce").map(SURFACE_LABELS)
    frame["area_label"] = pd.to_numeric(frame["urban_or_rural_area"], errors="coerce").map(AREA_LABELS)
    frame["severity_label"] = pd.to_numeric(frame["severity_code"], errors="coerce").map(SEVERITY_LABELS)

    complete = frame.dropna(subset=FEATURES)
    if complete.empty:
        return pd.DataFrame(columns=KEY_COLUMNS + FEATURES + ["kmodes_cluster", "scenario_name"])

    predictions = np.asarray(artifact["model"].predict(complete[FEATURES]))
    if predictions.ndim != 1 or len(predictions) != len(complete):
        raise ValueError("BO1 K-Modes returned an unexpected number or shape of cluster assignments.")

    scenario_labels = {int(cluster): label for cluster, label in artifact["scenario_labels"].items()}
    cluster_ids = predictions.astype(int)
    scenario_names = pd.Series(cluster_ids, index=complete.index).map(scenario_labels)
    if scenario_names.isna().any():
        raise ValueError("BO1 K-Modes returned a cluster with no scenario label in the artifact.")

    scored = complete[KEY_COLUMNS + FEATURES].copy()
    scored["kmodes_cluster"] = cluster_ids
    scored["scenario_name"] = scenario_names
    if scored["collision_index"].duplicated().any():
        raise ValueError("BO1 K-Modes input contains duplicate collision_index values.")
    return scored.reset_index(drop=True)
