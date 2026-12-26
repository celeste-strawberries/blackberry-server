from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from django.conf import settings
from sklearn.metrics import mean_absolute_error, mean_squared_error

from models.train_artifacts import _monthly_bo3


def score_bo3_holdout() -> dict[str, Any]:
    path = Path(settings.BO3_MODEL_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"BO3 Extra Trees artifact not found: {path}")
    with path.open("rb") as artifact_file:
        artifact = pickle.load(artifact_file)
    if (
        not isinstance(artifact, dict)
        or not callable(getattr(artifact.get("model"), "predict", None))
        or not isinstance(artifact.get("metadata"), dict)
    ):
        raise ValueError("Invalid BO3 Extra Trees artifact.")

    monthly = _monthly_bo3(start_year=2023)
    metadata = artifact.get("metadata", {})
    features = metadata.get("feature_names")
    if not isinstance(features, list) or not set(features).issubset(monthly.columns):
        raise ValueError("BO3 artifact feature schema does not match the current DW aggregates.")
    holdout_year = int(metadata.get("metrics", {}).get("holdout_year", 2024))
    holdout = monthly.loc[monthly.index.year == holdout_year]
    required_aggregates = ["collisions", "casualties", "fatal", "adj_serious"]
    if len(holdout) != 12 or holdout[required_aggregates].isna().any().any():
        raise ValueError(f"BO3 requires 12 complete DW aggregate months for the {holdout_year} holdout.")
    holdout = holdout[features + ["ksi_adjusted"]].dropna()
    if len(holdout) != 12:
        raise ValueError(f"BO3 has incomplete model features for the {holdout_year} holdout.")

    predicted = np.asarray(artifact["model"].predict(holdout[features]), dtype=float)
    actual = holdout["ksi_adjusted"].to_numpy(dtype=float)
    baseline = holdout["ksi_adjusted_roll12"].to_numpy(dtype=float)
    return {
        "algorithm": "Extra Trees delta regressor",
        "target": "Monthly adjusted KSI",
        "holdout_year": int(holdout.index.year[0]),
        "dw_years_queried": [2023, 2024],
        "source_rows": len(holdout),
        "scored_rows": len(holdout),
        "data_quality_checks": [
            f"All 12 collision and casualty aggregates are present for {holdout_year}.",
            "All 12 holdout rows contain the saved model's required features.",
        ],
        "performance": {
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "mae": float(mean_absolute_error(actual, predicted)),
            "rolling_mean_baseline_rmse": float(np.sqrt(mean_squared_error(actual, baseline))),
            "notebook_holdout_rmse": metadata.get("metrics", {}).get("holdout_rmse"),
            "notebook_cv_rmse": metadata.get("metrics", {}).get("cv_rmse"),
            "validation_note": "One-step 2024 holdout; previous-month DW features are observed, not recursively forecast.",
        },
        "results": [
            {
                "month": str(period),
                "actual_adjusted_ksi": float(actual_value),
                "predicted_adjusted_ksi": float(predicted_value),
                "rolling_mean_baseline": float(baseline_value),
            }
            for period, actual_value, predicted_value, baseline_value in zip(
                holdout.index, actual, predicted, baseline
            )
        ],
    }
