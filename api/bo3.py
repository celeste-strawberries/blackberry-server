from __future__ import annotations

import pickle
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from django.conf import settings
from sklearn.metrics import mean_absolute_error, mean_squared_error

from models.train_artifacts import _monthly_bo3


def score_bo3_holdout(source: str = "azure") -> dict[str, Any]:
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

    monthly = _monthly_bo3(start_year=2023, source=source)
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


def forecast_bo3_sarima() -> dict[str, Any]:
    path = Path(settings.BO3_SARIMA_MODEL_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"BO3 SARIMA artifact not found: {path}")
    with path.open("rb") as artifact_file:
        artifact = pickle.load(artifact_file)
    if not isinstance(artifact, dict):
        raise ValueError("Invalid BO3 SARIMA artifact.")

    metadata = artifact.get("metadata")
    models = artifact.get("models")
    history = artifact.get("history")
    backtests = artifact.get("backtest")
    if not all(isinstance(value, dict) for value in (metadata, models, history, backtests)):
        raise ValueError("Invalid BO3 SARIMA artifact structure.")
    if metadata.get("statsmodels_version") != version("statsmodels"):
        raise ValueError("BO3 SARIMA artifact requires its training statsmodels version; retrain it.")

    horizon = metadata.get("forecast_horizon")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or not 1 <= horizon <= 36:
        raise ValueError("BO3 SARIMA artifact has an invalid forecast horizon.")
    series_metadata = metadata.get("series")
    if not isinstance(series_metadata, dict):
        raise ValueError("BO3 SARIMA artifact has no per-series metadata.")

    results: list[dict[str, Any]] = []
    performance: dict[str, dict[str, float]] = {}
    source_rows = 0
    for metric in ("KSI", "Collisions"):
        model = models.get(metric)
        values = history.get(metric)
        backtest = backtests.get(metric)
        metric_metadata = series_metadata.get(metric)
        if not callable(getattr(model, "get_forecast", None)):
            raise ValueError(f"BO3 SARIMA artifact has no fitted {metric} model.")
        if not isinstance(values, pd.Series) or not isinstance(values.index, pd.DatetimeIndex):
            raise ValueError(f"BO3 SARIMA artifact has invalid {metric} history.")
        if not isinstance(backtest, pd.Series) or not isinstance(metric_metadata, dict):
            raise ValueError(f"BO3 SARIMA artifact has invalid {metric} validation data.")
        if values.empty:
            raise ValueError(f"BO3 SARIMA artifact has empty {metric} history.")
        expected_index = pd.date_range(values.index[0], periods=len(values), freq="MS")
        if not values.index.equals(expected_index):
            raise ValueError(f"BO3 SARIMA artifact has non-contiguous {metric} history.")
        actual_values = values.to_numpy(dtype=float)
        if not np.isfinite(actual_values).all():
            raise ValueError(f"BO3 SARIMA artifact has non-finite {metric} history.")

        future_index = pd.date_range(
            values.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
        )
        future_exog = pd.DataFrame({"covid": np.zeros(horizon)}, index=future_index)
        forecast = model.get_forecast(steps=horizon, exog=future_exog)
        predicted = np.asarray(forecast.predicted_mean, dtype=float)
        intervals = np.asarray(forecast.conf_int(alpha=0.05), dtype=float)
        if (
            len(predicted) != horizon
            or intervals.shape != (horizon, 2)
            or not np.isfinite(predicted).all()
            or not np.isfinite(intervals).all()
        ):
            raise ValueError(f"BO3 SARIMA produced invalid {metric} forecast values.")

        mape = float(metric_metadata.get("mape_holdout", np.nan))
        model_label = metric_metadata.get("model")
        if not np.isfinite(mape) or not isinstance(model_label, str):
            raise ValueError(f"BO3 SARIMA artifact has invalid {metric} model metadata.")
        performance[metric] = {"mape_holdout": mape}
        source_rows += len(values)

        backtest_values = backtest.to_dict()
        for month, actual in values.items():
            backtest_value = backtest_values.get(month)
            results.append(
                {
                    "month_start": month.strftime("%Y-%m-%d"),
                    "metric": metric,
                    "actual": float(actual),
                    "forecast": None,
                    "lower_95": None,
                    "upper_95": None,
                    "is_forecast": False,
                    "model": model_label,
                    "mape_holdout": mape,
                    "backtest": (
                        float(backtest_value)
                        if backtest_value is not None and np.isfinite(backtest_value)
                        else None
                    ),
                }
            )
        for index, month in enumerate(future_index):
            results.append(
                {
                    "month_start": month.strftime("%Y-%m-%d"),
                    "metric": metric,
                    "actual": None,
                    "forecast": float(predicted[index]),
                    "lower_95": float(intervals[index, 0]),
                    "upper_95": float(intervals[index, 1]),
                    "is_forecast": True,
                    "model": model_label,
                    "mape_holdout": mape,
                    "backtest": None,
                }
            )

    results.sort(key=lambda row: (row["month_start"], row["metric"]))
    return {
        "algorithm": "Seasonal ARIMA",
        "target": "Monthly KSI and collision counts",
        "training_start_month": metadata.get("training_start_month"),
        "training_end_month": metadata.get("training_end_month"),
        "forecast_horizon": horizon,
        "source_rows": source_rows,
        "scored_rows": horizon * 2,
        "unscored_rows": 0,
        "data_status": "SARIMA history validated and forecast generated",
        "data_source": "Saved monthly history in the BO3 SARIMA artifact",
        "data_quality_checks": [
            "Both fitted series have contiguous monthly history.",
            "The artifact was trained with the runtime statsmodels version.",
        ],
        "performance": performance,
        "results": results,
    }
