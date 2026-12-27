import pickle
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from django.test import SimpleTestCase, override_settings

from api.mlops import build_mlops_snapshot
from models import train_artifacts


class _FakeSarimaModel:
    def get_forecast(self, steps, exog):
        predicted = pd.Series(np.arange(steps, dtype=float) + 10, index=exog.index)
        intervals = pd.DataFrame(
            {"lower": predicted - 1, "upper": predicted + 1},
            index=exog.index,
        )
        return SimpleNamespace(
            predicted_mean=predicted,
            conf_int=lambda alpha: intervals,
        )


class SarimaArtifactTests(SimpleTestCase):
    def test_sarima_artifact_readiness_checks_statsmodels_version(self):
        artifact = {
            "metadata": {
                "model_name": "BO3 SARIMA monthly forecast",
                "statsmodels_version": version("statsmodels"),
            }
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "bo3_sarima.pkl"
            with artifact_path.open("wb") as artifact_file:
                pickle.dump(artifact, artifact_file)

            with override_settings(BO3_SARIMA_MODEL_PATH=artifact_path):
                snapshot = build_mlops_snapshot(
                    3, {}, 0.0, artifact_setting="BO3_SARIMA_MODEL_PATH"
                )

        self.assertEqual(snapshot["packaging"]["file"], "bo3_sarima.pkl")
        self.assertEqual(snapshot["packaging"]["runtime_compatibility"], "Match")
        self.assertEqual(snapshot["training"]["model"], "BO3 SARIMA monthly forecast")

    def test_bo3_training_command_trains_extra_trees_and_sarima(self):
        train_extra_trees = Mock()
        with (
            patch.dict(train_artifacts.TRAINERS, {3: train_extra_trees}),
            patch.object(train_artifacts, "train_bo3_sarima") as train_sarima,
            patch.object(sys, "argv", ["train_artifacts", "--bos", "3"]),
        ):
            train_artifacts.main()

        train_extra_trees.assert_called_once_with()
        train_sarima.assert_called_once_with()

    def test_training_saves_both_fitted_series_and_validation_metadata(self):
        months = pd.date_range("2020-01-01", periods=48, freq="MS")
        monthly = pd.DataFrame(
            {
                "year": months.year,
                "month": months.month,
                "ksi": np.arange(48, dtype=float) + 20,
                "collisions": np.arange(48, dtype=float) + 100,
            }
        )

        def fitted_metric(series, horizon=12):
            return {
                "model": _FakeSarimaModel(),
                "model_label": f"test SARIMA {series.name}",
                "order": (1, 1, 0),
                "seasonal_order": (0, 1, 1, 12),
                "mape_holdout": 0.1,
                "backtest": pd.Series(
                    np.arange(horizon, dtype=float),
                    index=series.index[-horizon:],
                ),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch("models.train_artifacts.ARTIFACTS", Path(temp_dir)),
                patch("models.train_artifacts._read_sql", return_value=monthly) as read_sql,
                patch(
                    "models.train_artifacts._fit_sarima_metric",
                    side_effect=fitted_metric,
                ),
            ):
                artifact_path = train_artifacts.train_bo3_sarima()

            read_sql.assert_called_once_with(train_artifacts.BO3_SARIMA_SQL)
            with artifact_path.open("rb") as artifact_file:
                artifact = pickle.load(artifact_file)

        self.assertEqual(artifact_path.name, "bo3_sarima.pkl")
        self.assertEqual(set(artifact["models"]), {"KSI", "Collisions"})
        self.assertEqual(len(artifact["history"]["KSI"]), 48)
        self.assertEqual(artifact["metadata"]["forecast_horizon"], 12)
        self.assertEqual(artifact["metadata"]["statsmodels_version"], version("statsmodels"))
        self.assertEqual(artifact["metadata"]["series"]["KSI"]["mape_holdout"], 0.1)

    @override_settings(DEBUG=True, API_USERNAME="", API_PASSWORD="")
    def test_sarima_api_returns_history_backtest_and_future_intervals(self):
        months = pd.date_range("2024-01-01", periods=3, freq="MS")
        series = pd.Series([20.0, 21.0, 22.0], index=months)
        artifact = {
            "metadata": {
                "statsmodels_version": version("statsmodels"),
                "forecast_horizon": 12,
                "training_start_month": "2024-01-01",
                "training_end_month": "2024-03-01",
                "series": {
                    metric: {"model": f"test SARIMA {metric}", "mape_holdout": 0.12}
                    for metric in ("KSI", "Collisions")
                },
            },
            "models": {metric: _FakeSarimaModel() for metric in ("KSI", "Collisions")},
            "history": {metric: series for metric in ("KSI", "Collisions")},
            "backtest": {
                metric: pd.Series([21.5], index=months[-1:])
                for metric in ("KSI", "Collisions")
            },
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "bo3_sarima.pkl"
            with artifact_path.open("wb") as artifact_file:
                pickle.dump(artifact, artifact_file)

            with override_settings(BO3_SARIMA_MODEL_PATH=artifact_path):
                response = self.client.get("/api/v1/bo3/sarima-forecast/")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["algorithm"], "Seasonal ARIMA")
        self.assertEqual(payload["forecast_horizon"], 12)
        self.assertEqual(payload["scored_rows"], 24)
        ksi_rows = [row for row in payload["results"] if row["metric"] == "KSI"]
        self.assertEqual(len(ksi_rows), 15)
        self.assertEqual(ksi_rows[2]["backtest"], 21.5)
        self.assertTrue(ksi_rows[-1]["is_forecast"])
        self.assertIsNotNone(ksi_rows[-1]["lower_95"])
        self.assertIsNotNone(ksi_rows[-1]["upper_95"])
