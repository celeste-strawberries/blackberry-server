import pickle
import platform
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from django.test import SimpleTestCase, override_settings
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from api.bo1 import score_bo1_page
from api.bo2 import _load_index, score_bo2_page
from api.bo3 import score_bo3_holdout
from api.bo4 import score_bo4_page
from api.bo5 import _features_for_page
from api.mlops import build_mlops_snapshot
from models.train_artifacts import (
    BO3_CASUALTY_SQL,
    BO3_COLLISION_SQL,
    BO5_CODE_COLUMNS,
    BO5_FLAG_COLUMNS,
    BO5_NOMINAL_COLUMNS,
    BO5_NUMERIC_COLUMNS,
    _monthly_bo3,
)


class _ConstantRegressor:
    def predict(self, features):
        return np.full(len(features), 11.0)


class _TestFeatureBuilder:
    def transform(self, features):
        return np.zeros((len(features), 1))


class _TestAssigner:
    def predict(self, features):
        return np.full(len(features), 2)


class ModelScoringTests(SimpleTestCase):
    @patch("api.bo1._query_rows", return_value=([("c1", 5), ("c2", 5)], ["collision_index", "time_key"]))
    @patch(
        "api.bo1.score_bo1_kmodes",
        return_value=pd.DataFrame(
            {
                "time_key": [5, 5],
                "kmodes_cluster": [1, 1],
                "scenario_name": ["Urban evening", "Urban evening"],
            }
        ),
    )
    def test_bo1_summary_page_accepts_summary_mode_and_groups_scores(
        self, _score, query_rows
    ):
        with override_settings(BO1_MODEL_PATH="unused.pkl"):
            result = score_bo1_page(1, 10, 2020, 2024, summary_only=True)

        query_rows.assert_called_once_with(1, 10, 2020, 2024, source="azure")
        self.assertEqual(
            result["results"],
            [
                {
                    "time_key": 5,
                    "kmodes_cluster": 1,
                    "scenario_name": "Urban evening",
                    "collision_count": 2,
                }
            ],
        )

    def test_bo3_short_dw_window_preserves_2024_lag_and_trend_features(self):
        rows = [
            {"year": year, "month": month}
            for year in (2023, 2024)
            for month in range(1, 13)
        ]
        collision_columns = [
            "collisions",
            "vehicles",
            "share_night",
            "share_wet_road",
            "share_ice_snow_road",
            "share_rain",
            "share_snow_weather",
            "share_fog",
            "share_high_wind",
            "share_rural",
            "share_high_speed_road",
            "share_weekend",
            "share_rush_hour",
        ]
        casualty_columns = [
            "casualties",
            "fatal",
            "serious_raw",
            "slight",
            "adj_serious",
            "adj_slight",
            "share_vru",
            "share_pedestrian",
            "share_cyclist",
            "share_motorcyclist",
            "share_child",
            "share_elderly",
            "share_male",
        ]
        collision = pd.DataFrame(
            [
                {
                    **row,
                    **{column: 100 * row["year"] + row["month"] for column in collision_columns[:2]},
                    **{column: 0.5 for column in collision_columns[2:]},
                }
                for row in rows
            ]
        )
        casualty = pd.DataFrame(
            [
                {
                    **row,
                    **{column: 1.0 for column in casualty_columns},
                    "fatal": row["month"],
                    "adj_serious": row["year"] - 2020,
                }
                for row in rows
            ]
        )
        def fake_read_sql(query, _parameters, source="azure"):
            return collision if query == BO3_COLLISION_SQL else casualty

        with patch("models.train_artifacts._read_sql", side_effect=fake_read_sql) as read_sql:
            monthly = _monthly_bo3(start_year=2023)

        read_sql.assert_any_call(BO3_COLLISION_SQL, (2023,), source="azure")
        read_sql.assert_any_call(BO3_CASUALTY_SQL, (2023,), source="azure")
        january_2024 = monthly.loc[pd.Period("2024-01", freq="M")]
        self.assertEqual(january_2024["trend"], 48)
        self.assertEqual(january_2024["ksi_adjusted_lag12"], 4.0)
        self.assertEqual(january_2024["collisions_lag1"], 202312)

    def test_bo2_assigns_nearest_core_or_noise(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "bo2.pkl"
            model = SimpleNamespace(
                components_=np.array([[0.0, 0.0], [10.0, 10.0]]),
                core_sample_indices_=np.array([0, 1]),
                labels_=np.array([4, 7]),
                eps=0.1,
            )
            artifact = {
                "model": model,
                "metadata": {
                    "n_training_points": 2,
                    "n_clusters": 2,
                    "noise_fraction": 0.25,
                },
            }
            with artifact_path.open("wb") as file:
                pickle.dump(artifact, file)
            rows = pd.DataFrame(
                {
                    "collision_index": [1, 2, 3],
                    "collision_year": [2024, 2024, 2024],
                    "severity_code": ["1", "2", "1"],
                    "location_easting_osgr": [30, 10020, 1000],
                    "location_northing_osgr": [0, 10010, 1000],
                }
            )
            _load_index.cache_clear()
            with override_settings(BO2_MODEL_PATH=artifact_path), patch(
                "api.bo2.read_warehouse", return_value=rows
            ):
                result = score_bo2_page(1, 3, 2020, 2024)
                summary = score_bo2_page(1, 3, 2020, 2024, summary_only=True)
            _load_index.cache_clear()

        self.assertEqual([row["cluster_id"] for row in result["results"]], [4, 7, -1])
        self.assertEqual(result["performance"]["noise_rows_on_page"], 1)
        self.assertEqual(result["performance"]["clusters_on_page"], 2)
        self.assertEqual(
            summary["results"],
            [
                {"collision_year": 2024, "cluster_id": -1, "collision_count": 1},
                {"collision_year": 2024, "cluster_id": 4, "collision_count": 1},
                {"collision_year": 2024, "cluster_id": 7, "collision_count": 1},
            ],
        )

    def test_bo3_calculates_holdout_metrics_from_dw_aggregates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "bo3.pkl"
            artifact = {
                "model": _ConstantRegressor(),
                "metadata": {
                    "feature_names": ["feature", "ksi_adjusted_roll12"],
                    "metrics": {"holdout_year": 2024, "holdout_rmse": 3.0, "cv_rmse": 4.0},
                },
            }
            with artifact_path.open("wb") as file:
                pickle.dump(artifact, file)
            monthly = pd.DataFrame(
                {
                    "feature": list(range(1, 13)),
                    "ksi_adjusted_roll12": [10.0] * 12,
                    "ksi_adjusted": [10.0, 12.0] * 6,
                    "collisions": [100] * 12,
                    "casualties": [100] * 12,
                    "fatal": [1.0] * 12,
                    "adj_serious": [1.0] * 12,
                },
                index=pd.period_range("2024-01", periods=12, freq="M"),
            )
            with override_settings(BO3_MODEL_PATH=artifact_path), patch(
                "api.bo3._monthly_bo3", return_value=monthly
            ):
                result = score_bo3_holdout()
                with patch("api.bo3._monthly_bo3", return_value=monthly.iloc[:-1]):
                    with self.assertRaisesRegex(ValueError, "requires 12 complete"):
                        score_bo3_holdout()

        self.assertEqual(result["source_rows"], 12)
        self.assertEqual(result["performance"]["rmse"], 1.0)
        self.assertEqual(result["results"][0]["month"], "2024-01")
        self.assertEqual(len(result["data_quality_checks"]), 2)

    def test_mlops_snapshot_reads_bo1_top_level_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "bo1.pkl"
            artifact = {
                "algorithm": "K-Modes",
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "silhouette_hamming": 0.25,
                "k": 3,
            }
            with artifact_path.open("wb") as file:
                pickle.dump(artifact, file)

            with override_settings(BO1_MODEL_PATH=artifact_path):
                snapshot = build_mlops_snapshot(
                    1,
                    {"source_rows": 10, "scored_rows": 9, "unscored_rows": 1, "performance": {}},
                    25.0,
                )

        self.assertEqual(snapshot["training"]["model"], "K-Modes")
        self.assertEqual(snapshot["tracking"]["artifact_metrics"]["silhouette_hamming"], 0.25)
        self.assertEqual(snapshot["packaging"]["runtime_compatibility"], "Match")
        self.assertEqual(snapshot["data"]["status"], "Review exclusions")

    def test_bo4_uses_saved_assignment_extension(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "bo4.pkl"
            artifact = {
                "preprocessor": _TestFeatureBuilder(),
                "assignment_model": _TestAssigner(),
                "metadata": {
                    "silhouette_sample": 0.12,
                    "cluster_sample_rows": 10_000,
                },
            }
            with artifact_path.open("wb") as file:
                pickle.dump(artifact, file)
            rows = pd.DataFrame(
                {
                    "collision_index": [50],
                    "vehicle_reference": [1],
                    "collision_year": [2024],
                    "severity_code": ["2"],
                    "vehicle_type": [8],
                }
            )
            with override_settings(BO4_MODEL_PATH=artifact_path), patch(
                "api.bo4.read_warehouse", return_value=rows
            ):
                result = score_bo4_page(1, 10, 2020, 2024)

        self.assertEqual(result["results"][0]["cluster_id"], 2)
        self.assertEqual(result["performance"]["training_silhouette_sample"], 0.12)

    def test_bo5_features_reuse_saved_encoders_without_target_leakage(self):
        nominal = pd.DataFrame({column: ["1"] for column in BO5_NOMINAL_COLUMNS})
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(nominal)
        scaler = StandardScaler().fit(pd.DataFrame([[1.0] * len(BO5_NUMERIC_COLUMNS)], columns=BO5_NUMERIC_COLUMNS))
        severity_encoder = OrdinalEncoder(categories=[["3", "2", "1"]]).fit(
            pd.DataFrame({"collision_severity": ["3", "2", "1"]})
        )
        selected_features = [
            "collision_severity",
            *BO5_NUMERIC_COLUMNS,
            *encoder.get_feature_names_out(BO5_NOMINAL_COLUMNS),
            *BO5_FLAG_COLUMNS,
        ]
        preprocessing = {
            "onehot_encoder": encoder,
            "numeric_scaler": scaler,
            "severity_encoder": severity_encoder,
            "numeric_medians": {"speed_limit": 50.0, "latitude": 51.0, "longitude": -0.1},
            "category_modes": {column: 1 for column in BO5_CODE_COLUMNS},
            "count_caps": {"number_of_vehicles": 10.0, "number_of_casualties": 10.0},
            "selected_features": selected_features,
        }
        row = {
            "date": pd.Timestamp("2024-01-02"),
            "hour": 18,
            "police_force": 1,
            "collision_severity": "3",
            "speed_limit": 60,
            "number_of_vehicles": 2,
            "number_of_casualties": 1,
            "latitude": 51.0,
            "longitude": -0.1,
            "force_daily_load": 2,
        }
        row.update({column: 1 for column in BO5_NOMINAL_COLUMNS})
        rows = pd.DataFrame([row])

        features = _features_for_page(rows, {1: 2.0}, preprocessing)

        self.assertEqual(list(features.columns), selected_features)
        self.assertEqual(features.shape, (1, len(selected_features)))
        self.assertNotIn("police_attended", features.columns)
