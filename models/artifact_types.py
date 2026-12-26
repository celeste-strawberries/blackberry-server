from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone


BO4_NUMERIC_COLUMNS = [
    "age_of_driver",
    "engine_capacity_cc",
    "age_of_vehicle",
    "speed_limit",
    "number_of_vehicles",
    "number_of_casualties",
    "hour",
]
BO4_ORDINAL_COLUMNS = [
    "age_band_of_driver",
    "driver_imd_decile",
    "driver_distance_banding",
]
BO4_CATEGORICAL_COLUMNS = [
    "sex_of_driver",
    "journey_purpose_of_driver",
    "towing_and_articulation",
    "propulsion_code",
    "vehicle_left_hand_drive",
    "vehicle_manoeuvre",
    "vehicle_direction_from",
    "vehicle_direction_to",
    "junction_location",
    "vehicle_location_restricted_lane",
    "first_road_class",
    "road_type",
    "junction_detail",
    "junction_control",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "urban_or_rural_area",
]
BO4_VALID_RANGES = {
    "age_of_driver": (5, 100),
    "age_of_vehicle": (0, 50),
    "engine_capacity_cc": (0, 16000),
    "speed_limit": (20, 70),
    "number_of_vehicles": (1, 30),
    "number_of_casualties": (0, 100),
    "hour": (0, 23),
}
BO4_UNKNOWN_CODES = {
    "vehicle_type": [99],
    "sex_of_driver": [3],
    "journey_purpose_of_driver": [6],
    "towing_and_articulation": [9],
    "vehicle_manoeuvre": [99],
    "vehicle_direction_from": [9],
    "vehicle_direction_to": [9],
    "vehicle_location_restricted_lane": [99],
    "junction_location": [9],
    "speed_limit": [99],
    "junction_detail": [99],
    "junction_control": [9],
    "road_type": [9],
    "weather_conditions": [9],
    "road_surface_conditions": [9],
}
BO4_VEHICLE_GROUPS = {
    **{value: "Velo" for value in [1]},
    **{value: "Moto" for value in [2, 3, 4, 5, 23, 97, 103, 104, 105, 106]},
    **{value: "Voiture" for value in [8, 9, 108, 109]},
    **{value: "Bus_Car" for value in [10, 11, 110]},
    **{value: "Utilitaire" for value in [19]},
    **{value: "Poids_lourd" for value in [20, 21, 98, 113]},
    **{value: "Agricole" for value in [17]},
}
BO4_BINARY_COLUMNS = [
    "young_driver",
    "senior_driver",
    "old_vehicle",
    "big_engine",
    "night",
    "rush_hour",
    "weekend",
    "high_speed_road",
    "is_covid_year",
    "escooter_flag",
    "age_of_driver_missing",
    "engine_capacity_cc_missing",
    "age_of_vehicle_missing",
]
BO4_ENGINEERED_NUMERIC = [
    "age_of_driver",
    "engine_capacity_cc",
    "age_of_vehicle",
    "speed_limit",
    "number_of_vehicles",
    "hour",
    "cc_per_age",
    *BO4_ORDINAL_COLUMNS,
    *BO4_BINARY_COLUMNS,
]
BO4_OHE_COLUMNS = ["vehicle_group", *BO4_CATEGORICAL_COLUMNS]


class DeltaRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, estimator: Any, baseline_col: str = "ksi_adjusted_roll12"):
        self.estimator = estimator
        self.baseline_col = baseline_col

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> DeltaRegressor:
        self.estimator_ = clone(self.estimator).fit(
            X, np.asarray(y, dtype=float) - X[self.baseline_col].to_numpy()
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.baseline_col].to_numpy() + self.estimator_.predict(X)


class Bo4FeatureBuilder(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: Any = None) -> Bo4FeatureBuilder:
        frame = self._clean_raw(X)
        no_engine = frame["vehicle_type"].isin([1, 16, 22]) | frame["propulsion_code"].isin([3, 11])
        frame.loc[no_engine & frame["engine_capacity_cc"].isna(), "engine_capacity_cc"] = 0
        self.big_engine_threshold_ = float(frame["engine_capacity_cc"].quantile(0.75))
        self.winsor_bounds_ = {
            column: tuple(float(value) for value in frame[column].quantile([0.01, 0.99]))
            for column in ["age_of_driver", "engine_capacity_cc", "age_of_vehicle"]
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = self._clean_raw(X)
        no_engine = frame["vehicle_type"].isin([1, 16, 22]) | frame["propulsion_code"].isin([3, 11])
        frame.loc[no_engine & frame["engine_capacity_cc"].isna(), "engine_capacity_cc"] = 0
        for column, (lower, upper) in self.winsor_bounds_.items():
            frame[column] = frame[column].clip(lower, upper)

        missing = {
            f"{column}_missing": frame[column].isna().astype("int8")
            for column in ["age_of_driver", "engine_capacity_cc", "age_of_vehicle"]
        }
        frame["young_driver"] = (frame["age_of_driver"] < 25).astype("int8")
        frame["senior_driver"] = (frame["age_of_driver"] >= 70).astype("int8")
        frame["old_vehicle"] = (frame["age_of_vehicle"] > 10).astype("int8")
        frame["big_engine"] = (frame["engine_capacity_cc"] > self.big_engine_threshold_).astype("int8")
        frame["cc_per_age"] = frame["engine_capacity_cc"] / (frame["age_of_vehicle"] + 1)
        frame["night"] = frame["hour"].isin([0, 1, 2, 3, 4, 5, 22, 23]).astype("int8")
        frame["rush_hour"] = frame["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype("int8")
        frame["weekend"] = frame["day_of_week"].isin([1, 7]).astype("int8")
        frame["high_speed_road"] = (frame["speed_limit"] >= 60).astype("int8")
        frame["is_covid_year"] = frame["collision_year"].isin([2020, 2021]).astype("int8")
        frame["vehicle_group"] = frame["vehicle_type"].map(BO4_VEHICLE_GROUPS).fillna("Autre")
        frame["escooter_flag"] = pd.to_numeric(frame["escooter_flag"], errors="coerce")
        for column, values in missing.items():
            frame[column] = values

        result = frame[BO4_ENGINEERED_NUMERIC].copy()
        result["vehicle_group"] = frame["vehicle_group"].astype(object)
        for column in BO4_CATEGORICAL_COLUMNS:
            values = pd.to_numeric(frame[column], errors="coerce")
            result[column] = values.map(
                lambda value: str(int(value)) if pd.notna(value) else np.nan
            )
        return result[BO4_ENGINEERED_NUMERIC + BO4_OHE_COLUMNS]

    @staticmethod
    def _clean_raw(X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        numeric = [
            *BO4_NUMERIC_COLUMNS,
            *BO4_ORDINAL_COLUMNS,
            "vehicle_type",
            "propulsion_code",
            "escooter_flag",
            "day_of_week",
            "collision_year",
            *BO4_CATEGORICAL_COLUMNS,
        ]
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame.loc[frame[column] == -1, column] = np.nan
        for column, codes in BO4_UNKNOWN_CODES.items():
            frame.loc[frame[column].isin(codes), column] = np.nan
        for column, (lower, upper) in BO4_VALID_RANGES.items():
            frame.loc[(frame[column] < lower) | (frame[column] > upper), column] = np.nan
        return frame
