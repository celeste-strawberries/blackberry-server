from __future__ import annotations

import argparse
import os
import pickle
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as package_version
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyodbc
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBClassifier

from models.artifact_types import (
    BO4_ENGINEERED_NUMERIC,
    BO4_OHE_COLUMNS,
    Bo4FeatureBuilder,
    DeltaRegressor,
)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "models" / "artifacts"
RANDOM_STATE = 42

BO2_SQL = """
SELECT
    f.collision_index,
    d.year AS collision_year,
    s.severity_code,
    f.location_easting_osgr,
    f.location_northing_osgr
FROM dbo.Fact_Collision AS f
INNER JOIN dbo.Dim_Severity AS s ON f.severity_key = s.severity_key
INNER JOIN dbo.Dim_Time AS t ON f.time_key = t.time_key
INNER JOIN dbo.Dim_Date AS d ON t.date_key = d.date_key
WHERE d.year BETWEEN 2020 AND 2024
  AND s.severity_code IN ('1', '2')
  AND f.location_easting_osgr BETWEEN 0 AND 700000
  AND f.location_northing_osgr BETWEEN 0 AND 1300000
"""

BO3_COLLISION_SQL = """
SELECT
    d.year,
    d.month,
    COUNT_BIG(*) AS collisions,
    SUM(CAST(ISNULL(f.number_of_vehicles, 0) AS FLOAT)) AS vehicles,
    AVG(CASE WHEN c.light_conditions IN ('4', '5', '6', '7') THEN 1.0
             WHEN c.light_conditions IS NULL OR c.light_conditions = '-1' THEN NULL ELSE 0.0 END) AS share_night,
    AVG(CASE WHEN c.road_surface_conditions IN ('2', '5') THEN 1.0
             WHEN c.road_surface_conditions IS NULL OR c.road_surface_conditions = '-1' THEN NULL ELSE 0.0 END) AS share_wet_road,
    AVG(CASE WHEN c.road_surface_conditions IN ('3', '4') THEN 1.0
             WHEN c.road_surface_conditions IS NULL OR c.road_surface_conditions = '-1' THEN NULL ELSE 0.0 END) AS share_ice_snow_road,
    AVG(CASE WHEN c.weather_conditions IN ('2', '5') THEN 1.0
             WHEN c.weather_conditions IS NULL OR c.weather_conditions = '-1' THEN NULL ELSE 0.0 END) AS share_rain,
    AVG(CASE WHEN c.weather_conditions IN ('3', '6') THEN 1.0
             WHEN c.weather_conditions IS NULL OR c.weather_conditions = '-1' THEN NULL ELSE 0.0 END) AS share_snow_weather,
    AVG(CASE WHEN c.weather_conditions = '7' THEN 1.0
             WHEN c.weather_conditions IS NULL OR c.weather_conditions = '-1' THEN NULL ELSE 0.0 END) AS share_fog,
    AVG(CASE WHEN c.weather_conditions IN ('4', '5', '6') THEN 1.0
             WHEN c.weather_conditions IS NULL OR c.weather_conditions = '-1' THEN NULL ELSE 0.0 END) AS share_high_wind,
    AVG(CASE WHEN l.urban_or_rural_area = '2' THEN 1.0
             WHEN l.urban_or_rural_area IS NULL OR l.urban_or_rural_area = '-1' THEN NULL ELSE 0.0 END) AS share_rural,
    AVG(CASE WHEN r.speed_limit IN ('60', '70') THEN 1.0
             WHEN r.speed_limit IS NULL OR r.speed_limit = '-1' THEN NULL ELSE 0.0 END) AS share_high_speed_road,
    AVG(CASE WHEN d.day_of_week IN ('1', '7') THEN 1.0 ELSE 0.0 END) AS share_weekend,
    AVG(CASE WHEN t.hour IN (7, 8, 16, 17, 18) THEN 1.0 ELSE 0.0 END) AS share_rush_hour
FROM dbo.Fact_Collision AS f
INNER JOIN dbo.Dim_Time AS t ON f.time_key = t.time_key
INNER JOIN dbo.Dim_Date AS d ON t.date_key = d.date_key
INNER JOIN dbo.Dim_Conditions AS c ON f.conditions_key = c.conditions_key
INNER JOIN dbo.Dim_Location AS l ON f.location_key = l.location_key
INNER JOIN dbo.Dim_Road AS r ON f.road_key = r.road_key
WHERE d.year BETWEEN ? AND 2024
GROUP BY d.year, d.month
ORDER BY d.year, d.month
"""

BO3_CASUALTY_SQL = """
SELECT
    d.year,
    d.month,
    COUNT_BIG(*) AS casualties,
    SUM(CASE WHEN s.severity_code = '1' THEN 1.0 ELSE 0.0 END) AS fatal,
    SUM(CASE WHEN s.severity_code = '2' THEN 1.0 ELSE 0.0 END) AS serious_raw,
    SUM(CASE WHEN s.severity_code = '3' THEN 1.0 ELSE 0.0 END) AS slight,
    SUM(CASE WHEN s.severity_code <> '1'
             THEN COALESCE(f.casualty_adjusted_severity_serious, 0.0) ELSE 0.0 END) AS adj_serious,
    SUM(CASE WHEN s.severity_code <> '1'
             THEN COALESCE(f.casualty_adjusted_severity_slight, 0.0) ELSE 0.0 END) AS adj_slight,
    AVG(CASE WHEN c.casualty_type IN ('0', '1', '2', '3', '4', '5', '23', '97') THEN 1.0
             WHEN c.casualty_type IS NULL OR c.casualty_type = '-1' THEN NULL ELSE 0.0 END) AS share_vru,
    AVG(CASE WHEN c.casualty_type = '0' THEN 1.0
             WHEN c.casualty_type IS NULL OR c.casualty_type = '-1' THEN NULL ELSE 0.0 END) AS share_pedestrian,
    AVG(CASE WHEN c.casualty_type = '1' THEN 1.0
             WHEN c.casualty_type IS NULL OR c.casualty_type = '-1' THEN NULL ELSE 0.0 END) AS share_cyclist,
    AVG(CASE WHEN c.casualty_type IN ('2', '3', '4', '5', '23', '97') THEN 1.0
             WHEN c.casualty_type IS NULL OR c.casualty_type = '-1' THEN NULL ELSE 0.0 END) AS share_motorcyclist,
    AVG(CASE WHEN c.age_band_of_casualty IN ('1', '2', '3') THEN 1.0
             WHEN c.age_band_of_casualty IS NULL OR c.age_band_of_casualty = '-1' THEN NULL ELSE 0.0 END) AS share_child,
    AVG(CASE WHEN c.age_band_of_casualty IN ('10', '11') THEN 1.0
             WHEN c.age_band_of_casualty IS NULL OR c.age_band_of_casualty = '-1' THEN NULL ELSE 0.0 END) AS share_elderly,
    AVG(CASE WHEN c.sex_of_casualty = '1' THEN 1.0
             WHEN c.sex_of_casualty = '2' THEN 0.0 ELSE NULL END) AS share_male
FROM dbo.Fact_Casualty AS f
INNER JOIN dbo.Dim_Time AS t ON f.time_key = t.time_key
INNER JOIN dbo.Dim_Date AS d ON t.date_key = d.date_key
INNER JOIN dbo.Dim_Severity AS s ON f.severity_key = s.severity_key
INNER JOIN dbo.Dim_Casualty AS c ON f.casualty_key = c.casualty_key
WHERE d.year BETWEEN ? AND 2024
GROUP BY d.year, d.month
ORDER BY d.year, d.month
"""

BO3_SARIMA_SQL = """
WITH k AS (
    SELECT d.year, d.month,
           SUM(CASE WHEN s.severity_label = 'Fatal' THEN f.casualty_count ELSE 0 END)
             + SUM(f.casualty_adjusted_severity_serious) AS ksi
    FROM dbo.Fact_Casualty AS f
    INNER JOIN dbo.Dim_Time AS t ON t.time_key = f.time_key
    INNER JOIN dbo.Dim_Date AS d ON d.date_key = t.date_key
    INNER JOIN dbo.Dim_Severity AS s ON s.severity_key = f.severity_key
    GROUP BY d.year, d.month
),
c AS (
    SELECT d.year, d.month, SUM(f.collision_count) AS collisions
    FROM dbo.Fact_Collision AS f
    INNER JOIN dbo.Dim_Time AS t ON t.time_key = f.time_key
    INNER JOIN dbo.Dim_Date AS d ON d.date_key = t.date_key
    GROUP BY d.year, d.month
)
SELECT k.year, k.month, CAST(k.ksi AS FLOAT) AS ksi,
       CAST(c.collisions AS FLOAT) AS collisions
FROM k
INNER JOIN c ON c.year = k.year AND c.month = k.month
ORDER BY k.year, k.month
"""

BO4_SQL = """
SELECT
    v.age_of_driver,
    v.engine_capacity_cc,
    v.age_of_vehicle,
    v.collision_index,
    v.vehicle_reference,
    d.year AS collision_year,
    d.day_of_week,
    t.hour,
    r.speed_limit,
    r.first_road_class,
    r.road_type,
    r.junction_detail,
    r.junction_control,
    c.light_conditions,
    c.weather_conditions,
    c.road_surface_conditions,
    l.urban_or_rural_area,
    dv.vehicle_type,
    dv.towing_and_articulation,
    dv.propulsion_code,
    dv.escooter_flag,
    dv.vehicle_left_hand_drive,
    dr.sex_of_driver,
    dr.age_band_of_driver,
    dr.journey_purpose_of_driver,
    dr.driver_imd_decile,
    dr.driver_distance_banding,
    m.vehicle_manoeuvre,
    m.vehicle_direction_from,
    m.vehicle_direction_to,
    m.junction_location,
    m.vehicle_location_restricted_lane,
    f.number_of_vehicles,
    f.number_of_casualties,
    s.severity_code
FROM dbo.Fact_Vehicle AS v
INNER JOIN dbo.Fact_Collision AS f ON v.collision_index = f.collision_index
INNER JOIN dbo.Dim_Time AS t ON v.time_key = t.time_key
INNER JOIN dbo.Dim_Date AS d ON t.date_key = d.date_key
INNER JOIN dbo.Dim_Vehicle AS dv ON v.vehicle_key = dv.vehicle_key
INNER JOIN dbo.Dim_Driver AS dr ON v.driver_key = dr.driver_key
INNER JOIN dbo.Dim_Road AS r ON v.road_key = r.road_key
INNER JOIN dbo.Dim_Conditions AS c ON v.conditions_key = c.conditions_key
INNER JOIN dbo.Dim_Location AS l ON v.location_key = l.location_key
INNER JOIN dbo.Dim_Manoeuvre AS m ON v.manoeuvre_key = m.manoeuvre_key
INNER JOIN dbo.Dim_Severity AS s ON f.severity_key = s.severity_key
WHERE d.year BETWEEN 2020 AND 2024
  AND CHECKSUM(v.collision_index, v.vehicle_reference) % 4 = 0
"""

BO5_SQL = """
SELECT
    f.collision_index,
    d.year AS collision_year,
    d.full_date AS [date],
    t.hour,
    f.police_attended,
    s.severity_code AS collision_severity,
    l.police_force,
    l.urban_or_rural_area,
    r.first_road_class,
    r.road_type,
    r.speed_limit,
    r.junction_detail,
    r.junction_control,
    r.pedestrian_crossing,
    c.carriageway_hazards,
    c.light_conditions,
    c.weather_conditions,
    c.road_surface_conditions,
    f.number_of_vehicles,
    f.number_of_casualties,
    f.latitude,
    f.longitude
FROM dbo.Fact_Collision AS f
INNER JOIN dbo.Dim_Time AS t ON f.time_key = t.time_key
INNER JOIN dbo.Dim_Date AS d ON t.date_key = d.date_key
INNER JOIN dbo.Dim_Severity AS s ON f.severity_key = s.severity_key
INNER JOIN dbo.Dim_Location AS l ON f.location_key = l.location_key
INNER JOIN dbo.Dim_Road AS r ON f.road_key = r.road_key
INNER JOIN dbo.Dim_Conditions AS c ON f.conditions_key = c.conditions_key
WHERE d.year BETWEEN 2020 AND 2024
  AND f.police_attended IS NOT NULL
"""


def _connection_string(source: str = "azure") -> str:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "blackberry_server.settings")
    import django

    django.setup()
    from api.bo1 import _connection_string as build_connection_string

    return build_connection_string(source)


def _read_sql(
    query: str, parameters: tuple[Any, ...] = (), source: str = "azure"
) -> pd.DataFrame:
    connection_string = _connection_string(source)
    from django.conf import settings

    timeout = (
        settings.LOCAL_SQL_TIMEOUT
        if source == "local"
        else settings.AZURE_SQL_TIMEOUT
    )
    with closing(pyodbc.connect(connection_string, timeout=timeout)) as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, *parameters)
            columns = [description[0] for description in cursor.description]
            return pd.DataFrame.from_records(cursor.fetchall(), columns=columns)


def _metadata(model_name: str, years: list[int]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "model_name": model_name,
        "source": "Azure DW read-only query",
        "source_years": years,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": package_version("scikit-learn"),
    }


def _xgboost_version() -> str:
    try:
        return package_version("xgboost")
    except PackageNotFoundError:
        return package_version("xgboost-cpu")


def _save_artifact(filename: str, artifact: dict[str, Any]) -> Path:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    target = ARTIFACTS / filename
    handle = tempfile.NamedTemporaryFile(
        mode="wb", prefix=f".{target.stem}-", suffix=".tmp", dir=ARTIFACTS, delete=False
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            pickle.dump(artifact, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(target)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    print(f"Saved {target.name} ({target.stat().st_size:,} bytes)")
    return target


def train_bo2() -> Path:
    from sklearn.cluster import DBSCAN

    raw = _read_sql(BO2_SQL)
    raw = raw.drop_duplicates("collision_index")
    points = raw[["location_easting_osgr", "location_northing_osgr"]].to_numpy(dtype=float) / 1000.0
    if len(points) < 5 or not np.isfinite(points).all():
        raise ValueError(f"BO2 needs at least five finite, geocoded KSI rows; received {len(points)}.")

    model = DBSCAN(eps=0.1, min_samples=5).fit(points)
    labels = model.labels_
    n_clusters = len(set(labels) - {-1})
    artifact = {
        "metadata": {
            **_metadata("BO2 notebook geographic DBSCAN", [2020, 2021, 2022, 2023, 2024]),
            "notebook_parameters": {"eps_km": 0.1, "min_samples": 5},
            "feature_names": ["x_km", "y_km"],
            "n_training_points": len(points),
            "n_clusters": n_clusters,
            "noise_fraction": float(np.mean(labels == -1)),
            "inference": "DBSCAN has no native predict; refit on current DW points or use a documented core-point assignment.",
        },
        "model": model,
        "training_points_km": points,
    }
    return _save_artifact("bo2_geo_dbscan.pkl", artifact)


def _monthly_bo3(start_year: int = 2020, source: str = "azure") -> pd.DataFrame:
    if not 2020 <= start_year <= 2023:
        raise ValueError("BO3 aggregation start year must be between 2020 and 2023.")
    with ThreadPoolExecutor(max_workers=2) as executor:
        collision_query = executor.submit(
            _read_sql, BO3_COLLISION_SQL, (start_year,), source=source
        )
        casualty_query = executor.submit(
            _read_sql, BO3_CASUALTY_SQL, (start_year,), source=source
        )
        collision = collision_query.result()
        casualty = casualty_query.result()
    monthly = collision.merge(casualty, on=["year", "month"], how="outer")
    index = pd.PeriodIndex(
        [f"{int(year)}-{int(month):02d}" for year, month in zip(monthly["year"], monthly["month"])],
        freq="M",
    )
    monthly = monthly.drop(columns=["year", "month"])
    monthly.index = index
    monthly = monthly.sort_index().reindex(pd.period_range("2020-01", "2024-12", freq="M"))
    monthly.index.name = "month"
    monthly["ksi_adjusted"] = monthly["fatal"].fillna(0) + monthly["adj_serious"].fillna(0)
    monthly["month_num"] = monthly.index.month
    monthly["year"] = monthly.index.year
    monthly["quarter"] = monthly.index.quarter
    monthly["month_sin"] = np.sin(2 * np.pi * monthly["month_num"] / 12)
    monthly["month_cos"] = np.cos(2 * np.pi * monthly["month_num"] / 12)
    monthly["days_in_month"] = monthly.index.days_in_month
    monthly["n_weekend_days"] = [
        int((pd.date_range(period.start_time, period.end_time, freq="D").dayofweek >= 5).sum())
        for period in monthly.index
    ]
    monthly["trend"] = np.arange(len(monthly))
    monthly["is_covid"] = monthly["year"].isin([2020, 2021]).astype("int8")
    monthly["ksi_adjusted_lag1"] = monthly["ksi_adjusted"].shift(1)
    monthly["ksi_adjusted_lag12"] = monthly["ksi_adjusted"].shift(12)
    monthly["ksi_adjusted_roll12"] = monthly["ksi_adjusted"].shift(1).rolling(12).mean()

    observed = [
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
        "share_vru",
        "share_pedestrian",
        "share_cyclist",
        "share_motorcyclist",
        "share_child",
        "share_elderly",
        "share_male",
    ]
    features = [
        "year",
        "month_num",
        "quarter",
        "month_sin",
        "month_cos",
        "days_in_month",
        "n_weekend_days",
        "trend",
        "is_covid",
        "ksi_adjusted_lag1",
        "ksi_adjusted_lag12",
        "ksi_adjusted_roll12",
    ]
    lagged = monthly[observed].shift(1).add_suffix("_lag1")
    monthly = monthly.join(lagged)
    features += list(lagged.columns)
    monthly.attrs["feature_columns"] = features
    return monthly


def train_bo3() -> Path:
    monthly = _monthly_bo3()
    features = monthly.attrs["feature_columns"]
    data = monthly[features + ["ksi_adjusted"]].dropna()
    train = data[data.index.year <= 2023]
    test = data[data.index.year == 2024]
    if len(train) < 18 or len(test) != 12:
        raise ValueError(
            f"BO3 requires enough months through 2023 and a complete 2024 holdout; "
            f"got {len(train)} train and {len(test)} holdout months."
        )

    X_train, y_train = train[features], train["ksi_adjusted"].astype(float)
    X_test, y_test = test[features], test["ksi_adjusted"].astype(float)
    cv = TimeSeriesSplit(n_splits=5)
    estimator = DeltaRegressor(
        ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        baseline_col="ksi_adjusted_roll12",
    )
    parameter_grid = {
        "estimator__n_estimators": [300],
        "estimator__max_depth": [3, 6, None],
        "estimator__min_samples_leaf": [1, 3, 5],
        "estimator__max_features": [0.33, 0.66, 1.0],
    }
    search = GridSearchCV(
        estimator,
        parameter_grid,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    ).fit(X_train, y_train)

    predictions = search.best_estimator_.predict(X_test)
    baseline = X_test["ksi_adjusted_roll12"].to_numpy()
    metrics = {
        "holdout_year": 2024,
        "train_last_year": 2023,
        "holdout_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "holdout_mae": float(mean_absolute_error(y_test, predictions)),
        "baseline_rmse": float(np.sqrt(mean_squared_error(y_test, baseline))),
        "cv_rmse": float(-search.best_score_),
    }
    artifact = {
        "metadata": {
            **_metadata("BO3 notebook Extra Trees delta model", [2020, 2021, 2022, 2023, 2024]),
            "target": "monthly adjusted KSI = fatal + adjusted serious",
            "feature_names": features,
            "metrics": metrics,
            "best_parameters": search.best_params_,
            "training_years": [2020, 2021, 2022, 2023],
            "validation": "Train through 2023; one-step backtest on 2024 using observed prior-month features.",
            "limitation": "This five-year DW run does not reproduce the notebook's 1979-onward, 36-month holdout experiment.",
        },
        "model": search.best_estimator_,
    }
    print("BO3 holdout:", metrics)
    return _save_artifact("bo3_extra_trees_delta.pkl", artifact)


def _sarima_exog(index: pd.DatetimeIndex) -> pd.DataFrame:
    covid = (index >= "2020-03-01") & (index <= "2021-05-01")
    return pd.DataFrame({"covid": covid.astype(float)}, index=index)


def _fit_sarima(
    series: pd.Series,
    exog: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
) -> Any:
    return SARIMAX(
        series,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(disp=False)


def _select_sarima_order(
    series: pd.Series, exog: pd.DataFrame
) -> tuple[tuple[int, int, int], tuple[int, int, int, int]]:
    best: tuple[float, tuple[int, int, int], tuple[int, int, int, int]] | None = None
    for p, d, q, seasonal_p, seasonal_d, seasonal_q in product(
        [0, 1, 2], [1], [0, 1], [0, 1], [1], [0, 1]
    ):
        order = (p, d, q)
        seasonal_order = (seasonal_p, seasonal_d, seasonal_q, 12)
        try:
            fitted = _fit_sarima(series, exog, order, seasonal_order)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        if np.isfinite(fitted.aic) and (best is None or fitted.aic < best[0]):
            best = (float(fitted.aic), order, seasonal_order)
    if best is None:
        raise ValueError("BO3 SARIMA could not fit any candidate model.")
    return best[1], best[2]


def _fit_sarima_metric(series: pd.Series, horizon: int = 12) -> dict[str, Any]:
    if len(series) < 36:
        raise ValueError(
            f"BO3 SARIMA needs at least 36 monthly observations; received {len(series)}."
        )
    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("BO3 SARIMA requires finite monthly values.")
    if (series.iloc[-horizon:] == 0).any():
        raise ValueError("BO3 SARIMA holdout MAPE is undefined for zero actual values.")

    training = series.iloc[:-horizon]
    holdout = series.iloc[-horizon:]
    training_exog = _sarima_exog(pd.DatetimeIndex(training.index))
    holdout_exog = _sarima_exog(pd.DatetimeIndex(holdout.index))
    order, seasonal_order = _select_sarima_order(training, training_exog)

    validation_model = _fit_sarima(training, training_exog, order, seasonal_order)
    predictions = np.asarray(
        validation_model.get_forecast(steps=horizon, exog=holdout_exog).predicted_mean,
        dtype=float,
    )
    actual = holdout.to_numpy(dtype=float)
    if len(predictions) != horizon or not np.isfinite(predictions).all():
        raise ValueError("BO3 SARIMA produced invalid holdout predictions.")
    mape = float(np.mean(np.abs((actual - predictions) / actual)))

    model = _fit_sarima(series, _sarima_exog(pd.DatetimeIndex(series.index)), order, seasonal_order)
    model_label = f"SARIMA{order}x{seasonal_order[:3]}[12] + COVID dummy"
    return {
        "model": model,
        "model_label": model_label,
        "order": order,
        "seasonal_order": seasonal_order,
        "mape_holdout": mape,
        "backtest": pd.Series(predictions, index=holdout.index, dtype=float),
    }


def train_bo3_sarima() -> Path:
    monthly = _read_sql(BO3_SARIMA_SQL)
    required_columns = {"year", "month", "ksi", "collisions"}
    missing_columns = sorted(required_columns - set(monthly.columns))
    if missing_columns:
        raise ValueError(f"BO3 SARIMA query is missing columns: {', '.join(missing_columns)}.")
    if monthly.empty:
        raise ValueError("BO3 SARIMA query returned no monthly observations.")
    if monthly[["year", "month"]].duplicated().any():
        raise ValueError("BO3 SARIMA query returned duplicate year/month rows.")

    monthly["month_start"] = pd.to_datetime(
        {
            "year": monthly["year"].astype(int),
            "month": monthly["month"].astype(int),
            "day": 1,
        }
    )
    series = (
        monthly.set_index("month_start")[["ksi", "collisions"]]
        .astype(float)
        .sort_index()
    )
    expected_months = pd.date_range(series.index.min(), series.index.max(), freq="MS")
    series = series.reindex(expected_months)
    if series.isna().any().any():
        raise ValueError("BO3 SARIMA requires complete, contiguous monthly warehouse data.")
    if not np.isfinite(series.to_numpy(dtype=float)).all() or (series < 0).any().any():
        raise ValueError("BO3 SARIMA requires finite, non-negative monthly counts.")

    outcomes = {
        "KSI": _fit_sarima_metric(series["ksi"]),
        "Collisions": _fit_sarima_metric(series["collisions"]),
    }
    years = sorted({int(year) for year in series.index.year})
    metadata = {
        **_metadata("BO3 SARIMA monthly forecast", years),
        "algorithm": "Seasonal ARIMA with COVID intervention",
        "target": "Monthly KSI and collision counts",
        "statsmodels_version": package_version("statsmodels"),
        "training_start_month": series.index.min().strftime("%Y-%m-%d"),
        "training_end_month": series.index.max().strftime("%Y-%m-%d"),
        "forecast_horizon": 12,
        "holdout_months": 12,
        "validation": "Select order on pre-holdout data; evaluate the final 12 months; refit on all months.",
        "series": {
            metric: {
                "model": outcome["model_label"],
                "order": list(outcome["order"]),
                "seasonal_order": list(outcome["seasonal_order"]),
                "mape_holdout": outcome["mape_holdout"],
            }
            for metric, outcome in outcomes.items()
        },
        "metrics": {
            metric: {"mape_holdout": outcome["mape_holdout"]}
            for metric, outcome in outcomes.items()
        },
    }
    artifact = {
        "metadata": metadata,
        "models": {metric: outcome["model"] for metric, outcome in outcomes.items()},
        "history": {
            "KSI": series["ksi"].rename("KSI"),
            "Collisions": series["collisions"].rename("Collisions"),
        },
        "backtest": {metric: outcome["backtest"] for metric, outcome in outcomes.items()},
    }
    for metric, outcome in outcomes.items():
        print(f"BO3 {metric} SARIMA holdout MAPE: {outcome['mape_holdout']:.1%}")
    return _save_artifact("bo3_sarima.pkl", artifact)


def train_bo4() -> Path:
    raw = _read_sql(BO4_SQL)
    if len(raw) < 10_000:
        raise ValueError(f"BO4 Ward CAH requires at least 10,000 warehouse vehicles; received {len(raw)}.")

    raw_features = raw.drop(columns=["collision_index", "vehicle_reference", "severity_code"])
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="if_binary",
                    min_frequency=0.01,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    encoder = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, BO4_ENGINEERED_NUMERIC),
            ("categorical", categorical_pipeline, BO4_OHE_COLUMNS),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    preprocessor = Pipeline(
        [
            ("features", Bo4FeatureBuilder()),
            ("encode", encoder),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=9, svd_solver="randomized", random_state=RANDOM_STATE)),
        ]
    )
    scores = preprocessor.fit_transform(raw_features)
    sample_indices = np.random.RandomState(RANDOM_STATE).choice(
        len(scores), size=10_000, replace=False
    )
    sample_scores = scores[sample_indices]
    model = AgglomerativeClustering(
        n_clusters=4,
        linkage="ward",
        compute_full_tree=True,
        compute_distances=True,
    ).fit(sample_scores)
    labels = model.labels_.astype(int)
    assignment_model = KNeighborsClassifier(n_neighbors=15, weights="distance").fit(
        sample_scores, labels
    )
    silhouette = float(
        silhouette_score(sample_scores, labels, sample_size=2_000, random_state=RANDOM_STATE)
    )
    artifact = {
        "metadata": {
            **_metadata("BO4 notebook Ward CAH K=4", [2020, 2021, 2022, 2023, 2024]),
            "n_training_rows": len(raw_features),
            "cluster_sample_rows": len(sample_scores),
            "pca_components": 9,
            "n_clusters": 4,
            "silhouette_sample": silhouette,
            "feature_builder": "BO4 notebook vehicle, driver, and context engineering; DW-compatible code mapping.",
            "inference": "CAH has no native predict; nearest-neighbor assignment extends the fitted sample labels.",
        },
        "preprocessor": preprocessor,
        "model": model,
        "assignment_model": assignment_model,
        "training_scores": sample_scores,
        "cluster_labels": labels,
    }
    print(
        f"BO4: {len(raw_features):,} DW vehicles; clusters={len(np.unique(labels))}; "
        f"sample silhouette={silhouette:.3f}"
    )
    return _save_artifact("bo4_ward_cah_k4.pkl", artifact)


BO5_NOMINAL_COLUMNS = [
    "police_force",
    "urban_or_rural_area",
    "first_road_class",
    "road_type",
    "junction_detail",
    "junction_control",
    "pedestrian_crossing",
    "carriageway_hazards",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
]
BO5_CODE_COLUMNS = [
    "first_road_class",
    "road_type",
    "junction_detail",
    "junction_control",
    "pedestrian_crossing",
    "carriageway_hazards",
    "light_conditions",
    "weather_conditions",
    "road_surface_conditions",
    "urban_or_rural_area",
    "police_force",
]
BO5_NUMERIC_COLUMNS = [
    "speed_limit",
    "number_of_vehicles",
    "number_of_casualties",
    "casualties_per_vehicle",
    "force_daily_load",
    "load_vs_usual",
    "latitude",
    "longitude",
]
BO5_FLAG_COLUMNS = [
    "is_weekend",
    "is_night",
    "is_rush_hour",
    "high_speed_road",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]


def _fill_with_train_statistics(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str], strategy: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    statistics: dict[str, Any] = {}
    for column in columns:
        values = train[column].dropna()
        if values.empty:
            raise ValueError(f"BO5 training input has no usable values for {column}.")
        statistic = values.median() if strategy == "median" else values.mode().iloc[0]
        train[column] = train[column].fillna(statistic)
        test[column] = test[column].fillna(statistic)
        statistics[column] = statistic
    return train, test, statistics


def train_bo5() -> Path:
    from sklearn.preprocessing import OrdinalEncoder

    data = _read_sql(BO5_SQL)
    data["date"] = pd.to_datetime(data["date"])
    data["not_attended"] = (~data["police_attended"].astype(bool)).astype("int8")
    data["hour"] = pd.to_numeric(data["hour"], errors="coerce")
    data["force_daily_load"] = data.groupby(["police_force", "date"])["collision_index"].transform("size")
    train = data[data["collision_year"] <= 2023].copy()
    test = data[data["collision_year"] == 2024].copy()
    if train.empty or test.empty:
        raise ValueError("BO5 requires DW training rows through 2023 and a 2024 temporal holdout.")

    usual_load = train.groupby("police_force")["force_daily_load"].mean()
    for frame in (train, test):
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

    if ((train["junction_detail"] == "0") & (train["junction_control"] == "-1")).any():
        no_junction = (train["junction_detail"] == "0") & (train["junction_control"] == "-1")
        train.loc[no_junction, "junction_control"] = "0"
    no_junction = (test["junction_detail"] == "0") & (test["junction_control"] == "-1")
    test.loc[no_junction, "junction_control"] = "0"

    for frame in (train, test):
        for column in BO5_CODE_COLUMNS + ["speed_limit"]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        for column in BO5_CODE_COLUMNS + ["speed_limit"]:
            frame.loc[frame[column] == -1, column] = np.nan
        for column in ["road_type", "junction_control", "weather_conditions", "road_surface_conditions"]:
            frame.loc[frame[column] == 9, column] = np.nan
        for column in ["junction_detail", "pedestrian_crossing", "carriageway_hazards"]:
            frame.loc[frame[column] == 99, column] = np.nan

    train, test, numeric_statistics = _fill_with_train_statistics(
        train, test, ["speed_limit", "latitude", "longitude"], "median"
    )
    train, test, category_statistics = _fill_with_train_statistics(
        train, test, BO5_CODE_COLUMNS, "mode"
    )
    count_caps: dict[str, float] = {}
    for column in ["number_of_vehicles", "number_of_casualties"]:
        cap = float(train[column].quantile(0.999))
        train[column] = train[column].clip(upper=cap)
        test[column] = test[column].clip(upper=cap)
        count_caps[column] = cap

    ordinal = OrdinalEncoder(categories=[["3", "2", "1"]])
    train["collision_severity"] = ordinal.fit_transform(train[["collision_severity"]].astype(str))
    test["collision_severity"] = ordinal.transform(test[["collision_severity"]].astype(str))
    for frame in (train, test):
        for column in BO5_NOMINAL_COLUMNS:
            frame[column] = frame[column].round().astype(int).astype(str)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_cat = pd.DataFrame(
        encoder.fit_transform(train[BO5_NOMINAL_COLUMNS]),
        columns=encoder.get_feature_names_out(BO5_NOMINAL_COLUMNS),
        index=train.index,
    )
    test_cat = pd.DataFrame(
        encoder.transform(test[BO5_NOMINAL_COLUMNS]),
        columns=encoder.get_feature_names_out(BO5_NOMINAL_COLUMNS),
        index=test.index,
    )
    scaler = StandardScaler()
    train_num = pd.DataFrame(
        scaler.fit_transform(train[BO5_NUMERIC_COLUMNS]),
        columns=BO5_NUMERIC_COLUMNS,
        index=train.index,
    )
    test_num = pd.DataFrame(
        scaler.transform(test[BO5_NUMERIC_COLUMNS]),
        columns=BO5_NUMERIC_COLUMNS,
        index=test.index,
    )
    X_train = pd.concat(
        [train[["collision_severity"]], train_num, train_cat, train[BO5_FLAG_COLUMNS]], axis=1
    )
    X_test = pd.concat(
        [test[["collision_severity"]], test_num, test_cat, test[BO5_FLAG_COLUMNS]], axis=1
    )
    y_train = train["not_attended"].astype(int)
    y_test = test["not_attended"].astype(int)

    correlations = X_train.corr().abs()
    upper = correlations.where(np.triu(np.ones(correlations.shape), k=1).astype(bool))
    dropped = [column for column in upper.columns if (upper[column] > 0.85).any()]
    X_train = X_train.drop(columns=dropped)
    X_test = X_test.drop(columns=dropped)
    target_correlations = X_train.corrwith(y_train).abs().sort_values(ascending=False)
    selected = target_correlations[target_correlations >= 0.05].index.tolist()
    if not selected:
        raise ValueError("BO5 notebook feature selection retained no features.")
    X_train = X_train[selected]
    X_test = X_test[selected]

    rng = np.random.RandomState(RANDOM_STATE)

    def balanced_indices(labels: pd.Series, requested: int) -> np.ndarray:
        counts = labels.value_counts()
        if len(counts) != 2:
            raise ValueError("BO5 temporal split must contain both attendance classes.")
        each = min(requested // 2, int(counts.min()))
        if each < 1:
            raise ValueError("BO5 temporal split has too few examples in one class.")
        parts = [rng.choice(labels.index[labels == label], each, replace=False) for label in (0, 1)]
        return rng.permutation(np.concatenate(parts))

    train_indices = balanced_indices(y_train, 12_000)
    test_indices = balanced_indices(y_test, 3_000)
    X_train_sample = X_train.loc[train_indices]
    X_test_sample = X_test.loc[test_indices]
    y_train_sample = y_train.loc[train_indices].to_numpy()
    y_test_sample = y_test.loc[test_indices].to_numpy()

    parameter_grid = {
        "n_estimators": [100, 200, 300, 500],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_depth": [2, 3, 4, 5, 6],
        "min_child_weight": [1, 5, 10, 20, 50],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.5, 0.7, 1.0],
        "reg_lambda": [1, 5, 10, 30],
        "reg_alpha": [0, 0.1, 1],
        "gamma": [0, 0.5, 1, 5],
    }
    search = RandomizedSearchCV(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        parameter_grid,
        n_iter=40,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="roc_auc",
        n_jobs=2,
        random_state=RANDOM_STATE,
    ).fit(X_train_sample, y_train_sample)
    model = search.best_estimator_
    probabilities = model.predict_proba(X_test_sample)[:, 1]
    predictions = model.predict(X_test_sample)
    metrics = {
        "holdout_year": 2024,
        "train_last_year": 2023,
        "cv_auc": float(search.best_score_),
        "holdout_auc": float(roc_auc_score(y_test_sample, probabilities)),
        "holdout_accuracy": float(accuracy_score(y_test_sample, predictions)),
        "holdout_f1": float(f1_score(y_test_sample, predictions)),
        "holdout_recall_not_attended": float(recall_score(y_test_sample, predictions)),
    }
    artifact = {
        "metadata": {
            **_metadata("BO5 notebook tuned XGBoost attendance classifier", [2020, 2021, 2022, 2023, 2024]),
            "xgboost_version": _xgboost_version(),
            "target": "not_attended (1 = officer did not attend; 0 = attended)",
            "training_years": [2020, 2021, 2022, 2023],
            "feature_names": selected,
            "best_parameters": search.best_params_,
            "metrics": metrics,
            "training_sample_rows": len(train_indices),
            "holdout_sample_rows": len(test_indices),
            "unavailable_notebook_feature": "trunk_road_flag is not present in the Azure DW schema.",
        },
        "model": model,
        "preprocessing": {
            "onehot_encoder": encoder,
            "numeric_scaler": scaler,
            "severity_encoder": ordinal,
            "numeric_medians": numeric_statistics,
            "category_modes": category_statistics,
            "count_caps": count_caps,
            "dropped_correlated_features": dropped,
            "selected_features": selected,
            "numeric_columns": BO5_NUMERIC_COLUMNS,
            "nominal_columns": BO5_NOMINAL_COLUMNS,
            "flag_columns": BO5_FLAG_COLUMNS,
        },
    }
    print("BO5 holdout:", metrics)
    return _save_artifact("bo5_tuned_xgboost.pkl", artifact)


TRAINERS = {2: train_bo2, 3: train_bo3, 4: train_bo4, 5: train_bo5}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train notebook-selected BO models from Azure DW.")
    parser.add_argument(
        "--bos",
        type=int,
        nargs="+",
        choices=sorted(TRAINERS),
        default=sorted(TRAINERS),
        help="Business objectives to train (default: 2 3 4 5).",
    )
    args = parser.parse_args()
    for bo in args.bos:
        print(f"Training BO{bo}...")
        TRAINERS[bo]()
        if bo == 3:
            print("Training BO3 SARIMA...")
            train_bo3_sarima()


if __name__ == "__main__":
    main()

