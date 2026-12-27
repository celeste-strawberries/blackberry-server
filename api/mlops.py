from __future__ import annotations

import pickle
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from django.conf import settings


MODEL_INFO = {
    1: {
        "artifact_setting": "BO1_MODEL_PATH",
        "api_route": "/api/v1/bo1/scenarios/",
        "training_source": "DfT notebook export; detailed source metadata is not embedded.",
        "training_method": "Notebook export",
        "retraining": "Re-export from the BO1 notebook after review; no automated retraining job.",
    },
    2: {
        "artifact_setting": "BO2_MODEL_PATH",
        "api_route": "/api/v1/bo2/hotspots/",
        "training_method": "models.train_artifacts.train_bo2",
        "retraining": "uv run --project . --no-sync python -m models.train_artifacts --bos 2",
    },
    3: {
        "artifact_setting": "BO3_MODEL_PATH",
        "api_route": "/api/v1/bo3/forecast-performance/",
        "training_method": "models.train_artifacts.train_bo3 and train_bo3_sarima",
        "retraining": "uv run --project . --no-sync python -m models.train_artifacts --bos 3",
    },
    4: {
        "artifact_setting": "BO4_MODEL_PATH",
        "api_route": "/api/v1/bo4/clusters/",
        "training_method": "models.train_artifacts.train_bo4",
        "retraining": "uv run --project . --no-sync python -m models.train_artifacts --bos 4",
    },
    5: {
        "artifact_setting": "BO5_MODEL_PATH",
        "api_route": "/api/v1/bo5/attendance-performance/",
        "training_method": "models.train_artifacts.train_bo5",
        "retraining": "uv run --project . --no-sync python -m models.train_artifacts --bos 5",
    },
}

VERSION_PACKAGES = {
    "python_version": "Python",
    "numpy_version": "numpy",
    "pandas_version": "pandas",
    "scikit_learn_version": "scikit-learn",
    "kmodes_version": "kmodes",
    "statsmodels_version": "statsmodels",
    "xgboost_version": "xgboost",
}

QUALITY_CHECKS = {
    1: [
        "DW collision rows are mapped to the artifact's categorical feature schema.",
        "Rows missing required model features are counted as unscored.",
    ],
    2: [
        "Query restricts rows to KSI severities and valid projected-coordinate ranges.",
        "Rows outside DBSCAN eps from any fitted core point are labeled noise.",
    ],
    3: [
        "Holdout uses observed previous-month features and compares predictions with DW actuals.",
        "A complete 12-month holdout is required before metrics are reported.",
    ],
    4: [
        "Vehicle features pass through the saved imputation, encoding, scaling, and PCA pipeline.",
        "Cluster assignments use the saved nearest-neighbor extension.",
    ],
    5: [
        "Page is restricted to the 2024 holdout and uses saved training encoders/statistics.",
        "Actual and predicted non-attendance labels are compared for the selected page.",
    ],
}


def _runtime_version(package: str) -> str:
    if package == "Python":
        return platform.python_version()
    try:
        return version(package)
    except PackageNotFoundError:
        if package == "xgboost":
            try:
                return version("xgboost-cpu")
            except PackageNotFoundError:
                return "not installed"
        return "not installed"


def _compatible_version(name: str, expected: str, actual: str) -> bool:
    if name == "python_version" and expected.count(".") == 1:
        return actual == expected or actual.startswith(expected + ".")
    return expected == actual


def build_mlops_snapshot(
    business_object: int,
    result: dict[str, Any],
    server_processing_ms: float,
    *,
    artifact_setting: str | None = None,
    quality_checks: list[str] | None = None,
) -> dict[str, Any]:
    configuration = MODEL_INFO[business_object]
    artifact_path = Path(
        getattr(settings, artifact_setting or configuration["artifact_setting"])
    )
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    with artifact_path.open("rb") as artifact_file:
        artifact = pickle.load(artifact_file)
    if not isinstance(artifact, dict):
        raise ValueError(f"BO{business_object} artifact must contain a dictionary.")

    metadata = artifact.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"BO{business_object} artifact metadata is invalid.")
    model_name = metadata.get("model_name", artifact.get("algorithm", f"BO{business_object} model"))
    artifact_versions = {
        key: metadata.get(key, artifact.get(key))
        for key in VERSION_PACKAGES
        if metadata.get(key, artifact.get(key)) is not None
    }
    runtime_versions = {
        key: _runtime_version(VERSION_PACKAGES[key])
        for key in artifact_versions
    }
    mismatches = [
        VERSION_PACKAGES[key]
        for key, expected in artifact_versions.items()
        if not _compatible_version(key, str(expected), runtime_versions[key])
    ]
    if artifact_versions:
        compatibility = "Match" if not mismatches else f"Mismatch: {', '.join(mismatches)}"
    else:
        compatibility = "Not recorded in artifact"

    metrics = metadata.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
        for key in (
            "silhouette_hamming",
            "n_clusters",
            "noise_fraction",
            "silhouette_sample",
            "cluster_sample_rows",
        ):
            value = metadata.get(key, artifact.get(key))
            if value is not None:
                metrics[key] = value

    source_rows = result.get("source_rows", 0)
    scored_rows = result.get("scored_rows", result.get("source_rows", 0))
    unscored_rows = result.get("unscored_rows")
    if unscored_rows is None:
        unscored_rows = max(source_rows - scored_rows, 0)
    if not source_rows:
        data_status = "No rows"
    elif unscored_rows:
        data_status = "Review exclusions"
    else:
        data_status = "Query and scoring passed"

    training_source = metadata.get("source", configuration.get("training_source", "Not recorded"))
    training_years = metadata.get("source_years", "Not recorded in artifact")
    trained_at = metadata.get("trained_at_utc", artifact.get("trained_at_utc", "Not recorded"))
    training_parameters = metadata.get(
        "best_parameters",
        metadata.get("notebook_parameters", {"k": artifact.get("k")} if artifact.get("k") else {}),
    )
    if not training_parameters and isinstance(metadata.get("series"), dict):
        series_parameters = {}
        for series_name, series_metadata in metadata["series"].items():
            if isinstance(series_metadata, dict):
                parameters = {
                    key: series_metadata[key]
                    for key in ("order", "seasonal_order")
                    if key in series_metadata
                }
                if parameters:
                    series_parameters[series_name] = parameters
        training_parameters = series_parameters
    artifact_name = artifact_path.name
    source_year_range = (
        f"{min(training_years)}–{max(training_years)}"
        if isinstance(training_years, list) and training_years
        else training_years
    )
    data_checks = list(
        QUALITY_CHECKS[business_object] if quality_checks is None else quality_checks
    )
    data_checks.extend(result.get("data_quality_checks", []))

    return {
        "data": {
            "status": result.get("data_status", data_status),
            "source": result.get("data_source", "Azure DW_RoadSafety (read-only)"),
            "source_rows": source_rows,
            "scored_rows": scored_rows,
            "unscored_rows": unscored_rows,
            "checks": data_checks,
            "writes": "No model output is written back to the DW.",
        },
        "training": {
            "status": "Existing artifact loaded; this test request does not train.",
            "model": model_name,
            "method": configuration["training_method"],
            "training_source": training_source,
            "training_years": source_year_range,
            "trained_at_utc": trained_at,
            "parameters": training_parameters or "Not recorded in artifact",
        },
        "tracking": {
            "status": "Partial",
            "artifact_metrics": metrics or "Not recorded in artifact",
            "this_run_metrics": result.get("performance", "Not returned by this model"),
            "recorded": "Training time, source years, library versions, and available metrics.",
            "missing": "Code revision and immutable training-data snapshot ID are not tracked.",
        },
        "packaging": {
            "status": "Artifact present",
            "file": artifact_name,
            "size_bytes": artifact_path.stat().st_size,
            "runtime_compatibility": compatibility,
            "training_library_versions": artifact_versions or "Not recorded in artifact",
            "runtime_library_versions": runtime_versions or "Unavailable",
        },
        "deployment": {
            "status": "Local Django service",
            "test_route": f"/test/{business_object}/ and /test/run/{business_object}/",
            "json_api": configuration["api_route"],
            "test_runner_access": "DEBUG mode and loopback only",
            "power_bi": "Compact model summaries are available from the authenticated cache endpoints.",
        },
        "monitoring": {
            "status": "Basic",
            "server_processing_ms": round(server_processing_ms, 1),
            "client_response_time": "Shown by the test page.",
            "errors": "Returned by the local test runner and recorded in server logs.",
        },
        "drift": {
            "status": "Not implemented",
            "detail": "No training-reference drift score, threshold, or alert is currently configured.",
        },
        "retraining": {
            "status": "Manual only; not triggered by this test request.",
            "command": configuration["retraining"],
            "approval": "No automatic promotion; retraining and deployment still require human review.",
        },
    }
