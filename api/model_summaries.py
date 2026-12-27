from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from django.conf import settings
from django.core.cache import cache

from api.bo1 import score_bo1_page
from api.bo2 import score_bo2_page
from api.bo3 import score_bo3_holdout
from api.bo4 import score_bo4_page
from api.bo5 import score_bo5_holdout_page


SUMMARY_SCHEMA_VERSION = 1


def summary_cache_key(
    business_object: int, from_year: int | None = None, to_year: int | None = None
) -> str:
    if business_object in {1, 2, 4}:
        if from_year is None or to_year is None:
            raise ValueError(f"BO{business_object} summaries require a year range.")
        return f"model-summary-v{SUMMARY_SCHEMA_VERSION}:bo{business_object}:{from_year}:{to_year}"
    if business_object in {3, 5}:
        return f"model-summary-v{SUMMARY_SCHEMA_VERSION}:bo{business_object}:holdout"
    raise ValueError(f"Unsupported business object: {business_object}.")


def get_model_summary(
    business_object: int, from_year: int | None = None, to_year: int | None = None
) -> dict[str, Any] | None:
    result = cache.get(summary_cache_key(business_object, from_year, to_year))
    return result if isinstance(result, dict) else None


def build_model_insight_metadata(
    summary: dict[str, Any], mlops_snapshot: dict[str, Any]
) -> dict[str, Any]:
    business_object = int(summary["business_object"])
    algorithm = str(summary["algorithm"])
    source_rows = int(summary["source_rows"])
    scored_rows = int(summary["scored_rows"])
    performance = summary["performance"]
    training = mlops_snapshot["training"]
    artifact_metrics = mlops_snapshot["tracking"]["artifact_metrics"]

    if business_object == 1:
        cluster_count = int(performance["cluster_count"])
        description = (
            f"{scored_rows:,} of {source_rows:,} collisions were assigned to "
            f"{cluster_count:,} K-Modes scenarios. These groups describe observed "
            "patterns, not future collision predictions."
        )
    elif business_object == 2:
        clusters = int(performance["clusters"])
        noise_rows = int(performance["noise_rows"])
        noise_fraction = float(performance["noise_fraction"])
        description = (
            f"{scored_rows:,} KSI collisions were assigned to {clusters:,} DBSCAN "
            f"clusters; {noise_rows:,} ({noise_fraction:.1%}) are noise without a "
            "qualifying core point. Assignments are not a risk score."
        )
    elif business_object == 3:
        holdout_year = performance.get("holdout_year")
        if holdout_year is None:
            holdout_year = summary["results"][0]["month"][:4]
        holdout_year = int(holdout_year)
        rmse = float(performance["rmse"])
        baseline_rmse = float(performance["rolling_mean_baseline_rmse"])
        description = (
            f"On the {holdout_year} monthly holdout, Extra Trees RMSE was {rmse:.2f} "
            f"adjusted KSI versus {baseline_rmse:.2f} for the rolling-mean baseline. "
            "This is a holdout evaluation, not a future forecast."
        )
    elif business_object == 4:
        clusters = int(performance["clusters"])
        silhouette = float(performance["training_silhouette_sample"])
        description = (
            f"{scored_rows:,} of {source_rows:,} vehicle records were assigned to "
            f"{clusters:,} Ward clusters. The training-sample silhouette was "
            f"{silhouette:.3f}; current records use the saved nearest-neighbor "
            "assignment extension."
        )
    elif business_object == 5:
        holdout_year = int(performance["holdout_year"])
        accuracy = float(performance["accuracy"])
        precision = float(performance["precision_not_attended"])
        recall = float(performance["recall_not_attended"])
        f1 = float(performance["f1_not_attended"])
        description = (
            f"On the {holdout_year} holdout, accuracy was {accuracy:.1%}, precision "
            f"{precision:.1%}, recall {recall:.1%}, and F1 {f1:.1%} for predicting "
            "non-attendance. Page metrics use the selected DW rows."
        )
    else:
        raise ValueError(f"Unsupported business object: {business_object}.")

    score_metric = {
        1: ("Hamming silhouette", "silhouette_hamming"),
        2: ("Training noise fraction", "noise_fraction"),
        3: ("Notebook holdout RMSE", "holdout_rmse"),
        4: ("Training silhouette", "silhouette_sample"),
        5: ("Notebook holdout ROC AUC", "holdout_auc"),
    }[business_object]
    score_name, score_key = score_metric
    score_value = float(artifact_metrics[score_key])
    if business_object == 2:
        notebook_score_text = (
            f"{score_name}: {score_value:.1%} "
            "(diagnostic, not a standalone quality score)."
        )
    elif business_object == 3:
        notebook_score_text = f"{score_name}: {score_value:.1f} (lower is better)."
    elif business_object == 5:
        notebook_score_text = f"{score_name}: {score_value:.3f} (higher is better)."
    else:
        notebook_score_text = f"{score_name}: {score_value:.3f} (higher is better)."

    parameters = training["parameters"]
    if isinstance(parameters, dict):
        parameter_text = ", ".join(
            f"{name}={value}" for name, value in sorted(parameters.items())
        )
    else:
        parameter_text = str(parameters)
    trained_at = str(training["trained_at_utc"]).split("T", maxsplit=1)[0]
    training_details = (
        f"{training['model']} | Method: {training['method']} | "
        f"Source: {training['training_source']} | Years: {training['training_years']} | "
        f"Trained: {trained_at} | Parameters: {parameter_text}"
    )

    return {
        "business_object": business_object,
        "algorithm": algorithm,
        "page_title": f"BO{business_object} · {algorithm}",
        "description": description,
        "notebook_score_text": notebook_score_text,
        "training_details": training_details,
        "source_rows": source_rows,
        "scored_rows": scored_rows,
        "unscored_rows": int(summary["unscored_rows"]),
        "cache_updated_at": str(summary["cache"]["updated_at"]),
    }


def _merge_count_rows(
    grouped: dict[tuple[Any, ...], dict[str, Any]],
    rows: list[dict[str, Any]],
    key_fields: tuple[str, ...],
    sum_fields: tuple[str, ...],
) -> None:
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = dict(row)
            continue
        for field in sum_fields:
            existing[field] += row[field]


def _finish_summary(
    business_object: int,
    algorithm: str,
    source_rows: int,
    scored_rows: int,
    unscored_rows: int,
    results: list[dict[str, Any]],
    performance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "algorithm": algorithm,
        "business_object": business_object,
        "source_rows": source_rows,
        "scored_rows": scored_rows,
        "unscored_rows": unscored_rows,
        "performance": performance,
        "results": results,
        "cache": {
            "status": "refreshed",
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
    }


def _refresh_paged_summary(
    business_object: int,
    from_year: int,
    to_year: int,
    progress_callback: Callable[[str], None] | None = None,
    sql_source: str = "azure",
) -> dict[str, Any]:
    page_size = settings.MAX_PAGE_SIZE
    group_fields, sum_fields = {
        1: (
            ("time_key", "kmodes_cluster", "scenario_name"),
            ("collision_count",),
        ),
        2: (("collision_year", "cluster_id"), ("collision_count",)),
        4: (("collision_year", "cluster_id"), ("vehicle_count",)),
    }[business_object]
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    source_rows = 0
    scored_rows = 0
    unscored_rows = 0
    performance: dict[str, Any] = {}
    page = 1

    while True:
        if business_object == 1:
            result = score_bo1_page(
                page,
                page_size,
                from_year,
                to_year,
                summary_only=True,
                source=sql_source,
            )
        elif business_object == 2:
            result = score_bo2_page(
                page,
                page_size,
                from_year,
                to_year,
                summary_only=True,
                source=sql_source,
            )
        else:
            result = score_bo4_page(
                page,
                page_size,
                from_year,
                to_year,
                summary_only=True,
                source=sql_source,
            )

        source_rows += int(result["source_rows"])
        scored_rows += int(result["scored_rows"])
        unscored_rows += int(result.get("unscored_rows", 0))
        if page == 1:
            performance = dict(result.get("performance", {}))
        _merge_count_rows(grouped, result["results"], group_fields, sum_fields)
        if progress_callback is not None:
            progress_callback(
                f"page {page} complete: {result['source_rows']:,} rows "
                f"({result['scored_rows']:,} scored); {source_rows:,} source rows total."
            )
        next_page = result.get("next_page")
        if next_page is None:
            break
        page = int(next_page)

    results = sorted(
        grouped.values(),
        key=lambda row: tuple(row[field] for field in group_fields),
    )

    if business_object == 1:
        scenario_counts: dict[str, int] = {}
        for row in results:
            scenario = str(row["scenario_name"])
            scenario_counts[scenario] = scenario_counts.get(scenario, 0) + int(
                row["collision_count"]
            )
        performance = {
            "scenario_counts": dict(sorted(scenario_counts.items())),
            "cluster_count": len({row["kmodes_cluster"] for row in results}),
        }
        algorithm = "K-Modes"
    elif business_object == 2:
        for row in results:
            cluster = int(row["cluster_id"])
            row["cluster_label"] = "Noise (-1)" if cluster == -1 else f"Cluster {cluster}"
        cluster_counts: dict[str, int] = {}
        for row in results:
            cluster = int(row["cluster_id"])
            cluster_counts[str(cluster)] = cluster_counts.get(str(cluster), 0) + int(
                row["collision_count"]
            )
        noise_rows = cluster_counts.get("-1", 0)
        performance.update(
            {
                "clusters": len([cluster for cluster in cluster_counts if cluster != "-1"]),
                "noise_rows": noise_rows,
                "noise_fraction": noise_rows / scored_rows if scored_rows else 0.0,
                "cluster_counts": cluster_counts,
            }
        )
        algorithm = "DBSCAN (nearest-core assignment)"
    else:
        cluster_counts = {}
        for row in results:
            cluster = str(int(row["cluster_id"]))
            cluster_counts[cluster] = cluster_counts.get(cluster, 0) + int(row["vehicle_count"])
            row["training_silhouette_sample"] = performance["training_silhouette_sample"]
        performance.update({"cluster_counts": cluster_counts, "clusters": len(cluster_counts)})
        algorithm = "Ward CAH K=4 (nearest-neighbor assignment)"

    return _finish_summary(
        business_object,
        algorithm,
        source_rows,
        scored_rows,
        unscored_rows,
        results,
        performance,
    )


def _refresh_bo5_summary(
    progress_callback: Callable[[str], None] | None = None,
    sql_source: str = "azure",
) -> dict[str, Any]:
    page_size = settings.MAX_PAGE_SIZE
    key_fields = ("police_force",)
    sum_fields = (
        "actual_not_attended",
        "predicted_not_attended",
        "holdout_count",
        "correct_count",
        "true_positive_count",
    )
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    source_rows = 0
    scored_rows = 0
    page = 1
    while True:
        result = score_bo5_holdout_page(
            page, page_size, summary_only=True, source=sql_source
        )
        source_rows += int(result["source_rows"])
        scored_rows += int(result["scored_rows"])
        _merge_count_rows(grouped, result["results"], key_fields, sum_fields)
        if progress_callback is not None:
            progress_callback(
                f"page {page} complete: {result['source_rows']:,} rows "
                f"scored; {source_rows:,} source rows total."
            )
        next_page = result.get("next_page")
        if next_page is None:
            break
        page = int(next_page)

    results = sorted(grouped.values(), key=lambda row: str(row["police_force"]))
    actual_positive = sum(int(row["actual_not_attended"]) for row in results)
    predicted_positive = sum(int(row["predicted_not_attended"]) for row in results)
    true_positive = sum(int(row["true_positive_count"]) for row in results)
    correct = sum(int(row["correct_count"]) for row in results)
    accuracy = correct / scored_rows if scored_rows else 0.0
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / actual_positive if actual_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return _finish_summary(
        5,
        "Tuned XGBoost attendance classifier",
        source_rows,
        scored_rows,
        0,
        results,
        {
            "holdout_year": 2024,
            "accuracy": accuracy,
            "precision_not_attended": precision,
            "recall_not_attended": recall,
            "f1_not_attended": f1,
            "notebook_balanced_holdout_auc": "See training artifact; not recalculated from grouped chart rows.",
        },
    )


def refresh_model_summary(
    business_object: int,
    from_year: int | None = None,
    to_year: int | None = None,
    progress_callback: Callable[[str], None] | None = None,
    sql_source: str = "azure",
) -> dict[str, Any]:
    key = summary_cache_key(business_object, from_year, to_year)
    if business_object in {1, 2, 4}:
        if from_year is None or to_year is None:
            raise ValueError(f"BO{business_object} summaries require a year range.")
        summary = _refresh_paged_summary(
            business_object,
            from_year,
            to_year,
            progress_callback,
            sql_source=sql_source,
        )
    elif business_object == 3:
        result = score_bo3_holdout(source=sql_source)
        summary = _finish_summary(
            3,
            result["algorithm"],
            int(result["source_rows"]),
            int(result["scored_rows"]),
            0,
            result["results"],
            result["performance"],
        )
    elif business_object == 5:
        summary = _refresh_bo5_summary(progress_callback, sql_source)
    else:
        raise ValueError(f"Unsupported business object: {business_object}.")

    cache.set(key, summary, timeout=None)
    return summary
