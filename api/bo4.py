from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from django.conf import settings

from api.warehouse import read_warehouse
from models.train_artifacts import BO4_SQL


SQL = BO4_SQL.rstrip() + """
ORDER BY v.collision_index, v.vehicle_reference
OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
"""


def score_bo4_page(
    page: int,
    page_size: int,
    from_year: int,
    to_year: int,
    summary_only: bool = False,
    source: str = "azure",
) -> dict[str, Any]:
    path = Path(settings.BO4_MODEL_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"BO4 Ward CAH artifact not found: {path}")
    with path.open("rb") as artifact_file:
        artifact = pickle.load(artifact_file)
    if (
        not isinstance(artifact, dict)
        or not callable(getattr(artifact.get("preprocessor"), "transform", None))
        or not callable(getattr(artifact.get("assignment_model"), "predict", None))
        or not isinstance(artifact.get("metadata"), dict)
    ):
        raise ValueError("Invalid BO4 Ward CAH artifact.")

    query = SQL.replace("d.year BETWEEN 2020 AND 2024", "d.year BETWEEN ? AND ?")
    rows = read_warehouse(
        query,
        (from_year, to_year, (page - 1) * page_size, page_size + 1),
        source=source,
    )
    has_more = len(rows) > page_size
    rows = rows.iloc[:page_size].copy()
    if not rows.empty:
        raw_features = rows.drop(columns=["collision_index", "vehicle_reference", "severity_code"])
        scores = artifact["preprocessor"].transform(raw_features)
        rows["cluster_id"] = artifact["assignment_model"].predict(scores).astype(int)
    else:
        rows["cluster_id"] = []

    cluster_counts = rows["cluster_id"].value_counts().sort_index()
    metadata = artifact["metadata"]
    results = (
        rows.groupby(["collision_year", "cluster_id"], as_index=False, dropna=False)
        .size()
        .rename(columns={"size": "vehicle_count"})
        .to_dict(orient="records")
        if summary_only
        else rows[
            ["collision_index", "vehicle_reference", "collision_year", "cluster_id"]
        ].to_dict(orient="records")
    )
    return {
        "algorithm": "Ward CAH K=4 (nearest-neighbor assignment)",
        "from_year": from_year,
        "to_year": to_year,
        "page": page,
        "page_size": page_size,
        "source_rows": len(rows),
        "scored_rows": len(rows),
        "next_page": page + 1 if has_more else None,
        "performance": {
            "clusters_on_page": int(len(cluster_counts)),
            "cluster_counts": {str(int(cluster)): int(count) for cluster, count in cluster_counts.items()},
            "training_silhouette_sample": metadata["silhouette_sample"],
            "training_sample_rows": metadata["cluster_sample_rows"],
            "assignment_rule": "Nearest-neighbor extension of the fitted CAH sample labels.",
        },
        "results": results,
    }
