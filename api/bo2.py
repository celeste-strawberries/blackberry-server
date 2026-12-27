from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from django.conf import settings
from sklearn.neighbors import NearestNeighbors

from api.warehouse import read_warehouse


SQL = """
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
WHERE d.year BETWEEN ? AND ?
  AND s.severity_code IN ('1', '2')
  AND f.location_easting_osgr BETWEEN 0 AND 700000
  AND f.location_northing_osgr BETWEEN 0 AND 1300000
ORDER BY f.collision_index
OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
"""


@lru_cache(maxsize=4)
def _load_index(model_path: str) -> tuple[dict[str, Any], NearestNeighbors, np.ndarray]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"BO2 DBSCAN artifact not found: {path}")
    with path.open("rb") as artifact_file:
        artifact = pickle.load(artifact_file)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("Invalid BO2 DBSCAN artifact.")

    model = artifact["model"]
    if not all(hasattr(model, name) for name in ("components_", "core_sample_indices_", "labels_", "eps")):
        raise ValueError("BO2 artifact does not contain a fitted DBSCAN estimator.")
    core_points = np.asarray(getattr(model, "components_", []), dtype=float)
    core_indices = np.asarray(getattr(model, "core_sample_indices_", []), dtype=int)
    labels = np.asarray(getattr(model, "labels_", []), dtype=int)
    if core_points.ndim != 2 or core_points.shape[1] != 2 or not len(core_points):
        raise ValueError("BO2 DBSCAN artifact has no usable core points.")
    if len(core_indices) != len(core_points) or len(labels) <= (core_indices.max() if len(core_indices) else -1):
        raise ValueError("BO2 DBSCAN artifact has inconsistent core-point labels.")
    core_labels = labels[core_indices]
    index = NearestNeighbors(n_neighbors=1, algorithm="kd_tree", n_jobs=-1).fit(core_points)
    return artifact, index, core_labels


def score_bo2_page(
    page: int,
    page_size: int,
    from_year: int,
    to_year: int,
    summary_only: bool = False,
    source: str = "azure",
) -> dict[str, Any]:
    artifact, index, core_labels = _load_index(str(settings.BO2_MODEL_PATH))
    rows = read_warehouse(
        SQL,
        (from_year, to_year, (page - 1) * page_size, page_size + 1),
        source=source,
    )
    has_more = len(rows) > page_size
    rows = rows.iloc[:page_size].copy()
    points = rows[["location_easting_osgr", "location_northing_osgr"]].to_numpy(dtype=float) / 1000.0

    if len(points):
        distances, indices = index.kneighbors(points, return_distance=True)
        assigned = np.where(distances[:, 0] <= float(artifact["model"].eps), core_labels[indices[:, 0]], -1)
        rows["cluster_id"] = assigned.astype(int)
        rows["nearest_core_distance_km"] = distances[:, 0].astype(float)
    else:
        rows["cluster_id"] = np.array([], dtype=int)
        rows["nearest_core_distance_km"] = np.array([], dtype=float)

    cluster_counts = rows.loc[rows["cluster_id"] >= 0, "cluster_id"].value_counts().sort_index()
    noise_rows = int((rows["cluster_id"] == -1).sum())
    metadata = artifact["metadata"]
    results = (
        rows.groupby(["collision_year", "cluster_id"], as_index=False, dropna=False)
        .size()
        .rename(columns={"size": "collision_count"})
        .to_dict(orient="records")
        if summary_only
        else rows[
            [
                "collision_index",
                "collision_year",
                "severity_code",
                "cluster_id",
                "nearest_core_distance_km",
            ]
        ].to_dict(orient="records")
    )
    return {
        "algorithm": "DBSCAN (nearest-core assignment)",
        "from_year": from_year,
        "to_year": to_year,
        "page": page,
        "page_size": page_size,
        "source_rows": len(rows),
        "scored_rows": len(rows),
        "next_page": page + 1 if has_more else None,
        "performance": {
            "clusters_on_page": int(len(cluster_counts)),
            "noise_rows_on_page": noise_rows,
            "noise_fraction_on_page": noise_rows / len(rows) if len(rows) else 0.0,
            "cluster_counts": {str(int(cluster)): int(count) for cluster, count in cluster_counts.items()},
            "training_points": metadata["n_training_points"],
            "training_clusters": metadata["n_clusters"],
            "training_noise_fraction": metadata["noise_fraction"],
            "assignment_rule": "Nearest fitted DBSCAN core point within eps; otherwise noise.",
        },
        "results": results,
    }
