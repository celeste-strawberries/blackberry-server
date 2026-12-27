import json
import os
from contextlib import closing

import pandas as pd
import pyodbc
from django.conf import settings

from models.score_bo1_kmodes import FEATURES, score_bo1_kmodes


def _odbc_value(value: str) -> str:
    return "{" + value.replace("}", "}}") + "}"


def _connection_string(source: str = "azure") -> str:
    if source == "local":
        parts = [
            f"DRIVER={_odbc_value(settings.LOCAL_SQL_DRIVER)}",
            f"SERVER={_odbc_value(settings.LOCAL_SQL_HOST)}",
            f"DATABASE={_odbc_value(settings.LOCAL_SQL_DATABASE)}",
            "Trusted_Connection=yes",
            "Encrypt=yes",
            "TrustServerCertificate=yes",
            f"Connection Timeout={settings.LOCAL_SQL_TIMEOUT}",
        ]
        return ";".join(parts) + ";"
    if source != "azure":
        raise ValueError(f"Unsupported BO1 SQL source: {source}")

    host = settings.AZURE_SQL_HOST
    server = host if host.startswith("tcp:") else f"tcp:{host},1433"
    parts = [
        f"DRIVER={_odbc_value(settings.AZURE_SQL_DRIVER)}",
        f"SERVER={_odbc_value(server)}",
        f"DATABASE={_odbc_value(settings.AZURE_SQL_DATABASE)}",
        "Encrypt=yes",
        "TrustServerCertificate=no",
        f"Connection Timeout={settings.AZURE_SQL_TIMEOUT}",
    ]
    auth_mode = settings.AZURE_SQL_AUTH_MODE
    if auth_mode == "SqlPassword":
        if not settings.AZURE_SQL_USERNAME or not settings.AZURE_SQL_PASSWORD:
            raise RuntimeError("SQL password authentication requires AZURE_SQL_USERNAME and AZURE_SQL_PASSWORD.")
        parts.extend(
            [
                f"UID={_odbc_value(settings.AZURE_SQL_USERNAME)}",
                f"PWD={_odbc_value(settings.AZURE_SQL_PASSWORD)}",
            ]
        )
    elif auth_mode in {"ActiveDirectoryIntegrated", "ActiveDirectoryMsi"}:
        parts.append(f"Authentication={auth_mode}")
    elif auth_mode == "ActiveDirectoryServicePrincipal":
        if not settings.AZURE_SQL_USERNAME or not settings.AZURE_SQL_PASSWORD:
            raise RuntimeError(
                "Service principal authentication requires the client ID in AZURE_SQL_USERNAME "
                "and client secret in AZURE_SQL_PASSWORD."
            )
        parts.extend(
            [
                f"Authentication={auth_mode}",
                f"UID={_odbc_value(settings.AZURE_SQL_USERNAME)}",
                f"PWD={_odbc_value(settings.AZURE_SQL_PASSWORD)}",
            ]
        )
    else:
        raise RuntimeError(f"Unsupported AZURE_SQL_AUTH_MODE: {auth_mode}")
    return ";".join(parts) + ";"


def _query_rows(
    page: int,
    page_size: int,
    from_year: int,
    to_year: int | None,
    source: str = "azure",
) -> tuple[list[tuple], list[str]]:
    predicates = ["d.year >= ?"]
    parameters: list[int] = [from_year]
    if to_year is not None:
        predicates.append("d.year <= ?")
        parameters.append(to_year)

    sql = f"""
        SELECT
            f.collision_index,
            f.time_key,
            f.location_key,
            f.conditions_key,
            f.severity_key,
            d.month,
            d.day_of_week,
            t.hour,
            c.light_conditions,
            c.weather_conditions,
            c.road_surface_conditions,
            l.urban_or_rural_area,
            s.severity_code
        FROM dbo.Fact_Collision AS f
        INNER JOIN dbo.Dim_Time AS t ON f.time_key = t.time_key
        INNER JOIN dbo.Dim_Date AS d ON t.date_key = d.date_key
        INNER JOIN dbo.Dim_Location AS l ON f.location_key = l.location_key
        INNER JOIN dbo.Dim_Conditions AS c ON f.conditions_key = c.conditions_key
        INNER JOIN dbo.Dim_Severity AS s ON f.severity_key = s.severity_key
        WHERE {" AND ".join(predicates)}
        ORDER BY f.collision_index
        OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
    """
    parameters.extend([(page - 1) * page_size, page_size + 1])

    timeout = settings.LOCAL_SQL_TIMEOUT if source == "local" else settings.AZURE_SQL_TIMEOUT
    with closing(pyodbc.connect(_connection_string(source), timeout=timeout)) as connection:
        with closing(connection.cursor()) as cursor:
            cursor.execute(sql, *parameters)
            columns = [column[0] for column in cursor.description]
            return [tuple(row) for row in cursor.fetchall()], columns


def score_bo1_page(
    page: int,
    page_size: int,
    from_year: int,
    to_year: int | None,
    summary_only: bool = False,
    source: str = "azure",
) -> dict:
    rows, columns = _query_rows(page, page_size, from_year, to_year, source=source)
    has_more = len(rows) > page_size
    rows = rows[:page_size]
    raw = pd.DataFrame.from_records(rows, columns=columns)
    scored = score_bo1_kmodes(raw, settings.BO1_MODEL_PATH)
    next_page = page + 1 if has_more else None
    scenario_counts = scored["scenario_name"].value_counts().sort_index()
    results = (
        scored.groupby(
            ["time_key", "kmodes_cluster", "scenario_name"],
            as_index=False,
            dropna=False,
        )
        .size()
        .rename(columns={"size": "collision_count"})
        .to_dict(orient="records")
        if summary_only
        else json.loads(scored.to_json(orient="records"))
    )
    return {
        "algorithm": "K-Modes",
        "k": 3,
        "features": FEATURES,
        "from_year": from_year,
        "to_year": to_year,
        "page": page,
        "page_size": page_size,
        "source_rows": len(rows),
        "scored_rows": len(scored),
        "unscored_rows": len(rows) - len(scored),
        "next_page": next_page,
        "performance": {
            "scenario_counts": {str(name): int(count) for name, count in scenario_counts.items()},
            "cluster_count_on_page": int(scored["kmodes_cluster"].nunique()),
        },
        "results": results,
    }
