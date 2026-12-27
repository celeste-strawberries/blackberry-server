import logging
from collections.abc import Callable
from datetime import date
from functools import wraps
from ipaddress import ip_address
from time import perf_counter
from typing import Any

from django.conf import settings
from django.contrib.auth.views import redirect_to_login
from django.core.exceptions import ImproperlyConfigured, PermissionDenied
from django.http import Http404, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_protect
from django.views.decorators.http import require_GET, require_POST
import pyodbc

from api.authentication import is_authorized
from api.bo1 import score_bo1_page
from api.bo2 import score_bo2_page
from api.bo3 import forecast_bo3_sarima, score_bo3_holdout
from api.bo4 import score_bo4_page
from api.bo5 import score_bo5_holdout_page
from api.mlops import build_mlops_snapshot
from api.model_summaries import (
    build_model_insight_metadata,
    get_model_summary,
    refresh_model_summary,
)


logger = logging.getLogger(__name__)

MLOPS_OPERATORS_GROUP = "MLOps Operators"

MODEL_PAGE_CONFIGS = {
    1: {
        "title": "BO1 · Scenario segmentation",
        "menu_label": "BO1 · Scenarios",
        "description": "K-Modes collision scenarios",
        "menu_description": "Collision scenario groups",
        "has_year_filters": True,
    },
    2: {
        "title": "BO2 · Geographic hotspots",
        "menu_label": "BO2 · Hotspots",
        "description": "DBSCAN KSI hotspot assignments",
        "menu_description": "KSI collision hotspots",
        "has_year_filters": True,
    },
    3: {
        "title": "BO3 · Monthly KSI forecast",
        "menu_label": "BO3 · KSI forecast",
        "description": "2024 one-step holdout: prediction vs. actual",
        "menu_description": "Monthly KSI forecast",
        "has_year_filters": False,
    },
    4: {
        "title": "BO4 · Vehicle profiles",
        "menu_label": "BO4 · Vehicle profiles",
        "description": "Ward CAH vehicle cluster assignments",
        "menu_description": "Vehicle profile clusters",
        "has_year_filters": True,
    },
    5: {
        "title": "BO5 · Attendance classifier",
        "menu_label": "BO5 · Attendance",
        "description": "2024 holdout page: prediction vs. actual",
        "menu_description": "Police attendance classifier",
        "has_year_filters": False,
    },
}


def _model_ops_required(view_func: Callable[..., HttpResponse]) -> Callable[..., HttpResponse]:
    @wraps(view_func)
    def wrapped(request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        if settings.DEBUG:
            try:
                is_local = ip_address(request.META.get("REMOTE_ADDR", "")).is_loopback
            except ValueError:
                is_local = False
            if not is_local:
                raise Http404
        else:
            if not request.user.is_authenticated:
                return redirect_to_login(request.get_full_path(), settings.LOGIN_URL)
            if not request.user.groups.filter(name=MLOPS_OPERATORS_GROUP).exists():
                raise PermissionDenied
        return view_func(request, *args, **kwargs)

    return wrapped


@_model_ops_required
@require_GET
def model_test_request(request: HttpRequest, business_object: int) -> JsonResponse:
    if business_object in {1, 2, 4}:
        try:
            page = _query_integer(request, "page", 1, 1, 1_000_000)
            page_size = _query_integer(request, "page_size", 100, 1, settings.MAX_PAGE_SIZE)
            from_year = _query_integer(request, "from_year", 2020, 1900, 2100)
            to_year = _query_integer(request, "to_year", date.today().year, from_year, 2100)
        except ValueError as error:
            return JsonResponse({"detail": str(error)}, status=400)
        if business_object == 1:
            operation = lambda: score_bo1_page(page, page_size, from_year, to_year)
        elif business_object == 2:
            operation = lambda: score_bo2_page(page, page_size, from_year, to_year)
        else:
            operation = lambda: score_bo4_page(page, page_size, from_year, to_year)
    elif business_object == 3:
        operation = score_bo3_holdout
    elif business_object == 5:
        try:
            page = _query_integer(request, "page", 1, 1, 1_000_000)
            page_size = _query_integer(request, "page_size", 100, 1, settings.MAX_PAGE_SIZE)
        except ValueError as error:
            return JsonResponse({"detail": str(error)}, status=400)
        operation = lambda: score_bo5_holdout_page(page, page_size)
    else:
        raise Http404
    return _run_model_request(
        request,
        business_object,
        operation,
        authorized=True,
        include_error_details=True,
        include_mlops=True,
    )


@_model_ops_required
@require_GET
def model_sarima_page(request: HttpRequest) -> HttpResponse:
    initial_result = {
        "data_status": "Model artifact available; forecast not yet run",
        "data_source": "Saved monthly history in the BO3 SARIMA artifact",
        "source_rows": 0,
        "scored_rows": 0,
        "unscored_rows": 0,
        "data_quality_checks": [
            "The artifact records monthly training history and holdout metrics.",
            "Runtime statsmodels compatibility is checked before forecasting.",
        ],
    }
    initial_mlops = None
    initial_error = None
    try:
        initial_mlops = build_mlops_snapshot(
            3,
            initial_result,
            0.0,
            artifact_setting="BO3_SARIMA_MODEL_PATH",
            quality_checks=[],
        )
        initial_mlops["training"]["method"] = "models.train_artifacts.train_bo3_sarima"
        initial_mlops["deployment"]["test_route"] = (
            "/test/3/sarima/ and /test/run/3/sarima/"
        )
        initial_mlops["deployment"]["json_api"] = "/api/v1/bo3/sarima-forecast/"
    except FileNotFoundError as error:
        initial_error = str(error)

    return render(
        request,
        "api/model_test.html",
        {
            "business_object": 3,
            "title": "BO3 · SARIMA forecast",
            "description": "Seasonal ARIMA forecasts for monthly KSI and collision counts.",
            "has_year_filters": False,
            "current_year": date.today().year,
            "max_page_size": settings.MAX_PAGE_SIZE,
            "is_dashboard": False,
            "is_sarima": True,
            "initial_mlops_error": initial_error,
            "nav_pages": [
                {"business_object": number, **page_configuration}
                for number, page_configuration in MODEL_PAGE_CONFIGS.items()
            ],
            "page_config": {
                "business_object": 3,
                "has_year_filters": False,
                "model_kind": "sarima",
                "initial_mlops": initial_mlops,
            },
        },
    )


@_model_ops_required
@require_GET
def model_sarima_request(request: HttpRequest) -> JsonResponse:
    return _run_model_request(
        request,
        3,
        forecast_bo3_sarima,
        authorized=True,
        include_error_details=True,
        include_mlops=True,
        mlops_artifact_setting="BO3_SARIMA_MODEL_PATH",
        mlops_quality_checks=[],
    )


@require_GET
def healthz(request: HttpRequest) -> JsonResponse:
    return JsonResponse({"status": "ok", "service": "blackberry-server"})


@_model_ops_required
@require_GET
def model_test_dashboard(request: HttpRequest) -> HttpResponse:
    model_cards = []
    model_artifacts = []
    for business_object, configuration in MODEL_PAGE_CONFIGS.items():
        model_artifacts.append((business_object, configuration, None))
        if business_object == 3:
            model_artifacts.append(
                (
                    3,
                    {
                        "menu_label": "BO3 · SARIMA forecast",
                        "description": "12-month KSI and collision forecasts",
                        "details_url": "/test/3/sarima/",
                        "run_url": "/test/3/sarima/?run=1",
                        "run_label": "Run forecast",
                        "run_aria_label": "Run BO3 SARIMA forecast",
                    },
                    "BO3_SARIMA_MODEL_PATH",
                )
            )

    for business_object, configuration, artifact_setting in model_artifacts:
        try:
            if artifact_setting is None:
                lifecycle = build_mlops_snapshot(business_object, {}, 0.0)
            else:
                lifecycle = build_mlops_snapshot(
                    business_object, {}, 0.0, artifact_setting=artifact_setting
                )
        except FileNotFoundError:
            model_cards.append(
                {
                    **configuration,
                    "business_object": business_object,
                    "model_name": "Model metadata unavailable",
                    "artifact_name": "Configured artifact is missing",
                    "artifact_status": "Missing",
                    "compatibility": "Not checked",
                    "ready": False,
                }
            )
            continue

        packaging = lifecycle["packaging"]
        compatibility = packaging["runtime_compatibility"]
        ready = packaging["status"] == "Artifact present" and compatibility == "Match"
        model_cards.append(
            {
                **configuration,
                "business_object": business_object,
                "model_name": lifecycle["training"]["model"],
                "artifact_name": packaging["file"],
                "artifact_status": packaging["status"],
                "compatibility": compatibility,
                "ready": ready,
            }
        )

    return render(
        request,
        "api/model_dashboard.html",
        {
            "is_dashboard": True,
            "business_object": None,
            "nav_pages": [
                {"business_object": number, **configuration}
                for number, configuration in MODEL_PAGE_CONFIGS.items()
            ],
            "model_cards": model_cards,
            "ready_count": sum(card["ready"] for card in model_cards),
            "model_count": len(model_cards),
        },
    )


def _query_integer(request: HttpRequest, name: str, default: int, minimum: int, maximum: int) -> int:
    raw_value = request.GET.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def _authorization_error(
    request: HttpRequest, business_object: int | str
) -> JsonResponse | None:
    try:
        if not is_authorized(request.headers.get("Authorization", "")):
            response = JsonResponse({"detail": "Valid Basic authentication is required."}, status=401)
            if request.headers.get("X-Requested-With") != "XMLHttpRequest":
                response["WWW-Authenticate"] = 'Basic realm="blackberry-server"'
            return response
    except ImproperlyConfigured:
        context = (
            f"BO{business_object}"
            if isinstance(business_object, int)
            else business_object
        )
        logger.exception("%s API authentication is not configured.", context)
        return JsonResponse({"detail": "API authentication is not configured."}, status=503)
    return None


def _run_model_request(
    request: HttpRequest,
    business_object: int,
    operation: Callable[[], dict[str, Any]],
    authorized: bool = False,
    include_error_details: bool = False,
    include_mlops: bool = False,
    *,
    mlops_artifact_setting: str | None = None,
    mlops_quality_checks: list[str] | None = None,
) -> JsonResponse:
    if not authorized:
        auth_error = _authorization_error(request, business_object)
        if auth_error is not None:
            return auth_error
    try:
        started_at = perf_counter()
        result = operation()
        if include_mlops:
            if mlops_artifact_setting is None:
                lifecycle = build_mlops_snapshot(business_object, result.copy(), 0.0)
            else:
                lifecycle = build_mlops_snapshot(
                    business_object,
                    result.copy(),
                    0.0,
                    artifact_setting=mlops_artifact_setting,
                    quality_checks=mlops_quality_checks,
                )
            lifecycle["monitoring"]["server_processing_ms"] = round(
                (perf_counter() - started_at) * 1000, 1
            )
            result["mlops"] = lifecycle
        return JsonResponse(result)
    except pyodbc.Error as error:
        logger.exception("Warehouse SQL query failed while scoring BO%s rows.", business_object)
        detail = f"Warehouse SQL query failed: {error}" if include_error_details else "Warehouse SQL query failed."
        return JsonResponse({"detail": detail}, status=503)
    except FileNotFoundError as error:
        logger.exception("BO%s model artifact is missing.", business_object)
        detail = (
            f"BO{business_object} model artifact is missing: {error}"
            if include_error_details
            else f"BO{business_object} model artifact is not configured."
        )
        return JsonResponse({"detail": detail}, status=503)
    except (RuntimeError, ValueError, TypeError, KeyError) as error:
        logger.exception("BO%s scoring could not complete.", business_object)
        detail = (
            f"BO{business_object} scoring failed: {error}"
            if include_error_details
            else f"BO{business_object} scoring could not complete; inspect server logs."
        )
        return JsonResponse(
            {"detail": detail},
            status=503,
        )


@require_GET
def bo1_scenarios(request: HttpRequest) -> JsonResponse:
    auth_error = _authorization_error(request, 1)
    if auth_error is not None:
        return auth_error
    try:
        page = _query_integer(request, "page", 1, 1, 1_000_000)
        page_size = _query_integer(request, "page_size", 10_000, 1, settings.MAX_PAGE_SIZE)
        from_year = _query_integer(request, "from_year", 2020, 1900, 2100)
        to_year = _query_integer(request, "to_year", 2100, from_year, 2100) if "to_year" in request.GET else None
    except ValueError as error:
        return JsonResponse({"detail": str(error)}, status=400)
    return _run_model_request(
        request, 1, lambda: score_bo1_page(page, page_size, from_year, to_year), authorized=True
    )


@require_GET
def bo2_hotspots(request: HttpRequest) -> JsonResponse:
    auth_error = _authorization_error(request, 2)
    if auth_error is not None:
        return auth_error
    try:
        page = _query_integer(request, "page", 1, 1, 1_000_000)
        page_size = _query_integer(request, "page_size", 1000, 1, settings.MAX_PAGE_SIZE)
        from_year = _query_integer(request, "from_year", 2020, 1900, 2100)
        to_year = _query_integer(request, "to_year", 2100, from_year, 2100)
    except ValueError as error:
        return JsonResponse({"detail": str(error)}, status=400)
    return _run_model_request(
        request, 2, lambda: score_bo2_page(page, page_size, from_year, to_year), authorized=True
    )


@require_GET
def bo3_forecast_performance(request: HttpRequest) -> JsonResponse:
    return _run_model_request(request, 3, score_bo3_holdout)


@require_GET
def bo3_sarima_forecast(request: HttpRequest) -> JsonResponse:
    return _run_model_request(request, 3, forecast_bo3_sarima)


@require_GET
def bo4_clusters(request: HttpRequest) -> JsonResponse:
    auth_error = _authorization_error(request, 4)
    if auth_error is not None:
        return auth_error
    try:
        page = _query_integer(request, "page", 1, 1, 1_000_000)
        page_size = _query_integer(request, "page_size", 1000, 1, settings.MAX_PAGE_SIZE)
        from_year = _query_integer(request, "from_year", 2020, 1900, 2100)
        to_year = _query_integer(request, "to_year", 2100, from_year, 2100)
    except ValueError as error:
        return JsonResponse({"detail": str(error)}, status=400)
    return _run_model_request(
        request, 4, lambda: score_bo4_page(page, page_size, from_year, to_year), authorized=True
    )


@require_GET
def bo5_attendance_performance(request: HttpRequest) -> JsonResponse:
    auth_error = _authorization_error(request, 5)
    if auth_error is not None:
        return auth_error
    try:
        page = _query_integer(request, "page", 1, 1, 1_000_000)
        page_size = _query_integer(request, "page_size", 1000, 1, settings.MAX_PAGE_SIZE)
    except ValueError as error:
        return JsonResponse({"detail": str(error)}, status=400)
    return _run_model_request(
        request, 5, lambda: score_bo5_holdout_page(page, page_size), authorized=True
    )


@require_GET
def cached_model_summary(request: HttpRequest, business_object: int) -> JsonResponse:
    auth_error = _authorization_error(request, business_object)
    if auth_error is not None:
        return auth_error
    try:
        if business_object in {1, 2, 4}:
            from_year = _query_integer(request, "from_year", 2020, 1900, 2100)
            to_year = _query_integer(
                request, "to_year", date.today().year, from_year, 2100
            )
            result = get_model_summary(business_object, from_year, to_year)
        else:
            result = get_model_summary(business_object)
    except ValueError as error:
        return JsonResponse({"detail": str(error)}, status=400)
    if result is None:
        return JsonResponse(
            {
                "detail": (
                    f"BO{business_object} chart summary is not cached. "
                    "Refresh it from the model test page before importing it into Power BI."
                )
            },
            status=503,
        )
    response = JsonResponse(result, json_dumps_params={"separators": (",", ":")})
    response["Cache-Control"] = "no-store"
    return response


@require_GET
def model_insights_metadata(request: HttpRequest) -> JsonResponse:
    auth_error = _authorization_error(request, "Model insights metadata")
    if auth_error is not None:
        return auth_error
    try:
        from_year = _query_integer(request, "from_year", 2020, 1900, 2100)
        to_year = _query_integer(request, "to_year", date.today().year, from_year, 2100)
        metadata = []
        for business_object in range(1, 6):
            if business_object in {1, 2, 4}:
                summary = get_model_summary(business_object, from_year, to_year)
            else:
                summary = get_model_summary(business_object)
            if summary is None:
                return JsonResponse(
                    {
                        "detail": (
                            f"BO{business_object} model summary is not cached. "
                            "Refresh all five model summaries before importing metadata "
                            "into Power BI."
                        )
                    },
                    status=503,
                )
            mlops_snapshot = build_mlops_snapshot(business_object, summary, 0.0)
            metadata.append(build_model_insight_metadata(summary, mlops_snapshot))
    except ValueError as error:
        return JsonResponse({"detail": str(error)}, status=400)
    response = JsonResponse(
        {"results": metadata}, json_dumps_params={"separators": (",", ":")}
    )
    response["Cache-Control"] = "no-store"
    return response


@csrf_protect
@_model_ops_required
@require_POST
def model_cache_refresh(request: HttpRequest, business_object: int) -> JsonResponse:
    if business_object not in MODEL_PAGE_CONFIGS:
        raise Http404
    try:
        if business_object in {1, 2, 4}:
            from_year = _query_integer(request, "from_year", 2020, 1900, 2100)
            to_year = _query_integer(
                request, "to_year", date.today().year, from_year, 2100
            )
            operation = lambda: refresh_model_summary(business_object, from_year, to_year)
        else:
            operation = lambda: refresh_model_summary(business_object)
    except ValueError as error:
        return JsonResponse({"detail": str(error)}, status=400)
    return _run_model_request(
        request,
        business_object,
        operation,
        authorized=True,
        include_error_details=True,
        include_mlops=True,
    )


@_model_ops_required
@require_GET
def model_test_page(request: HttpRequest, business_object: int) -> HttpResponse:
    configuration = MODEL_PAGE_CONFIGS.get(business_object)
    if configuration is None:
        raise Http404
    return render(
        request,
        "api/model_test.html",
        {
            "business_object": business_object,
            "title": configuration["title"],
            "description": configuration["description"],
            "has_year_filters": configuration["has_year_filters"],
            "current_year": date.today().year,
            "max_page_size": settings.MAX_PAGE_SIZE,
            "is_dashboard": False,
            "nav_pages": [
                {"business_object": number, **page_configuration}
                for number, page_configuration in MODEL_PAGE_CONFIGS.items()
            ],
            "page_config": {
                "business_object": business_object,
                "has_year_filters": configuration["has_year_filters"],
            },
        },
    )
