from django.urls import path

from api.views import (
    bo1_scenarios,
    bo2_hotspots,
    bo3_forecast_performance,
    bo3_sarima_forecast,
    bo4_clusters,
    bo5_attendance_performance,
    cached_model_summary,
    model_insights_metadata,
)


urlpatterns = [
    path("model-insights/metadata/", model_insights_metadata, name="model-insights-metadata"),
    path("bo1/scenarios/", bo1_scenarios, name="bo1-scenarios"),
    path("bo2/hotspots/", bo2_hotspots, name="bo2-hotspots"),
    path("bo3/forecast-performance/", bo3_forecast_performance, name="bo3-forecast-performance"),
    path("bo3/sarima-forecast/", bo3_sarima_forecast, name="bo3-sarima-forecast"),
    path("bo4/clusters/", bo4_clusters, name="bo4-clusters"),
    path("bo5/attendance-performance/", bo5_attendance_performance, name="bo5-attendance-performance"),
    path("bo1/scenarios/summary/", cached_model_summary, {"business_object": 1}, name="bo1-scenario-summary"),
    path("bo2/hotspots/summary/", cached_model_summary, {"business_object": 2}, name="bo2-hotspot-summary"),
    path("bo3/forecast-performance/summary/", cached_model_summary, {"business_object": 3}, name="bo3-forecast-summary"),
    path("bo4/clusters/summary/", cached_model_summary, {"business_object": 4}, name="bo4-cluster-summary"),
    path(
        "bo5/attendance-performance/summary/",
        cached_model_summary,
        {"business_object": 5},
        name="bo5-attendance-summary",
    ),
]
