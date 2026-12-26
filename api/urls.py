from django.urls import path

from api.views import (
    bo1_scenarios,
    bo2_hotspots,
    bo3_forecast_performance,
    bo4_clusters,
    bo5_attendance_performance,
)


urlpatterns = [
    path("bo1/scenarios/", bo1_scenarios, name="bo1-scenarios"),
    path("bo2/hotspots/", bo2_hotspots, name="bo2-hotspots"),
    path("bo3/forecast-performance/", bo3_forecast_performance, name="bo3-forecast-performance"),
    path("bo4/clusters/", bo4_clusters, name="bo4-clusters"),
    path("bo5/attendance-performance/", bo5_attendance_performance, name="bo5-attendance-performance"),
]
