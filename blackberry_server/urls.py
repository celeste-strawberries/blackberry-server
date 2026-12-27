from django.contrib import admin
from django.urls import include, path
from django.views.generic import RedirectView

from api.views import (
    healthz,
    model_cache_refresh,
    model_test_dashboard,
    model_test_page,
    model_test_request,
)


urlpatterns = [
    path("admin/", admin.site.urls),
    path("healthz", healthz, name="healthz"),
    path("", RedirectView.as_view(url="/test/", permanent=False), name="home"),
    path("test", model_test_dashboard, name="model-test-dashboard-no-slash"),
    path("test/", model_test_dashboard, name="model-test-dashboard"),
    path("test/<int:business_object>/", model_test_page, name="model-test-page"),
    path("test/run/<int:business_object>/", model_test_request, name="model-test-request"),
    path(
        "test/cache/refresh/<int:business_object>/",
        model_cache_refresh,
        name="model-cache-refresh",
    ),
    path("powerbi/", include("powerbi.urls")),
    path("api/v1/", include("api.urls")),
]
