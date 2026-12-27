from django.contrib.auth import views as auth_views
from django.urls import path

from powerbi.views import (
    business_object_dashboard,
    dashboard,
)


app_name = "powerbi"

urlpatterns = [
    path(
        "login/",
        auth_views.LoginView.as_view(template_name="powerbi/login.html"),
        name="login",
    ),
    path(
        "logout/",
        auth_views.LogoutView.as_view(),
        name="logout",
    ),
    path("", dashboard, name="dashboard"),
    path(
        "bo/<int:business_object>/page/<slug:page_name>/",
        business_object_dashboard,
        name="bo-page-dashboard",
    ),
    path("bo/<int:business_object>/", business_object_dashboard, name="bo-dashboard"),
]
