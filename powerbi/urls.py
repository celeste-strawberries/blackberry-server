from django.urls import path

from powerbi.views import dashboard


app_name = "powerbi"

urlpatterns = [
    path("", dashboard, name="dashboard"),
]
