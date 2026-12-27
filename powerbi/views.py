from django.shortcuts import render


def dashboard(request):
    return render(request, "powerbi/dashboard.html", status=503)
