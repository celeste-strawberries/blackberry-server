import logging

from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import AbstractUser
from django.http import Http404, HttpRequest, HttpResponse
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache

from powerbi.embed import (
    POWERBI_BUSINESS_OBJECT_TITLES,
    POWERBI_PAGE_NAMES,
    POWERBI_PAGES,
    PowerBIConfigurationError,
    get_embed_url,
)
from powerbi.models import PowerBIUserAccess


logger = logging.getLogger(__name__)


def _visible_business_objects(user: AbstractUser) -> tuple[int, ...]:
    if user.is_superuser:
        return tuple(POWERBI_PAGE_NAMES)
    access = PowerBIUserAccess.objects.filter(user=user).first()
    return access.visible_business_objects if access else ()


@login_required
def dashboard(request: HttpRequest) -> HttpResponse:
    business_objects = _visible_business_objects(request.user)
    if not business_objects:
        return render(request, "powerbi/no_access.html", status=403)
    return redirect("powerbi:bo-dashboard", business_object=business_objects[0])


@never_cache
@login_required
def business_object_dashboard(
    request: HttpRequest, business_object: int, page_name: str | None = None
) -> HttpResponse:
    if business_object not in POWERBI_PAGES:
        raise Http404
    if business_object not in _visible_business_objects(request.user):
        return render(request, "powerbi/no_access.html", status=403)

    page_name = page_name or POWERBI_PAGE_NAMES[business_object]
    page_titles = dict(POWERBI_PAGES[business_object])
    if page_name not in page_titles:
        raise Http404

    visible_business_objects = _visible_business_objects(request.user)
    try:
        embed_url = get_embed_url(page_name)
        navigation = [
            {
                "business_object": item,
                "title": POWERBI_BUSINESS_OBJECT_TITLES[item],
                "default_page": POWERBI_PAGE_NAMES[item],
                "pages": [
                    {
                        "page_name": page,
                        "title": title,
                        "embed_url": get_embed_url(page),
                    }
                    for page, title in POWERBI_PAGES[item]
                ],
            }
            for item in visible_business_objects
        ]
    except PowerBIConfigurationError as error:
        logger.warning("Power BI embedding is not configured: %s", error)
        return render(request, "powerbi/unavailable.html", status=503)
    return render(
        request,
        "powerbi/dashboard.html",
        {
            "business_object": business_object,
            "navigation": navigation,
            "current_page": page_name,
            "page_title": page_titles[page_name],
            "embed_url": embed_url,
        },
    )
