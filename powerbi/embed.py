from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from django.conf import settings


POWERBI_BUSINESS_OBJECT_TITLES = {
    1: "BO1 - When & who",
    2: "BO2 - Dangerous regions",
    3: "BO3 - Anticipate risk",
    4: "BO4 - Drivers & vehicles",
    5: "BO5 - Police response",
}
POWERBI_PAGES = {
    1: (
        ("bo1_overview", "Overview & headlines"),
        ("bo1_when", "When"),
        ("bo1_conditions", "Conditions"),
        ("bo1_who", "Who"),
        ("bo1_model", "Model insights"),
    ),
    2: (
        ("bo2_where", "Where"),
        ("bo2_deprivation", "Deprivation"),
        ("bo2_risk_score", "Risk score"),
        ("bo2_urban_rural", "Urban vs rural"),
        ("bo2_neighbourhoods", "Neighbourhoods"),
        ("bo2_hotspots", "Hotspots"),
        ("bo2_model", "Model insights"),
    ),
    3: (
        ("d66c36003fd4631f8d08", "Overview"),
        ("ceca8b404718b866ce72", "Severity trends"),
        ("c9e43515c0a1256dcf75", "Trends & drivers"),
        ("4416ee9c3d56e60cf0bc", "Forecast"),
        ("0e3fc6f4c4464489", "Year-over-year"),
        ("bo3_model", "Model insights"),
    ),
    4: (
        ("p1", "Driver profile"),
        ("p2", "Vehicle profile"),
        ("p3", "Severity & hotspots"),
        ("p4", "Manoeuvre & impact"),
        ("p5", "High-risk combinations"),
        ("bo4_model", "Model insights"),
    ),
    5: (
        ("bo5_overview", "Overview"),
        ("bo5_where", "Where"),
        ("bo5_when", "When & which"),
        ("bo5_model", "Model insights"),
    ),
}
POWERBI_PAGE_NAMES = {
    business_object: pages[0][0]
    for business_object, pages in POWERBI_PAGES.items()
}
POWERBI_PAGE_BUSINESS_OBJECTS = {
    page_name: business_object
    for business_object, pages in POWERBI_PAGES.items()
    for page_name, _ in pages
}


class PowerBIConfigurationError(RuntimeError):
    pass


def get_embed_url(page_name: str) -> str:
    """Return the secure-embed link opened on a report page."""
    if page_name not in POWERBI_PAGE_BUSINESS_OBJECTS:
        raise ValueError(f"Unsupported Power BI page: {page_name}")

    url = urlsplit(settings.POWERBI_EMBED_URL)
    if (url.scheme, url.netloc, url.path) != ("https", "app.powerbi.com", "/reportEmbed"):
        raise PowerBIConfigurationError(
            "POWERBI_EMBED_URL must be the https://app.powerbi.com/reportEmbed?... "
            "link from File > Embed report > Website or portal."
        )
    query = dict(parse_qsl(url.query))
    query.update(
        pageName=page_name,
        navContentPaneEnabled="false",
        filterPaneEnabled="false",
    )
    return urlunsplit(url._replace(query=urlencode(query)))
