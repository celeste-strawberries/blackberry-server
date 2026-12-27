import os
from pathlib import Path

import dj_database_url
from django.core.exceptions import ImproperlyConfigured
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
DEBUG = os.environ.get("DJANGO_DEBUG", "0").strip().lower() in {"1", "true", "yes"}
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "")
if not SECRET_KEY:
    if DEBUG:
        SECRET_KEY = "local-development-only-do-not-deploy"
    else:
        raise ImproperlyConfigured("DJANGO_SECRET_KEY must be set when DJANGO_DEBUG is disabled.")

ALLOWED_HOSTS = [
    host.strip()
    for host in os.environ.get("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
    if host.strip()
]
_render_hostname = os.environ.get("RENDER_EXTERNAL_HOSTNAME", "").strip()
if _render_hostname and _render_hostname not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append(_render_hostname)

ROOT_URLCONF = "blackberry_server.urls"
WSGI_APPLICATION = "blackberry_server.wsgi.application"
ASGI_APPLICATION = "blackberry_server.asgi.application"

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.messages",
    "django.contrib.sessions",
    "django.contrib.staticfiles",
    "api",
    "powerbi.apps.PowerbiConfig",
]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.middleware.gzip.GZipMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ]
        },
    }
]
_database_url = os.environ.get("DATABASE_URL", "").strip()
if _database_url:
    DATABASES = {
        "default": dj_database_url.parse(
            _database_url,
            conn_max_age=300,
            conn_health_checks=True,
            ssl_require=not DEBUG,
        ),
    }
    DATABASES["default"]["DISABLE_SERVER_SIDE_CURSORS"] = True
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / "db.sqlite3",
        }
    }

LANGUAGE_CODE = "en-gb"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True
STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {
        "BACKEND": "whitenoise.storage.CompressedStaticFilesStorage"
    },
}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
SECURE_SSL_REDIRECT = not DEBUG
SESSION_COOKIE_SECURE = not DEBUG
CSRF_COOKIE_SECURE = not DEBUG
LOGIN_URL = "powerbi:login"
LOGIN_REDIRECT_URL = "powerbi:dashboard"
LOGOUT_REDIRECT_URL = "powerbi:login"

# Lets the Power BI frame open its sign-in popup.
SECURE_CROSS_ORIGIN_OPENER_POLICY = "same-origin-allow-popups"
POWERBI_EMBED_URL = os.environ.get("POWERBI_EMBED_URL", "").strip()

AZURE_SQL_HOST = os.environ.get("AZURE_SQL_HOST", "dw-project-bg.database.windows.net")
AZURE_SQL_DATABASE = os.environ.get("AZURE_SQL_DATABASE", "DW_RoadSafety")
AZURE_SQL_DRIVER = os.environ.get("AZURE_SQL_DRIVER", "ODBC Driver 18 for SQL Server")
AZURE_SQL_AUTH_MODE = os.environ.get("AZURE_SQL_AUTH_MODE", "SqlPassword")
AZURE_SQL_USERNAME = os.environ.get("AZURE_SQL_USERNAME", "")
AZURE_SQL_PASSWORD = os.environ.get("AZURE_SQL_PASSWORD", "")
AZURE_SQL_TIMEOUT = int(os.environ.get("AZURE_SQL_TIMEOUT", "30"))
LOCAL_SQL_HOST = os.environ.get("LOCAL_SQL_HOST", "localhost")
LOCAL_SQL_DATABASE = os.environ.get("LOCAL_SQL_DATABASE", "DW_RoadSafety")
LOCAL_SQL_DRIVER = os.environ.get("LOCAL_SQL_DRIVER", AZURE_SQL_DRIVER)
LOCAL_SQL_TIMEOUT = int(os.environ.get("LOCAL_SQL_TIMEOUT", str(AZURE_SQL_TIMEOUT)))

_model_path = Path(
    os.environ.get(
        "BLACKBERRY_BO1_MODEL_PATH",
        str(BASE_DIR / "models" / "artifacts" / "bo1_kmodes.pkl"),
    )
)
BO1_MODEL_PATH = _model_path if _model_path.is_absolute() else BASE_DIR / _model_path


def _model_path_setting(environment_name: str, filename: str) -> Path:
    path = Path(os.environ.get(environment_name, str(BASE_DIR / "models" / "artifacts" / filename)))
    return path if path.is_absolute() else BASE_DIR / path


BO2_MODEL_PATH = _model_path_setting("BLACKBERRY_BO2_MODEL_PATH", "bo2_geo_dbscan.pkl")
BO3_MODEL_PATH = _model_path_setting("BLACKBERRY_BO3_MODEL_PATH", "bo3_extra_trees_delta.pkl")
BO3_SARIMA_MODEL_PATH = _model_path_setting("BLACKBERRY_BO3_SARIMA_MODEL_PATH", "bo3_sarima.pkl")
BO4_MODEL_PATH = _model_path_setting("BLACKBERRY_BO4_MODEL_PATH", "bo4_ward_cah_k4.pkl")
BO5_MODEL_PATH = _model_path_setting("BLACKBERRY_BO5_MODEL_PATH", "bo5_tuned_xgboost.pkl")
MAX_PAGE_SIZE = int(os.environ.get("BLACKBERRY_MAX_PAGE_SIZE", "25000"))
API_USERNAME = os.environ.get("BLACKBERRY_API_USERNAME", "")
API_PASSWORD = os.environ.get("BLACKBERRY_API_PASSWORD", "")
_cache_backend = os.environ.get(
    "BLACKBERRY_CACHE_BACKEND", "django.core.cache.backends.filebased.FileBasedCache"
)
_cache_location = os.environ.get("BLACKBERRY_CACHE_LOCATION", str(BASE_DIR / ".blackberry-cache"))
if _cache_backend == "django.core.cache.backends.filebased.FileBasedCache":
    _cache_path = Path(_cache_location)
    if not _cache_path.is_absolute():
        _cache_path = BASE_DIR / _cache_path
    _cache_location = str(_cache_path)
CACHES = {
    "default": {
        "BACKEND": _cache_backend,
        "LOCATION": _cache_location,
        "TIMEOUT": None,
        "OPTIONS": (
            {"MAX_ENTRIES": 20}
            if _cache_backend == "django.core.cache.backends.filebased.FileBasedCache"
            else {}
        ),
    }
}
