import base64
import binascii
import hmac

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured


def is_authorized(authorization: str) -> bool:
    if settings.DEBUG and not settings.API_USERNAME and not settings.API_PASSWORD:
        return True
    if not settings.API_USERNAME or not settings.API_PASSWORD:
        raise ImproperlyConfigured(
            "BLACKBERRY_API_USERNAME and BLACKBERRY_API_PASSWORD must be set outside local debug mode."
        )
    if not authorization.startswith("Basic "):
        return False

    try:
        decoded = base64.b64decode(authorization[6:], validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return False
    username, separator, password = decoded.partition(":")
    if not separator:
        return False
    return hmac.compare_digest(username, settings.API_USERNAME) and hmac.compare_digest(
        password, settings.API_PASSWORD
    )
