import hmac

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _unauthorized_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing X-API-Key header.",
        headers={"WWW-Authenticate": "ApiKey"},
    )


async def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Validate the X-API-Key header using constant-time UTF-8 byte comparison."""
    expected = settings.INTERNAL_API_KEY
    if (
        not isinstance(expected, str)
        or not expected
        or not expected.strip()
        or not isinstance(api_key, str)
        or not api_key
    ):
        raise _unauthorized_error()

    try:
        api_key_bytes = api_key.encode("utf-8")
        expected_bytes = expected.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _unauthorized_error() from exc

    if not hmac.compare_digest(api_key_bytes, expected_bytes):
        raise _unauthorized_error()
    return api_key