
import os
import time
import secrets
import bcrypt
import json
import hmac
import hashlib
import base64

from dotenv import load_dotenv

load_dotenv()

ADMIN_USERNAME = os.getenv("MCP_ADMIN_USERNAME", "")
ADMIN_PASSWORD_HASH = os.getenv("MCP_ADMIN_PASSWORD_HASH", "")
ADMIN_SESSION_SECRET = os.getenv("MCP_ADMIN_SESSION_SECRET", "")

SESSION_TTL = 900

_authenticated_admin = None
_authenticated_until = 0.0


def authenticate_admin(username: str, password: str):
    """
    Existing CLI administrator authentication.
    Retains process-local authentication for the CLI workflow.
    """
    global _authenticated_admin, _authenticated_until

    if not ADMIN_USERNAME or not ADMIN_PASSWORD_HASH:
        return False, "Administrator authentication is not configured."

    if not isinstance(username, str) or not isinstance(password, str):
        return False, "Invalid administrator credentials."

    if not secrets.compare_digest(username.strip(), ADMIN_USERNAME):
        return False, "Invalid administrator credentials."

    try:
        password_valid = bcrypt.checkpw(
            password.encode("utf-8"),
            ADMIN_PASSWORD_HASH.encode("utf-8")
        )
    except (ValueError, TypeError):
        return False, "Administrator authentication configuration is invalid."

    if not password_valid:
        return False, "Invalid administrator credentials."

    _authenticated_admin = ADMIN_USERNAME
    _authenticated_until = time.monotonic() + SESSION_TTL

    return True, "ADMIN_AUTHENTICATED"


def is_admin_authenticated():
    """
    Existing process-local authentication check for CLI compatibility.
    """
    global _authenticated_admin, _authenticated_until

    if (
        _authenticated_admin is None
        or time.monotonic() >= _authenticated_until
    ):
        _authenticated_admin = None
        _authenticated_until = 0.0
        return False

    return True


def _encode_segment(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("utf-8")


def _decode_segment(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def issue_admin_session_token() -> str:
    """
    Issue a signed admin session token after successful authentication.

    The token can be verified by independent MCP processes.
    """
    if not ADMIN_USERNAME:
        raise RuntimeError("Administrator username is not configured.")

    if len(ADMIN_SESSION_SECRET.encode("utf-8")) < 32:
        raise RuntimeError(
            "MCP_ADMIN_SESSION_SECRET must contain at least 32 characters."
        )

    if not is_admin_authenticated():
        raise PermissionError("Administrator authentication required.")

    now = int(time.time())

    payload = {
        "sub": ADMIN_USERNAME,
        "iat": now,
        "exp": now + SESSION_TTL,
        "jti": secrets.token_urlsafe(16)
    }

    payload_bytes = json.dumps(
        payload,
        separators=(",", ":")
    ).encode("utf-8")

    encoded_payload = _encode_segment(payload_bytes)

    signature = hmac.new(
        ADMIN_SESSION_SECRET.encode("utf-8"),
        encoded_payload.encode("utf-8"),
        hashlib.sha256
    ).digest()

    encoded_signature = _encode_segment(signature)

    return f"{encoded_payload}.{encoded_signature}"


def verify_admin_session_token(token: str) -> tuple[bool, str | None]:
    """
    Verify a signed admin token independently of process-local state.

    Returns:
        (True, admin_username) when valid.
        (False, None) when invalid or expired.
    """
    if not isinstance(token, str) or not token:
        return False, None

    if not ADMIN_USERNAME:
        return False, None

    if len(ADMIN_SESSION_SECRET.encode("utf-8")) < 32:
        return False, None

    try:
        encoded_payload, encoded_signature = token.split(".", 1)

        expected_signature = hmac.new(
            ADMIN_SESSION_SECRET.encode("utf-8"),
            encoded_payload.encode("utf-8"),
            hashlib.sha256
        ).digest()

        supplied_signature = _decode_segment(encoded_signature)

        if not hmac.compare_digest(
            expected_signature,
            supplied_signature
        ):
            return False, None

        payload = json.loads(_decode_segment(encoded_payload))

        username = payload.get("sub")
        issued_at = payload.get("iat")
        expires_at = payload.get("exp")

        if not isinstance(username, str):
            return False, None

        if not isinstance(issued_at, int) or not isinstance(expires_at, int):
            return False, None

        now = int(time.time())

        if username != ADMIN_USERNAME:
            return False, None

        if issued_at > now or expires_at <= now:
            return False, None

        if expires_at - issued_at > SESSION_TTL:
            return False, None

        return True, username

    except (
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
        UnicodeDecodeError
    ):
        return False, None
