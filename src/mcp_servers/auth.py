
import os
import time
import secrets
import bcrypt

from dotenv import load_dotenv

load_dotenv()

ADMIN_USERNAME = os.getenv("MCP_ADMIN_USERNAME", "")
ADMIN_PASSWORD_HASH = os.getenv("MCP_ADMIN_PASSWORD_HASH", "")

SESSION_TTL = 900  # 15 minutes

_authenticated_admin = None
_authenticated_until = 0.0


def authenticate_admin(username: str, password: str):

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

    global _authenticated_admin, _authenticated_until

    if (
        _authenticated_admin is None
        or time.monotonic() >= _authenticated_until
    ):
        _authenticated_admin = None
        _authenticated_until = 0.0
        return False

    return True
