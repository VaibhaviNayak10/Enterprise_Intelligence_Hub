
import time
import bcrypt
import pytest

from src.mcp_servers import auth


@pytest.fixture(autouse=True)
def reset_authentication_state():
    auth._authenticated_admin = None
    auth._authenticated_until = 0.0

    yield

    auth._authenticated_admin = None
    auth._authenticated_until = 0.0


@pytest.fixture
def configured_admin(monkeypatch):
    password = "TestAdmin@123"

    password_hash = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")

    monkeypatch.setattr(auth, "ADMIN_USERNAME", "admin")
    monkeypatch.setattr(auth, "ADMIN_PASSWORD_HASH", password_hash)

    return password


def test_valid_admin_credentials(configured_admin):
    success, message = auth.authenticate_admin(
        "admin",
        configured_admin
    )

    assert success is True
    assert message == "ADMIN_AUTHENTICATED"
    assert auth.is_admin_authenticated() is True


def test_invalid_password(configured_admin):
    success, message = auth.authenticate_admin(
        "admin",
        "WrongPassword123"
    )

    assert success is False
    assert message == "Invalid administrator credentials."
    assert auth.is_admin_authenticated() is False


def test_invalid_username(configured_admin):
    success, message = auth.authenticate_admin(
        "wrong_admin",
        configured_admin
    )

    assert success is False
    assert message == "Invalid administrator credentials."
    assert auth.is_admin_authenticated() is False


def test_authentication_not_configured(monkeypatch):
    monkeypatch.setattr(auth, "ADMIN_USERNAME", "")
    monkeypatch.setattr(auth, "ADMIN_PASSWORD_HASH", "")

    success, message = auth.authenticate_admin(
        "admin",
        "password"
    )

    assert success is False
    assert message == "Administrator authentication is not configured."


def test_session_expiration(configured_admin, monkeypatch):
    success, _ = auth.authenticate_admin(
        "admin",
        configured_admin
    )

    assert success is True
    assert auth.is_admin_authenticated() is True

    monkeypatch.setattr(
        auth.time,
        "monotonic",
        lambda: auth._authenticated_until + 1
    )

    assert auth.is_admin_authenticated() is False
