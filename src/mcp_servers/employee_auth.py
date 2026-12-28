
import os
import json
import time
import hmac
import base64
import hashlib
import secrets
import logging
import bcrypt

from pathlib import Path

from dotenv import load_dotenv

from src.mcp_servers.employee_data import load_employee_data

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CREDENTIALS_PATH = (
    PROJECT_ROOT / "data" / "employee_credentials.json"
)

SESSION_TTL = 900

SESSION_SECRET = os.getenv("EMPLOYEE_SESSION_SECRET", "")


def _get_secret():
    if len(SESSION_SECRET.encode("utf-8")) < 32:
        raise RuntimeError(
            "EMPLOYEE_SESSION_SECRET must contain at least "
            "32 bytes of secret material."
        )

    return SESSION_SECRET.encode("utf-8")


def _encode(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _decode(data):
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def load_credentials():
    if not CREDENTIALS_PATH.is_file():
        raise FileNotFoundError(
            "Employee credential database not found."
        )

    with open(CREDENTIALS_PATH, "r", encoding="utf-8") as file:
        credentials = json.load(file)

    if not isinstance(credentials, dict):
        raise ValueError("Invalid credential database.")

    employees = load_employee_data()

    for employee_id, record in credentials.items():
        if employee_id not in employees:
            raise ValueError(
                f"Unknown employee in credential database: {employee_id}"
            )

        if not isinstance(record, dict):
            raise ValueError("Invalid credential record.")

        password_hash = record.get("password_hash")

        if not isinstance(password_hash, str):
            raise ValueError("Invalid password hash.")

        if not isinstance(record.get("active"), bool):
            raise ValueError("Invalid account status.")

        if not isinstance(record.get("must_change_password"), bool):
            raise ValueError("Invalid password-change status.")

        try:
            bcrypt.checkpw(
                b"validation-placeholder",
                password_hash.encode("utf-8")
            )
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Invalid bcrypt hash for {employee_id}."
            ) from error

    return credentials


def _issue_token(employee_id):
    now = int(time.time())

    payload = {
        "sub": employee_id,
        "iat": now,
        "exp": now + SESSION_TTL,
        "jti": secrets.token_urlsafe(16)
    }

    encoded_payload = _encode(
        json.dumps(
            payload,
            separators=(",", ":")
        ).encode("utf-8")
    )

    signature = hmac.new(
        _get_secret(),
        encoded_payload.encode("ascii"),
        hashlib.sha256
    ).digest()

    return f"{encoded_payload}.{_encode(signature)}"


def verify_employee_token(token):
    """Verify token signature, expiry and current account status."""

    if not isinstance(token, str) or not token:
        return False, None

    try:
        encoded_payload, encoded_signature = token.split(".")

        expected_signature = hmac.new(
            _get_secret(),
            encoded_payload.encode("ascii"),
            hashlib.sha256
        ).digest()

        supplied_signature = _decode(encoded_signature)

        if not hmac.compare_digest(
            expected_signature,
            supplied_signature
        ):
            return False, None

        payload = json.loads(_decode(encoded_payload))

        if not isinstance(payload, dict):
            return False, None

        now = int(time.time())

        if (
            not isinstance(payload.get("iat"), int)
            or not isinstance(payload.get("exp"), int)
            or payload["iat"] > now
            or payload["exp"] <= now
            or payload["exp"] - payload["iat"] > SESSION_TTL
        ):
            return False, None

        employee_id = payload.get("sub")

        if not isinstance(employee_id, str):
            return False, None

        credentials = load_credentials()
        record = credentials.get(employee_id)

        if not record or not record["active"]:
            return False, None

        if record["must_change_password"]:
            return False, None

        employees = load_employee_data()
        employee = employees.get(employee_id)

        if not employee:
            return False, None

        return True, {
            "employee_id": employee_id,
            "name": employee["name"],
            "department": employee["department"]
        }

    except Exception:
        logger.warning("Employee session validation failed.")
        return False, None


def authenticate_employee(employee_id, password):
    """Authenticate an employee and issue a session token."""

    if not isinstance(employee_id, str) or not isinstance(password, str):
        return False, None, None, "Invalid credentials."

    employee_id = employee_id.strip().upper()

    if not employee_id or not password:
        return False, None, None, "Employee ID and password are required."

    try:
        credentials = load_credentials()
        record = credentials.get(employee_id)

        if not record:
            return False, None, None, "Invalid employee ID or password."

        if not record["active"]:
            return False, None, None, "Employee account is disabled."

        valid = bcrypt.checkpw(
            password.encode("utf-8"),
            record["password_hash"].encode("utf-8")
        )

        if not valid:
            return False, None, None, "Invalid employee ID or password."

        employees = load_employee_data()
        employee = employees[employee_id]

        identity = {
            "employee_id": employee_id,
            "name": employee["name"],
            "department": employee["department"],
            "must_change_password": record["must_change_password"]
        }

        if record["must_change_password"]:
            return (
                True,
                identity,
                None,
                "PASSWORD_CHANGE_REQUIRED"
            )

        token = _issue_token(employee_id)

        return (
            True,
            identity,
            token,
            "EMPLOYEE_AUTHENTICATED"
        )

    except Exception:
        logger.exception("Employee authentication failed.")
        return False, None, None, "Unable to authenticate employee."


def change_employee_password(employee_id, current_password, new_password):
    """Change a temporary or existing employee password."""

    if not all(
        isinstance(value, str)
        for value in (employee_id, current_password, new_password)
    ):
        return False, "Invalid password-change request."

    employee_id = employee_id.strip().upper()

    if len(new_password) < 12:
        return False, "New password must contain at least 12 characters."

    try:
        credentials = load_credentials()
        record = credentials.get(employee_id)

        if not record or not record["active"]:
            return False, "Employee account is unavailable."

        if not bcrypt.checkpw(
            current_password.encode("utf-8"),
            record["password_hash"].encode("utf-8")
        ):
            return False, "Current password is incorrect."

        record["password_hash"] = bcrypt.hashpw(
            new_password.encode("utf-8"),
            bcrypt.gensalt(rounds=12)
        ).decode("utf-8")

        record["must_change_password"] = False

        temporary_path = CREDENTIALS_PATH.with_suffix(".tmp")

        try:
            with open(temporary_path, "x", encoding="utf-8") as file:
                json.dump(credentials, file, indent=4)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, CREDENTIALS_PATH)

        finally:
            temporary_path.unlink(missing_ok=True)

        logger.info("Employee password changed: %s", employee_id)

        return True, "PASSWORD_CHANGED"

    except Exception:
        logger.exception("Employee password change failed.")
        return False, "Unable to change employee password."
