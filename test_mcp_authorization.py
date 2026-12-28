
from unittest.mock import patch

from src.mcp_servers import enterprise_server as server


VALID_IDENTITY = {
    "employee_id": "EMP001",
    "name": "Rahul",
    "department": "Engineering"
}


def test_unauthenticated_employee_request_is_rejected():
    with patch.object(
        server,
        "_require_employee",
        return_value=None
    ):
        result = server.check_leave_balance(
            employee_id="EMP001",
            session_token=""
        )

    assert "Unauthorized" in result


def test_employee_can_access_own_leave_balance():
    with (
        patch.object(
            server,
            "_require_employee",
            return_value=VALID_IDENTITY
        ),
        patch.object(
            server,
            "load_employee_data",
            return_value={
                "EMP001": {
                    "name": "Rahul",
                    "department": "Engineering",
                    "annual_leave": 8,
                    "casual_leave": 5
                }
            }
        )
    ):
        result = server.check_leave_balance(
            employee_id="EMP001",
            session_token="valid-token"
        )

    assert "Rahul" in result
    assert "Annual Leave Available: 8 days" in result


def test_employee_cannot_access_another_employee_balance():
    with patch.object(
        server,
        "_require_employee",
        return_value=VALID_IDENTITY
    ):
        result = server.check_leave_balance(
            employee_id="EMP002",
            session_token="valid-token"
        )

    assert "Unauthorized" in result


def test_employee_cannot_access_another_employee_information():
    with patch.object(
        server,
        "_require_employee",
        return_value=VALID_IDENTITY
    ):
        result = server.get_employee_information(
            employee_id="EMP002",
            session_token="valid-token"
        )

    assert "Unauthorized" in result


def test_leave_request_requires_authenticated_employee():
    with patch.object(
        server,
        "_require_employee",
        return_value=None
    ):
        result = server.request_leave(
            employee_id="EMP001",
            leave_type="annual",
            days=2,
            confirmed=True,
            session_token=""
        )

    assert "Unauthorized" in result


def test_leave_request_requires_confirmation():
    with patch.object(
        server,
        "_require_employee",
        return_value=VALID_IDENTITY
    ):
        result = server.request_leave(
            employee_id="EMP001",
            leave_type="annual",
            days=2,
            confirmed=False,
            session_token="valid-token"
        )

    assert "confirmation is required" in result.lower()


def test_leave_request_uses_authenticated_employee_identity():
    with (
        patch.object(
            server,
            "_require_employee",
            return_value=VALID_IDENTITY
        ),
        patch.object(
            server,
            "submit_leave_request",
            return_value="Leave request submitted successfully."
        ) as submit_mock
    ):
        result = server.request_leave(
            employee_id="",
            leave_type="annual",
            days=2,
            confirmed=True,
            session_token="valid-token"
        )

    submit_mock.assert_called_once_with(
        employee_id="EMP001",
        leave_type="annual",
        days=2
    )

    assert "successfully" in result


def test_leave_processing_requires_admin_authentication():
    with patch.object(
        server,
        "is_admin_authenticated",
        return_value=False
    ):
        result = server.process_leave_request_tool(
            request_id="REQUEST001",
            decision="approve",
            confirmed=True
        )

    assert "Unauthorized" in result
