
from unittest.mock import patch

from src.mcp_servers import enterprise_server


def test_unauthorized_leave_processing():

    with patch.object(
        enterprise_server,
        "is_admin_authenticated",
        return_value=False
    ), patch.object(
        enterprise_server,
        "process_leave_request"
    ) as mock_process:

        result = enterprise_server.process_leave_request_tool(
            request_id="dummy-request-id",
            decision="reject",
            confirmed=True
        )

        assert "Unauthorized" in result

        # Verify that the actual operation was never executed.
        mock_process.assert_not_called()


def test_authorized_leave_processing():

    with patch.object(
        enterprise_server,
        "is_admin_authenticated",
        return_value=True
    ), patch.object(
        enterprise_server,
        "process_leave_request",
        return_value="Leave request processed successfully."
    ) as mock_process:

        result = enterprise_server.process_leave_request_tool(
            request_id="dummy-request-id",
            decision="reject",
            confirmed=True
        )

        assert result == "Leave request processed successfully."

        mock_process.assert_called_once_with(
            request_id="dummy-request-id",
            decision="reject"
        )


def test_unconfirmed_leave_processing():

    with patch.object(
        enterprise_server,
        "is_admin_authenticated",
        return_value=True
    ), patch.object(
        enterprise_server,
        "process_leave_request"
    ) as mock_process:

        result = enterprise_server.process_leave_request_tool(
            request_id="dummy-request-id",
            decision="reject",
            confirmed=False
        )

        assert "confirmation is required" in result

        mock_process.assert_not_called()
