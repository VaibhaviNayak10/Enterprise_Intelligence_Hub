
import asyncio
from unittest.mock import patch, AsyncMock

from src import main


def test_employee_login_creates_session():
    with (
        patch.object(
            main,
            "authenticate_employee",
            return_value=(
                True,
                {
                    "employee_id": "EMP001",
                    "name": "Rahul",
                    "department": "Engineering",
                    "must_change_password": False
                },
                "test-session-token",
                "EMPLOYEE_AUTHENTICATED"
            )
        ),
        patch("builtins.input", return_value="EMP001"),
        patch.object(
            main.getpass,
            "getpass",
            return_value="password"
        )
    ):
        token = main.employee_login()

    assert token == "test-session-token"


def test_temporary_password_change_is_enforced():
    identity = {
        "employee_id": "EMP001",
        "name": "Rahul",
        "department": "Engineering",
        "must_change_password": True
    }

    with (
        patch.object(
            main,
            "authenticate_employee",
            side_effect=[
                (
                    True,
                    identity,
                    None,
                    "PASSWORD_CHANGE_REQUIRED"
                ),
                (
                    True,
                    identity,
                    "new-session-token",
                    "EMPLOYEE_AUTHENTICATED"
                )
            ]
        ),
        patch.object(
            main,
            "change_employee_password",
            return_value=(True, "PASSWORD_CHANGED")
        ),
        patch("builtins.input", return_value="EMP001"),
        patch.object(
            main.getpass,
            "getpass",
            side_effect=[
                "temporary-password",
                "new-password123",
                "new-password123"
            ]
        )
    ):
        token = main.employee_login()

    assert token == "new-session-token"


def test_graph_receives_token_through_runtime_context():
    fake_graph = AsyncMock()

    fake_graph.ainvoke.return_value = {
        "response": "Request completed."
    }

    with patch("builtins.input", return_value=""):

        result = asyncio.run(
            main.invoke_employee_graph(
                "Check my leave balance",
                "private-session-token",
                fake_graph
            )
        )

    assert result["response"] == "Request completed."

    call_kwargs = fake_graph.ainvoke.call_args.kwargs

    assert call_kwargs["context"] == {
        "employee_session_token": "private-session-token"
    }

    assert "private-session-token" not in str(
        fake_graph.ainvoke.call_args.args[0]
    )
