
import asyncio
import uuid

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.graph import build_graph
from src.agents.state import AgentContext
from src.agents.nodes import mcp_node
from src.mcp_servers.employee_auth import (
    load_credentials,
    _issue_token,
)


def get_test_employee_token():
    credentials = load_credentials()

    for employee_id, account in credentials.items():
        if (
            isinstance(account, dict)
            and account.get("must_change_password") is False
        ):
            return employee_id, _issue_token(employee_id)

    pytest.skip(
        "No employee account available for integration testing."
    )


def test_employee_leave_balance_end_to_end(monkeypatch):

    employee_id, token = get_test_employee_token()

    def mock_tool_selection(*args, **kwargs):
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "check_leave_balance",
                        "arguments": {},
                    }
                }
            ],
        }

    monkeypatch.setattr(
        mcp_node,
        "generate_chat_response",
        mock_tool_selection,
    )

    graph = build_graph(
        checkpointer=InMemorySaver()
    )

    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }

    context = AgentContext(
        employee_session_token=token
    )

    result = asyncio.run(
        graph.ainvoke(
            {
                "question": "What is my current leave balance?"
            },
            config=config,
            context=context,
        )
    )

    assert result.get("execution_status") == "response_completed"
    assert result.get("error") is None

    tool_results = str(result.get("tool_results", "")).lower()
    final_response = str(result.get("response", "")).lower()

    assert "annual leave" in tool_results
    assert "casual leave" in tool_results

    assert "annual leave" in final_response
    assert "casual leave" in final_response

    print(f"\nEmployee tested: {employee_id}")
    print("Leave-balance workflow completed successfully.")
