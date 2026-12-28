
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.graph import (
    build_graph,
    route_query,
    route_mcp_selection,
    route_approval
)


def test_knowledge_query_routes_to_rag():
    assert route_query({"query_type": "knowledge"}) == "rag"


def test_enterprise_query_routes_to_mcp():
    assert route_query({"query_type": "enterprise"}) == "mcp"


def test_error_routes_to_response():
    assert route_query({"error": "Something failed"}) == "response"


def test_sensitive_tool_routes_to_approval():
    state = {
        "pending_tool_name": "request_leave",
        "requires_approval": True
    }

    assert route_mcp_selection(state) == "approval"


def test_read_only_tool_routes_to_execution():
    state = {
        "pending_tool_name": "check_leave_balance",
        "requires_approval": False
    }

    assert route_mcp_selection(state) == "execute"


def test_missing_tool_routes_to_response():
    assert route_mcp_selection({
        "pending_tool_name": None
    }) == "response"


def test_approved_operation_routes_to_execution():
    assert route_approval({
        "approval_status": "approved"
    }) == "execute"


def test_rejected_operation_routes_to_response():
    assert route_approval({
        "approval_status": "rejected"
    }) == "response"


def test_graph_compiles_with_checkpointer():
    checkpointer = InMemorySaver()

    graph = build_graph(checkpointer)

    assert graph is not None
