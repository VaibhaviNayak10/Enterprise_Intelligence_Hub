
from langgraph.types import interrupt

from src.agents.state import AgentState


def approval_node(state: AgentState) -> dict:
    """Pause execution until the user approves or rejects an operation."""

    tool_name = state.get("pending_tool_name")
    arguments = state.get("pending_tool_arguments", {})

    decision = interrupt({
        "type": "approval_required",
        "tool": tool_name,
        "arguments": arguments,
        "message": (
            "This operation changes enterprise data. "
            "Explicit approval is required before execution."
        )
    })

    if decision == "approve":
        return {
            "approval_status": "approved",
            "execution_status": "approved"
        }

    return {
        "approval_status": "rejected",
        "execution_status": "rejected"
    }
