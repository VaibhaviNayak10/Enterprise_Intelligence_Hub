
from typing import TypedDict, Optional, Any


class AgentState(TypedDict, total=False):
    question: str

    query_type: str

    selected_skill: Optional[str]
    skill_instructions: Optional[str]

    retrieved_documents: list[dict[str, Any]]
    compressed_context: str

    pending_tool_name: Optional[str]
    pending_tool_arguments: dict[str, Any]

    tool_results: list[dict[str, Any]]

    requires_approval: bool
    approval_status: Optional[str]

    response: Optional[str]
    error: Optional[str]

    execution_status: str


class AgentContext(TypedDict, total=False):
    employee_session_token: str
