
from typing import TypedDict, Optional, Any


class AgentState(TypedDict, total=False):

    # Current user request
    question: str

    # Query classification
    query_type: str

    # Agent skill information
    selected_skill: Optional[str]
    skill_instructions: Optional[str]

    # RAG information
    retrieved_documents: list[dict[str, Any]]
    compressed_context: str

    # MCP tool information
    pending_tool_name: Optional[str]
    pending_tool_arguments: dict[str, Any]
    tool_results: list[dict[str, Any]]

    # Leave-specific multi-turn collection
    pending_leave_type: Optional[str]
    pending_leave_days: Optional[int]
    leave_collection_active: bool

    # Human approval
    requires_approval: bool
    approval_status: Optional[str]

    # Response and execution
    response: Optional[str]
    error: Optional[str]
    execution_status: str


class AgentContext(TypedDict, total=False):

    employee_session_token: str
