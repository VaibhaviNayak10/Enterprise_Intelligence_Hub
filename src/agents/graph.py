
import logging

from langgraph.graph import StateGraph, START, END

from src.agents.state import AgentState, AgentContext

from src.agents.nodes.skill_node import skill_node
from src.agents.nodes.classification_node import classification_node
from src.agents.nodes.rag_node import rag_node
from src.agents.nodes.mcp_node import mcp_node
from src.agents.nodes.mcp_execution_node import mcp_execution_node
from src.agents.nodes.approval_node import approval_node
from src.agents.nodes.response_node import response_node


logger = logging.getLogger(__name__)


def route_query(state: AgentState) -> str:
    """Route the query to RAG or MCP."""

    if state.get("error"):
        return "response"

    if state.get("query_type") == "knowledge":
        return "rag"

    if state.get("query_type") == "enterprise":
        return "mcp"

    return "response"


def route_mcp_selection(state: AgentState) -> str:
    """Determine whether MCP execution requires approval."""

    if state.get("error"):
        return "response"

    if not state.get("pending_tool_name"):
        return "response"

    if state.get("requires_approval"):
        return "approval"

    return "execute"


def route_approval(state: AgentState) -> str:
    """Route according to the human approval decision."""

    if state.get("approval_status") == "approved":
        return "execute"

    return "response"


def build_graph(checkpointer):
    """
    Build the Enterprise Intelligence Hub LangGraph workflow.

    A checkpointer is mandatory so interrupted workflows
    can be resumed safely.
    """

    if checkpointer is None:
        raise ValueError(
            "A checkpointer must be provided."
        )

    workflow = StateGraph(
        AgentState,
        context_schema=AgentContext
    )

    # Register workflow nodes.
    workflow.add_node("skill", skill_node)
    workflow.add_node("classification", classification_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("mcp", mcp_node)
    workflow.add_node("approval", approval_node)
    workflow.add_node("execute", mcp_execution_node)
    workflow.add_node("response", response_node)

    # Initial workflow.
    workflow.add_edge(START, "skill")
    workflow.add_edge("skill", "classification")

    # Classification routing.
    workflow.add_conditional_edges(
        "classification",
        route_query,
        {
            "rag": "rag",
            "mcp": "mcp",
            "response": "response"
        }
    )

    # RAG workflow.
    workflow.add_edge("rag", "response")

    # MCP selection and approval routing.
    workflow.add_conditional_edges(
        "mcp",
        route_mcp_selection,
        {
            "approval": "approval",
            "execute": "execute",
            "response": "response"
        }
    )

    # Human approval workflow.
    workflow.add_conditional_edges(
        "approval",
        route_approval,
        {
            "execute": "execute",
            "response": "response"
        }
    )

    # Final execution and response.
    workflow.add_edge("execute", "response")
    workflow.add_edge("response", END)

    graph = workflow.compile(
        checkpointer=checkpointer
    )

    logger.info("LangGraph workflow compiled successfully.")

    return graph
