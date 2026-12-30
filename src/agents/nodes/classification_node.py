
import logging
import re

from src.agents.state import AgentState

logger = logging.getLogger(__name__)


ENTERPRISE_OPERATION_KEYWORDS = [
    "leave balance",
    "leave balances",
    "remaining leave",
    "leave available",
    "leave availability",
    "apply for leave",
    "request leave",
    "submit leave request",
    "approve leave",
    "reject leave",
    "process leave request",
    "leave request status",
    "reimbursement status",
    "submit reimbursement",
    "approve reimbursement",
    "reject reimbursement",
    "employee details",
    "get employee details",
    "employee information",
    "my reimbursement",
    "reimbursement request",
]


KNOWLEDGE_KEYWORDS = [
    "policy",
    "policies",
    "handbook",
    "guidelines",
    "rules",
    "procedure",
    "probation period",
    "working hours",
    "working week",
    "annual leave entitlement",
    "casual leave entitlement",
    "holiday",
    "benefits",
    "eligibility",
]


def normalize_question(question: str) -> str:
    """Normalize user input for consistent classification."""

    return re.sub(r"\s+", " ", question.lower().strip())


def is_leave_operation(question: str) -> bool:
    """Identify requests to perform leave operations."""

    leave_action_patterns = [
        r"\b(request|apply|submit|book|take)\b.*\bleave\b",
        r"\bleave\b.*\b(request|apply|submit|book)\b",
        r"\b(cancel|withdraw)\b.*\bleave request\b",
        r"\b(approve|reject|process)\b.*\bleave\b",
        r"\b(i want|i need|i would like|i wish)\b.*\bleave\b",
        r"\b(i am planning|i plan)\b.*\bleave\b",
    ]

    return any(
        re.search(pattern, question)
        for pattern in leave_action_patterns
    )


def classification_node(state: AgentState) -> dict:
    question = normalize_question(state["question"])

    # Continue an existing incomplete leave request.
    if state.get("leave_collection_active", False):

        logger.info(
            "Continuing an existing multi-turn leave request."
        )

        return {
            "query_type": "enterprise",
            "execution_status": "query_classified",
        }

    if (
        is_leave_operation(question)
        or any(
            keyword in question
            for keyword in ENTERPRISE_OPERATION_KEYWORDS
        )
    ):
        query_type = "enterprise"

    elif any(
        keyword in question
        for keyword in KNOWLEDGE_KEYWORDS
    ):
        query_type = "knowledge"

    else:
        query_type = "knowledge"

    logger.info("Query classified as: %s", query_type)

    return {
        "query_type": query_type,
        "execution_status": "query_classified",
    }
