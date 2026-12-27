
import logging
import math

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from src.ingestion.document_loader import load_documents
from src.vectorstore.chroma_store import get_collection
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.hybrid_search import hybrid_search

from src.mcp_servers.employee_data import load_employee_data
from src.mcp_servers.reimbursement_data import load_reimbursement_data

from src.mcp_servers.leave_request_manager import (
    submit_leave_request,
    get_leave_requests,
    process_leave_request
)

from src.mcp_servers.auth import (
    authenticate_admin,
    is_admin_authenticated
)


# --------------------------------------------------
# Logging
# --------------------------------------------------

import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "mcp_server.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            LOG_FILE,
            encoding="utf-8"
        )
    ],
    force=True
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# MCP Server
# --------------------------------------------------

mcp = MCPServer(
    "Enterprise Intelligence Hub",
    instructions=(
        "You provide access to company knowledge through "
        "enterprise document search and employee management tools."
    )
)

employees = load_employee_data()
reimbursement_data = load_reimbursement_data()


# --------------------------------------------------
# Initialize RAG Components
# --------------------------------------------------

logger.info("Loading enterprise documents...")

chunks = load_documents()

if not chunks:
    raise RuntimeError("No enterprise documents found.")

logger.info("Checking ChromaDB synchronization...")

collection = get_collection()
stored_data = collection.get(include=[])

stored_ids = set(stored_data["ids"])
current_ids = {chunk["id"] for chunk in chunks}

if stored_ids != current_ids:
    raise RuntimeError(
        "ChromaDB is not synchronized. "
        "Run index_documents.py first."
    )

logger.info("Initializing BM25 retriever...")

bm25_retriever = BM25Retriever(chunks)

logger.info("RAG components initialized successfully.")


# --------------------------------------------------
# MCP Tool: Administrator Authentication
# --------------------------------------------------

@mcp.tool()
def authenticate_admin_tool(
    username: str,
    password: str
) -> str:
    """Authenticate an administrator before sensitive operations."""

    if not isinstance(username, str) or not username.strip():
        return "Error: Administrator username cannot be empty."

    if not isinstance(password, str) or not password:
        return "Error: Administrator password cannot be empty."

    try:
        success, message = authenticate_admin(
            username=username,
            password=password
        )

        if not success:
            logger.warning("Administrator authentication failed.")

        return message

    except Exception:
        logger.exception("Administrator authentication error.")
        return "Error: Administrator authentication failed."


# --------------------------------------------------
# MCP Tool: Search Company Policies
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def search_company_policy(query: str) -> str:
    """Search company documents and HR policies."""

    if not isinstance(query, str) or not query.strip():
        return "Error: Please provide a valid search query."

    try:
        logger.info("MCP tool called: search_company_policy")

        results = hybrid_search(
            query=query.strip(),
            chunks=chunks,
            bm25_retriever=bm25_retriever,
            top_k=5,
            candidate_k=20,
            rerank=True,
            rewrite=True,
            min_rerank_score=None
        )

        if not results:
            return "No relevant company documents were found."

        response_parts = []

        for index, result in enumerate(results, start=1):

            source = result.get("source", "Unknown source")
            metadata = result.get("metadata", {})
            page_number = metadata.get("page_number")

            source_info = f"Source: {source}"

            if page_number is not None:
                source_info += f" | Page: {page_number}"

            response_parts.append(
                f"Result {index}\n"
                f"{source_info}\n"
                f"Content: {result.get('text', '')}"
            )

        return "\n\n".join(response_parts)

    except Exception:
        logger.exception("MCP document search failed.")
        return "Error: An unexpected error occurred while searching documents."


# --------------------------------------------------
# MCP Tool: Check Leave Balance
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def check_leave_balance(employee_id: str) -> str:
    """Check available annual and casual leave balance."""

    if not isinstance(employee_id, str) or not employee_id.strip():
        return "Error: Employee ID cannot be empty."

    employee_id = employee_id.strip().upper()

    try:
        employee = employees.get(employee_id)

        if employee is None:
            return f"Error: Employee with ID {employee_id} was not found."

        return (
            f"Leave Balance for {employee['name']} ({employee_id}):\n"
            f"Department: {employee['department']}\n"
            f"Annual Leave Available: {employee['annual_leave']} days\n"
            f"Casual Leave Available: {employee['casual_leave']} days"
        )

    except Exception:
        logger.exception("Leave balance lookup failed.")
        return "Error: Unable to retrieve leave balance."


# --------------------------------------------------
# MCP Tool: Employee Information
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def get_employee_information(employee_id: str) -> str:
    """Retrieve employee information using employee ID."""

    if not isinstance(employee_id, str) or not employee_id.strip():
        return "Error: Employee ID cannot be empty."

    employee_id = employee_id.strip().upper()

    try:
        employee = employees.get(employee_id)

        if employee is None:
            return f"Error: Employee with ID {employee_id} was not found."

        return (
            f"Employee Information:\n"
            f"Employee ID: {employee_id}\n"
            f"Name: {employee['name']}\n"
            f"Department: {employee['department']}\n"
            f"Annual Leave Balance: {employee['annual_leave']} days\n"
            f"Casual Leave Balance: {employee['casual_leave']} days"
        )

    except Exception:
        logger.exception("Employee information lookup failed.")
        return "Error: Unable to retrieve employee information."


# --------------------------------------------------
# MCP Tool: Calculate Reimbursement
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def calculate_reimbursement(
    amount: float,
    category: str,
    receipt_provided: bool,
    approved_business_travel: bool
) -> str:
    """Calculate eligible reimbursement based on company policy."""

    if (
        isinstance(amount, bool)
        or not isinstance(amount, (int, float))
        or not math.isfinite(amount)
    ):
        return "Error: Expense amount must be a valid number."

    if amount <= 0:
        return "Error: Expense amount must be greater than zero."

    if not isinstance(category, str) or not category.strip():
        return "Error: Expense category cannot be empty."

    if not isinstance(receipt_provided, bool):
        return "Error: Receipt status must be boolean."

    if not isinstance(approved_business_travel, bool):
        return "Error: Business travel approval must be boolean."

    try:
        category = category.strip().lower()
        policy = reimbursement_data.get(category)

        if policy is None:
            return (
                f"Error: No reimbursement policy found "
                f"for category '{category}'."
            )

        if not approved_business_travel:
            return (
                "Reimbursement not eligible: "
                "The expense must be part of approved business travel."
            )

        if policy["receipt_required"] and not receipt_provided:
            return (
                "Reimbursement not eligible: "
                "A valid receipt is required."
            )

        daily_limit = policy["daily_limit"]

        eligible_amount = min(amount, daily_limit)
        excess_amount = max(0, amount - daily_limit)

        return (
            f"Reimbursement Calculation:\n"
            f"Category: {category.title()}\n"
            f"Expense Amount: Rs. {amount:.2f}\n"
            f"Daily Limit: Rs. {daily_limit:.2f}\n"
            f"Eligible Reimbursement: Rs. {eligible_amount:.2f}\n"
            f"Excess Amount: Rs. {excess_amount:.2f}\n"
            f"Receipt Provided: {'Yes' if receipt_provided else 'No'}\n"
            f"Approved Business Travel: Yes"
        )

    except Exception:
        logger.exception("Reimbursement calculation failed.")
        return "Error: Unable to calculate reimbursement."


# --------------------------------------------------
# MCP Tool: Request Leave
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=False,
        open_world_hint=False
    )
)
def request_leave(
    employee_id: str,
    leave_type: str,
    days: int,
    confirmed: bool
) -> str:
    """Submit an employee leave request after confirmation."""

    if not isinstance(confirmed, bool) or not confirmed:
        return (
            "Leave request was not submitted. "
            "Explicit employee confirmation is required."
        )

    if not isinstance(employee_id, str) or not employee_id.strip():
        return "Error: Employee ID cannot be empty."

    if not isinstance(leave_type, str) or not leave_type.strip():
        return "Error: Leave type cannot be empty."

    if (
        isinstance(days, bool)
        or not isinstance(days, int)
        or days <= 0
    ):
        return "Error: Leave days must be a positive integer."

    try:
        return submit_leave_request(
            employee_id=employee_id.strip().upper(),
            leave_type=leave_type.strip().lower(),
            days=days
        )

    except Exception:
        logger.exception("Leave request submission failed.")
        return "Error: Unable to submit leave request."


# --------------------------------------------------
# MCP Tool: Get Leave Requests
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def get_leave_requests_tool(
    employee_id: str = "",
    status: str = ""
) -> str:
    """Retrieve leave requests with optional filters."""

    if not isinstance(employee_id, str):
        return "Error: Invalid employee ID."

    if not isinstance(status, str):
        return "Error: Invalid request status."

    try:
        requests = get_leave_requests(
            employee_id=employee_id or None,
            status=status or None
        )

        if not requests:
            return "No matching leave requests found."

        output = []

        for request in requests:
            output.append(
                f"Request ID: {request['request_id']}\n"
                f"Employee: {request['employee_name']} "
                f"({request['employee_id']})\n"
                f"Leave Type: {request['leave_type']}\n"
                f"Days: {request['days']}\n"
                f"Submitted: {request['submitted_at']}\n"
                f"Status: {request['status']}"
            )

        return "\n\n".join(output)

    except Exception:
        logger.exception("Leave request retrieval failed.")
        return "Error: Unable to retrieve leave requests."


# --------------------------------------------------
# MCP Tool: Approve / Reject Leave Request
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=False,
        open_world_hint=False
    )
)
def process_leave_request_tool(
    request_id: str,
    decision: str,
    confirmed: bool
) -> str:
    """
    Approve or reject a pending leave request.

    Requires an authenticated administrator and
    explicit confirmation.
    """

    # Server-side authorization
    try:
        if not is_admin_authenticated():
            logger.warning(
                "Unauthorized leave processing attempt."
            )

            return (
                "Unauthorized: Administrator authentication "
                "is required for this operation."
            )

    except Exception:
        logger.exception("Administrator authorization check failed.")
        return "Error: Unable to verify administrator authorization."

    if not isinstance(confirmed, bool) or not confirmed:
        return "Action cancelled. Admin confirmation is required."

    if not isinstance(request_id, str) or not request_id.strip():
        return "Error: Request ID cannot be empty."

    if not isinstance(decision, str) or not decision.strip():
        return "Error: Invalid leave decision."

    decision = decision.strip().lower()

    if decision not in ("approve", "reject"):
        return "Error: Decision must be approve or reject."

    try:
        logger.info(
            "Administrator processing leave request: %s",
            request_id.strip()
        )

        return process_leave_request(
            request_id=request_id.strip(),
            decision=decision
        )

    except Exception:
        logger.exception("Leave request processing failed.")
        return "Error: Unable to process leave request."


# --------------------------------------------------
# Run MCP Server
# --------------------------------------------------

if __name__ == "__main__":

    logger.info("Starting Enterprise MCP Server...")

    mcp.run(transport="stdio")
