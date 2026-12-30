
import logging
import math

from pathlib import Path

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from src.ingestion.document_loader import load_documents
from src.vectorstore.chroma_store import get_collection
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.hybrid_search import hybrid_search

from src.mcp_servers.employee_data import load_employee_data
from src.mcp_servers.employee_auth import verify_employee_token
from src.mcp_servers.reimbursement_data import load_reimbursement_data

from src.mcp_servers.leave_request_manager import (
    submit_leave_request,
    get_leave_requests,
    process_leave_request
)

from src.mcp_servers.auth import (
    authenticate_admin,
    is_admin_authenticated,
    verify_admin_session_token
)


# --------------------------------------------------
# Logging
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "mcp_server.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding="utf-8")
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
        "enterprise document search and employee management tools. "
        "Employee operations require an authenticated employee session. "
        "Administrator operations require separate administrator "
        "authentication."
    )
)

reimbursement_data = load_reimbursement_data()


# --------------------------------------------------
# Employee Authorization Helpers
# --------------------------------------------------

def _require_employee(session_token: str):
    """
    Verify the employee session using the authentication module.

    Never trust employee identity supplied by the LLM.
    """

    if not isinstance(session_token, str) or not session_token:
        return None

    valid, identity = verify_employee_token(session_token)

    if not valid or not identity:
        logger.warning("Rejected request with invalid employee session.")
        return None

    return identity


def _resolve_employee_id(employee_id: str, identity: dict):
    """
    Resolve employee identity from the verified session.

    A supplied employee ID must match the authenticated identity.
    """

    authenticated_id = identity["employee_id"]

    if employee_id and not isinstance(employee_id, str):
        return None

    if employee_id:
        requested_id = employee_id.strip().upper()

        if requested_id != authenticated_id:
            logger.warning(
                "Employee attempted cross-account access: %s",
                authenticated_id
            )
            return None

    return authenticated_id


def _unauthorized():
    return (
        "Unauthorized: A valid authenticated employee session "
        "is required for this operation."
    )


# --------------------------------------------------
# Administrator Authorization Helpers
# --------------------------------------------------

def _require_admin(admin_session_token: str = "") -> bool:
    """
    Verify administrator authorization.

    FastAPI requests use signed administrator session tokens.

    Existing CLI operations retain process-local authentication.

    An invalid supplied token never falls back to CLI authentication.
    """

    if admin_session_token:
        valid, username = verify_admin_session_token(
            admin_session_token
        )

        if not valid or not username:
            logger.warning(
                "Rejected request with invalid administrator session."
            )
            return False

        return True

    # Preserve existing CLI authentication.
    return is_admin_authenticated()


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
# Administrator Authentication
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
# Search Company Policies
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def search_company_policy(
    query: str,
    session_token: str = ""
) -> str:
    """Search company documents and HR policies."""

    identity = _require_employee(session_token)

    if not identity:
        return _unauthorized()

    if not isinstance(query, str) or not query.strip():
        return "Error: Please provide a valid search query."

    try:
        logger.info(
            "Policy search requested by employee: %s",
            identity["employee_id"]
        )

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
        return (
            "Error: An unexpected error occurred "
            "while searching documents."
        )


# --------------------------------------------------
# Check Leave Balance
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def check_leave_balance(
    employee_id: str = "",
    session_token: str = ""
) -> str:
    """Check the authenticated employee's leave balance."""

    identity = _require_employee(session_token)

    if not identity:
        return _unauthorized()

    resolved_id = _resolve_employee_id(employee_id, identity)

    if not resolved_id:
        return (
            "Unauthorized: You cannot access another "
            "employee's balance."
        )

    try:
        employees = load_employee_data()
        employee = employees.get(resolved_id)

        if employee is None:
            return "Error: Employee record was not found."

        return (
            f"Leave Balance for {employee['name']} ({resolved_id}):\n"
            f"Department: {employee['department']}\n"
            f"Annual Leave Available: {employee['annual_leave']} days\n"
            f"Casual Leave Available: {employee['casual_leave']} days"
        )

    except Exception:
        logger.exception("Leave balance lookup failed.")
        return "Error: Unable to retrieve leave balance."


# --------------------------------------------------
# Employee Information
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def get_employee_information(
    employee_id: str = "",
    session_token: str = ""
) -> str:
    """Retrieve information belonging to the authenticated employee."""

    identity = _require_employee(session_token)

    if not identity:
        return _unauthorized()

    resolved_id = _resolve_employee_id(employee_id, identity)

    if not resolved_id:
        return (
            "Unauthorized: You cannot access another "
            "employee's information."
        )

    try:
        employees = load_employee_data()
        employee = employees.get(resolved_id)

        if employee is None:
            return "Error: Employee record was not found."

        return (
            f"Employee Information:\n"
            f"Employee ID: {resolved_id}\n"
            f"Name: {employee['name']}\n"
            f"Department: {employee['department']}\n"
            f"Annual Leave Balance: {employee['annual_leave']} days\n"
            f"Casual Leave Balance: {employee['casual_leave']} days"
        )

    except Exception:
        logger.exception("Employee information lookup failed.")
        return "Error: Unable to retrieve employee information."


# --------------------------------------------------
# Calculate Reimbursement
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
    approved_business_travel: bool,
    session_token: str = ""
) -> str:
    """Calculate reimbursement eligibility using company policy."""

    identity = _require_employee(session_token)

    if not identity:
        return _unauthorized()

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

        logger.info(
            "Reimbursement calculation requested by employee: %s",
            identity["employee_id"]
        )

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
# Request Leave
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=False,
        open_world_hint=False
    )
)
def request_leave(
    employee_id: str = "",
    leave_type: str = "",
    days: int = 0,
    confirmed: bool = False,
    session_token: str = ""
) -> str:
    """Submit a leave request for the authenticated employee."""

    identity = _require_employee(session_token)

    if not identity:
        return _unauthorized()

    resolved_id = _resolve_employee_id(employee_id, identity)

    if not resolved_id:
        return (
            "Unauthorized: You cannot submit a request "
            "for another employee."
        )

    if not isinstance(confirmed, bool) or not confirmed:
        return (
            "Leave request was not submitted. "
            "Explicit employee confirmation is required."
        )

    if not isinstance(leave_type, str) or not leave_type.strip():
        return "Error: Leave type cannot be empty."

    if (
        isinstance(days, bool)
        or not isinstance(days, int)
        or days <= 0
    ):
        return "Error: Leave days must be a positive integer."

    try:
        logger.info(
            "Leave submission requested by employee: %s",
            resolved_id
        )

        return submit_leave_request(
            employee_id=resolved_id,
            leave_type=leave_type.strip().lower(),
            days=days
        )

    except Exception:
        logger.exception("Leave request submission failed.")
        return "Error: Unable to submit leave request."


# --------------------------------------------------
# Get Leave Requests - Employee Only
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def get_leave_requests_tool(
    employee_id: str = "",
    status: str = "",
    session_token: str = ""
) -> str:
    """Retrieve leave requests belonging to the authenticated employee."""

    identity = _require_employee(session_token)

    if not identity:
        return _unauthorized()

    resolved_id = _resolve_employee_id(employee_id, identity)

    if not resolved_id:
        return (
            "Unauthorized: You cannot access another "
            "employee's requests."
        )

    if not isinstance(status, str):
        return "Error: Invalid request status."

    try:
        requests = get_leave_requests(
            employee_id=resolved_id,
            status=status.strip() or None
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
# Get Pending Leave Requests - Administrator Only
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def get_pending_leave_requests_admin_tool(
    admin_session_token: str = ""
) -> str:
    """
    Retrieve all pending leave requests.

    Requires administrator authentication.
    """

    try:
        if not _require_admin(admin_session_token):
            logger.warning(
                "Unauthorized attempt to retrieve pending leave requests."
            )

            return (
                "Unauthorized: Administrator authentication "
                "is required for this operation."
            )

        logger.info("Administrator retrieving pending leave requests.")

        requests = get_leave_requests(
            employee_id="",
            status="pending"
        )

        if not requests:
            return "There are currently no pending leave requests."

        output = [
            f"Total pending leave requests: {len(requests)}"
        ]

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
        logger.exception(
            "Administrator pending leave request retrieval failed."
        )
        return "Error: Unable to retrieve pending leave requests."


# --------------------------------------------------
# Process Leave Request - Administrator Only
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
    confirmed: bool,
    admin_session_token: str = ""
) -> str:
    """
    Approve or reject a pending leave request.

    Requires authenticated administrator authorization
    and explicit confirmation.
    """

    try:
        if not _require_admin(admin_session_token):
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
