import logging

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from src.ingestion.document_loader import load_documents
from src.vectorstore.chroma_store import get_collection
from src.retrieval.keyword_search import BM25Retriever
from src.retrieval.hybrid_search import hybrid_search
from src.mcp_servers.employee_data import load_employee_data
from src.mcp_servers.reimbursement_data import load_reimbursement_data
from src.mcp_servers.leave_request_manager import ( submit_leave_request , get_leave_requests,process_leave_request)

# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# MCP Server
# --------------------------------------------------

mcp = MCPServer(
    "Enterprise Intelligence Hub",
    instructions=(
        "You provide access to company knowledge through "
        "the enterprise document search tool."
    )
)

employees = load_employee_data()
reimbursement_data = load_reimbursement_data()
# --------------------------------------------------
# Initialize RAG components once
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
# MCP Tool: Search Company Policies
# --------------------------------------------------

@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def search_company_policy(query: str) -> str:
    """
    Search company documents and HR policies.

    Use this tool when an employee asks questions
    about company policies, leave, reimbursement,
    employee information, or HR guidelines.

    Args:
        query: The employee's search question.

    Returns:
        Relevant document excerpts with source information.
    """

    if not isinstance(query, str) or not query.strip():
        return "Please provide a valid search query."

    logger.info("MCP tool called: search_company_policy")

    try:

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

            source = result.get(
                "source",
                "Unknown source"
            )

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

        return "An error occurred while searching company documents."

@mcp.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
def check_leave_balance(employee_id: str) -> str:
    """
    Check the available annual and casual leave balance for an employee.
    """

    employee_id = employee_id.strip().upper()

    if not employee_id:
        return "Error: Employee ID cannot be empty."

    employee = employees.get(employee_id)

    if employee is None:
        return f"Error: Employee with ID {employee_id} was not found."

    return (
        f"Leave Balance for {employee['name']} ({employee_id}):\n"
        f"Department: {employee['department']}\n"
        f"Annual Leave Available: {employee['annual_leave']} days\n"
        f"Casual Leave Available: {employee['casual_leave']} days"
    )


@mcp.tool(
    annotations=ToolAnnotations(
        read_only_hint=True,
        open_world_hint=False
    )
)
def get_employee_information(employee_id: str) -> str:
    """
    Retrieve basic employee information using employee ID.
    """

    if not employee_id or not employee_id.strip():
        return "Error: Employee ID cannot be empty."

    employee_id = employee_id.strip().upper()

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
    """
    Calculate eligible reimbursement based on company policy.
    """

    # Validate amount
    if amount <= 0:
        return "Error: Expense amount must be greater than zero."

    category = category.strip().lower()

    if not category:
        return "Error: Expense category cannot be empty."

    policy = reimbursement_data.get(category)

    if policy is None:
        return (
            f"Error: No reimbursement policy found "
            f"for category '{category}'."
        )

    # Check business travel approval
    if not approved_business_travel:
        return (
            "Reimbursement not eligible: "
            "The expense must be part of approved business travel."
        )

    # Check receipt
    if policy["receipt_required"] and not receipt_provided:
        return (
            "Reimbursement not eligible: "
            "A valid receipt is required."
        )

    # Calculate reimbursement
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
        f"Receipt Provided: Yes\n"
        f"Approved Business Travel: Yes"
    )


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
    """
    Submit an employee leave request after explicit confirmation.
    """

    if not confirmed:
        return (
            "Leave request was not submitted. "
            "Explicit employee confirmation is required."
        )

    return submit_leave_request(
        employee_id=employee_id,
        leave_type=leave_type,
        days=days
    )

@mcp.tool()
def get_leave_requests_tool(
    employee_id: str = "",
    status: str = ""
) -> str:
    """
    Retrieve leave requests, optionally filtered by employee ID and status.
    """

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

@mcp.tool(annotations=ToolAnnotations(
    read_only_hint=False,
    open_world_hint=False
))
def process_leave_request_tool(
    request_id: str,
    decision: str,
    confirmed: bool
) -> str:
    """
    Approve or reject a pending leave request.
    Requires explicit confirmation.
    """

    if not confirmed:
        return "Action cancelled. Admin confirmation is required."

    return process_leave_request(
        request_id=request_id,
        decision=decision
    )

# --------------------------------------------------
# Run MCP Server
# --------------------------------------------------

if __name__ == "__main__":

    logger.info("Starting Enterprise MCP Server...")

    mcp.run(transport="stdio")