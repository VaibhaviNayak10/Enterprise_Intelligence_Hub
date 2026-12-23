
import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMPLOYEE_DATA_PATH = PROJECT_ROOT / "data" / "employee_data.json"
LEAVE_REQUESTS_PATH = PROJECT_ROOT / "data" / "leave_requests.json"


def load_json_file(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json_file(file_path, data):

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def submit_leave_request(
    employee_id: str,
    leave_type: str,
    days: int
) -> str:

    if not employee_id or not employee_id.strip():
        return "Error: Employee ID cannot be empty."

    employee_id = employee_id.strip().upper()

    employees = load_json_file(EMPLOYEE_DATA_PATH)
    employee = employees.get(employee_id)

    if employee is None:
        return f"Error: Employee {employee_id} was not found."

    leave_type = leave_type.strip().lower()

    if leave_type not in ["annual", "casual"]:
        return "Error: Leave type must be annual or casual."

    if not isinstance(days, int) or isinstance(days, bool) or days <= 0:
        return "Error: Leave days must be a positive integer."

    balance_key = f"{leave_type}_leave"
    available_balance = employee[balance_key]

    if days > available_balance:
        return (
            f"Error: Insufficient {leave_type} leave balance. "
            f"Available: {available_balance} days."
        )

    leave_requests = load_json_file(LEAVE_REQUESTS_PATH)

    if not isinstance(leave_requests, list):
        return "Error: Leave request storage has an invalid format."

    request = {
        "request_id": str(uuid4()),
        "employee_id": employee_id,
        "employee_name": employee["name"],
        "leave_type": leave_type,
        "days": days,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "status": "Pending"
    }

    leave_requests.append(request)

    save_json_file(LEAVE_REQUESTS_PATH, leave_requests)

    return (
        "Leave request submitted successfully.\n"
        f"Request ID: {request['request_id']}\n"
        f"Employee: {employee['name']} ({employee_id})\n"
        f"Leave Type: {leave_type.title()}\n"
        f"Days Requested: {days}\n"
        "Status: Pending approval\n"
        "Your leave balance has not been reduced."
    )


def get_leave_requests(employee_id=None, status=None):

    requests = load_json_file(LEAVE_REQUESTS_PATH)

    if employee_id:
        employee_id = employee_id.strip().upper()

        requests = [
            request for request in requests
            if request["employee_id"] == employee_id
        ]

    if status:
        status = status.strip().lower()

        requests = [
            request for request in requests
            if request["status"].lower() == status
        ]

    return requests


def get_leave_request_by_id(request_id: str):

    if not request_id or not request_id.strip():
        return None

    requests = load_json_file(LEAVE_REQUESTS_PATH)

    for request in requests:

        if request["request_id"] == request_id.strip():
            return request

    return None


def process_leave_request(
    request_id: str,
    decision: str
) -> str:

    if not request_id or not request_id.strip():
        return "Error: Request ID cannot be empty."

    if not decision or not decision.strip():
        return "Error: Decision cannot be empty."

    decision = decision.strip().lower()

    # Normalize different decision formats from the LLM
    if decision in ["approved", "approval"]:
        decision = "approve"

    elif decision in ["rejected", "rejection"]:
        decision = "reject"

    if decision not in ["approve", "reject"]:
        return "Error: Decision must be approve or reject."

    requests = load_json_file(LEAVE_REQUESTS_PATH)

    request = None

    for item in requests:

        if item["request_id"] == request_id.strip():
            request = item
            break

    if request is None:
        return "Error: Leave request not found."

    if request["status"].lower() != "pending":

        return (
            "Error: This request has already been processed. "
            f"Current status: {request['status']}"
        )

    employees = load_json_file(EMPLOYEE_DATA_PATH)

    employee_id = request["employee_id"]
    employee = employees.get(employee_id)

    if employee is None:
        return "Error: Employee record not found."

    if decision == "approve":

        balance_key = f"{request['leave_type']}_leave"

        current_balance = employee[balance_key]
        requested_days = request["days"]

        if requested_days > current_balance:

            return (
                "Error: Insufficient leave balance for approval. "
                f"Available: {current_balance} days."
            )

        employee[balance_key] -= requested_days

        request["status"] = "Approved"

        save_json_file(EMPLOYEE_DATA_PATH, employees)

    else:

        request["status"] = "Rejected"

    save_json_file(LEAVE_REQUESTS_PATH, requests)

    return (
        f"Leave request {decision}d successfully.\n"
        f"Employee: {request['employee_name']} ({employee_id})\n"
        f"Leave Type: {request['leave_type']}\n"
        f"Days: {request['days']}\n"
        f"Final Status: {request['status']}"
    )


if __name__ == "__main__":

    requests = get_leave_requests(
        employee_id="EMP001",
        status="Pending"
    )

    print("\nPending Leave Requests:\n")

    for request in requests:

        print(request)
        print("-" * 50)
