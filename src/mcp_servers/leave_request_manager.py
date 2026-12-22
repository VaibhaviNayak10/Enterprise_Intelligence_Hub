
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

    # Validate employee ID
    if not employee_id or not employee_id.strip():
        return "Error: Employee ID cannot be empty."

    employee_id = employee_id.strip().upper()

    employees = load_json_file(EMPLOYEE_DATA_PATH)

    employee = employees.get(employee_id)

    if employee is None:
        return f"Error: Employee {employee_id} was not found."

    # Validate leave type
    leave_type = leave_type.strip().lower()

    if leave_type not in ["annual", "casual"]:
        return "Error: Leave type must be annual or casual."

    # Validate number of days
    if not isinstance(days, int) or isinstance(days, bool) or days <= 0:
        return "Error: Leave days must be a positive integer."

    # Check available balance
    balance_key = f"{leave_type}_leave"

    available_balance = employee[balance_key]

    if days > available_balance:
        return (
            f"Error: Insufficient {leave_type} leave balance. "
            f"Available: {available_balance} days."
        )

    # Load existing requests
    leave_requests = load_json_file(LEAVE_REQUESTS_PATH)

    if not isinstance(leave_requests, list):
        return "Error: Leave request storage has an invalid format."

    # Create request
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
    """
    Retrieve leave requests with optional employee ID and status filters.
    """
    
    requests = load_json_file(LEAVE_REQUESTS_PATH)

    if employee_id:
        requests = [
            request for request in requests
            if request["employee_id"] == employee_id
        ]

    if status:
        requests = [
            request for request in requests
            if request["status"].lower() == status.lower()
        ]

    return requests

if __name__ == "__main__":

    requests = get_leave_requests(
        employee_id="EMP001",
        status="Pending"
    )

    print("\nPending Leave Requests:\n")

    for request in requests:
        print(request)
        print("-" * 50)
