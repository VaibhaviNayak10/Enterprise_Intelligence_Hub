
import json
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.mcp_servers import leave_request_manager as manager


def test_leave_approval():

    original_employee_path = manager.EMPLOYEE_DATA_PATH
    original_requests_path = manager.LEAVE_REQUESTS_PATH

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        test_employee_path = temp_dir / "employee_data.json"
        test_requests_path = temp_dir / "leave_requests.json"

        manager.EMPLOYEE_DATA_PATH = test_employee_path
        manager.LEAVE_REQUESTS_PATH = test_requests_path

        try:
            employees = {
                "EMP001": {
                    "name": "Rahul",
                    "department": "Engineering",
                    "annual_leave": 10,
                    "casual_leave": 5
                }
            }

            approval_id = str(uuid.uuid4())
            rejection_id = str(uuid.uuid4())

            submitted_at = datetime.now(timezone.utc).isoformat()

            leave_requests = [
                {
                    "request_id": approval_id,
                    "employee_id": "EMP001",
                    "employee_name": "Rahul",
                    "leave_type": "annual",
                    "days": 2,
                    "start_date": "2027-01-15",
                    "reason": "Test approval",
                    "status": "Pending",
                    "submitted_at": submitted_at
                },
                {
                    "request_id": rejection_id,
                    "employee_id": "EMP001",
                    "employee_name": "Rahul",
                    "leave_type": "annual",
                    "days": 2,
                    "start_date": "2027-01-20",
                    "reason": "Test rejection",
                    "status": "Pending",
                    "submitted_at": submitted_at
                }
            ]

            with open(test_employee_path, "w", encoding="utf-8") as file:
                json.dump(employees, file, indent=4)

            with open(test_requests_path, "w", encoding="utf-8") as file:
                json.dump(leave_requests, file, indent=4)

            initial_balance = 10

            # Test approval
            approval_result = manager.process_leave_request(
                request_id=approval_id,
                decision="approve"
            )

            print("\nApproval result:")
            print(approval_result)

            updated_employees = manager.load_json_file(test_employee_path)
            updated_balance = updated_employees["EMP001"]["annual_leave"]

            assert "approved successfully" in approval_result.lower()
            assert updated_balance == initial_balance - 2

            updated_requests = manager.load_json_file(test_requests_path)

            approved_request = next(
                request for request in updated_requests
                if request["request_id"] == approval_id
            )

            assert approved_request["status"].lower() == "approved"

            # Test duplicate approval
            duplicate_result = manager.process_leave_request(
                request_id=approval_id,
                decision="approve"
            )

            print("\nDuplicate approval result:")
            print(duplicate_result)

            assert "already been processed" in duplicate_result.lower()

            assert (
                manager.load_json_file(test_employee_path)["EMP001"]["annual_leave"]
                == 8
            )

            # Test rejection
            rejection_result = manager.process_leave_request(
                request_id=rejection_id,
                decision="reject"
            )

            print("\nRejection result:")
            print(rejection_result)

            final_employees = manager.load_json_file(test_employee_path)
            final_balance = final_employees["EMP001"]["annual_leave"]

            assert "rejected successfully" in rejection_result.lower()
            assert final_balance == 8

            final_requests = manager.load_json_file(test_requests_path)

            rejected_request = next(
                request for request in final_requests
                if request["request_id"] == rejection_id
            )

            assert rejected_request["status"].lower() == "rejected"

            print("\nAll leave approval tests passed!")

        finally:
            manager.EMPLOYEE_DATA_PATH = original_employee_path
            manager.LEAVE_REQUESTS_PATH = original_requests_path


if __name__ == "__main__":
    test_leave_approval()
