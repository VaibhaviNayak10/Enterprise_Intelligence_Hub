import json
import shutil
import tempfile
from pathlib import Path

from src.mcp_servers import leave_request_manager as manager


def test_leave_approval():

    original_employee_path = manager.EMPLOYEE_DATA_PATH
    original_requests_path = manager.LEAVE_REQUESTS_PATH

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        test_employee_path = temp_dir / "employee_data.json"
        test_requests_path = temp_dir / "leave_requests.json"

        # Copy original data into temporary files
        shutil.copy(original_employee_path, test_employee_path)
        shutil.copy(original_requests_path, test_requests_path)

        # Redirect manager to temporary files
        manager.EMPLOYEE_DATA_PATH = test_employee_path
        manager.LEAVE_REQUESTS_PATH = test_requests_path

        try:
            employees = manager.load_json_file(test_employee_path)

            initial_balance = employees["EMP001"]["annual_leave"]

            print("Initial annual leave balance:", initial_balance)

            # Test approval
            request_id = "380104e4-fea7-4a6d-ac6b-7f316ba8278f"

            result = manager.process_leave_request(
                request_id=request_id,
                decision="approve"
            )

            print("\nApproval result:")
            print(result)

            updated_employees = manager.load_json_file(test_employee_path)

            updated_balance = updated_employees["EMP001"]["annual_leave"]

            print("\nUpdated annual leave balance:", updated_balance)

            assert updated_balance == initial_balance - 2

            # Test duplicate approval
            duplicate_result = manager.process_leave_request(
                request_id=request_id,
                decision="approve"
            )

            print("\nDuplicate approval result:")
            print(duplicate_result)

            assert "already been processed" in duplicate_result.lower()

            # Test rejection
            rejection_id = "23911d79-fc47-422e-af75-820d998992ad"

            balance_before_rejection = updated_balance

            rejection_result = manager.process_leave_request(
                request_id=rejection_id,
                decision="reject"
            )

            print("\nRejection result:")
            print(rejection_result)

            final_employees = manager.load_json_file(test_employee_path)

            final_balance = final_employees["EMP001"]["annual_leave"]

            assert final_balance == balance_before_rejection

            print("\nAll leave approval tests passed!")

        finally:
            manager.EMPLOYEE_DATA_PATH = original_employee_path
            manager.LEAVE_REQUESTS_PATH = original_requests_path


if __name__ == "__main__":
    test_leave_approval()
