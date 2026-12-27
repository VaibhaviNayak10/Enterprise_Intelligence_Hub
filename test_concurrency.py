
import json
import multiprocessing
from pathlib import Path

import pytest

from src.mcp_servers import leave_request_manager as manager


def _approve_request_worker(
    employee_path,
    requests_path,
    journal_path,
    lock_path,
    request_id,
    result_queue
):
    """
    Worker executed in a separate process.

    Each process configures its own data paths and attempts
    to approve a leave request.
    """

    from src.mcp_servers import leave_request_manager

    leave_request_manager.EMPLOYEE_DATA_PATH = Path(employee_path)
    leave_request_manager.LEAVE_REQUESTS_PATH = Path(requests_path)
    leave_request_manager.TRANSACTION_JOURNAL_PATH = Path(journal_path)
    leave_request_manager.LOCK_FILE_PATH = Path(lock_path)

    try:
        result = leave_request_manager.process_leave_request(
            request_id,
            "approve"
        )

        result_queue.put(result)

    except Exception as error:
        result_queue.put(f"WORKER ERROR: {error}")


@pytest.fixture
def concurrent_data(tmp_path, monkeypatch):
    """Prepare isolated data files for concurrent process tests."""

    data_dir = tmp_path / "data"
    data_dir.mkdir()

    employee_path = data_dir / "employee_data.json"
    requests_path = data_dir / "leave_requests.json"
    journal_path = data_dir / ".leave_transaction.json"
    lock_path = data_dir / ".leave_data.lock"

    employees = {
        "EMP001": {
            "name": "Rahul",
            "department": "Engineering",
            "annual_leave": 2,
            "casual_leave": 5
        }
    }

    requests = [
        {
            "request_id": "380104e4-fc7a-4a6d-ac6b-7f316ba8278f",
            "employee_id": "EMP001",
            "employee_name": "Rahul",
            "leave_type": "annual",
            "days": 2,
            "submitted_at": "2026-12-22T11:33:27+00:00",
            "status": "Pending"
        },
        {
            "request_id": "23911d79-fc47-422e-af75-820d998992ad",
            "employee_id": "EMP001",
            "employee_name": "Rahul",
            "leave_type": "annual",
            "days": 2,
            "submitted_at": "2026-12-22T11:39:32+00:00",
            "status": "Pending"
        }
    ]

    employee_path.write_text(
        json.dumps(employees, indent=4),
        encoding="utf-8"
    )

    requests_path.write_text(
        json.dumps(requests, indent=4),
        encoding="utf-8"
    )

    monkeypatch.setattr(manager, "EMPLOYEE_DATA_PATH", employee_path)
    monkeypatch.setattr(manager, "LEAVE_REQUESTS_PATH", requests_path)
    monkeypatch.setattr(manager, "TRANSACTION_JOURNAL_PATH", journal_path)
    monkeypatch.setattr(manager, "LOCK_FILE_PATH", lock_path)

    return {
        "employee_path": employee_path,
        "requests_path": requests_path,
        "journal_path": journal_path,
        "lock_path": lock_path,
        "request_ids": [
            "380104e4-fc7a-4a6d-ac6b-7f316ba8278f",
            "23911d79-fc47-422e-af75-820d998992ad"
        ]
    }


def test_concurrent_approvals_do_not_overspend_leave(
    concurrent_data
):
    """
    Two separate processes attempt to approve two requests
    requiring more leave than the employee has available.

    Only one approval should succeed.
    """

    files = concurrent_data

    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()

    processes = []

    for request_id in files["request_ids"]:

        process = context.Process(
            target=_approve_request_worker,
            args=(
                str(files["employee_path"]),
                str(files["requests_path"]),
                str(files["journal_path"]),
                str(files["lock_path"]),
                request_id,
                result_queue
            )
        )

        processes.append(process)

    for process in processes:
        process.start()

    for process in processes:
        process.join(timeout=30)

    for process in processes:

        if process.is_alive():
            process.terminate()
            process.join()
            pytest.fail("Concurrent approval process timed out.")

        assert process.exitcode == 0

    results = [
        result_queue.get(timeout=5)
        for _ in processes
    ]

    result_queue.close()

    assert sum(
        "approved successfully" in result.lower()
        for result in results
    ) == 1

    assert sum(
        "insufficient leave balance" in result.lower()
        for result in results
    ) == 1

    employees = json.loads(
        files["employee_path"].read_text(encoding="utf-8")
    )

    requests = json.loads(
        files["requests_path"].read_text(encoding="utf-8")
    )

    # The employee must not have a negative balance.
    assert employees["EMP001"]["annual_leave"] == 0

    statuses = [
        request["status"]
        for request in requests
    ]

    assert statuses.count("Approved") == 1
    assert statuses.count("Pending") == 1

    assert not files["journal_path"].exists()
