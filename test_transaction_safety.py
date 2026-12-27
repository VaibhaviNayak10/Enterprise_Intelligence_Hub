
import json
import os

import pytest

from src.mcp_servers import leave_request_manager as manager


@pytest.fixture
def transaction_files(tmp_path, monkeypatch):
    """Create isolated JSON files for transaction testing."""

    data_dir = tmp_path / "data"
    data_dir.mkdir()

    employee_path = data_dir / "employee_data.json"
    leave_path = data_dir / "leave_requests.json"
    journal_path = data_dir / ".leave_transaction.json"

    original_employees = {
        "EMP001": {
            "name": "Rahul",
            "department": "Engineering",
            "annual_leave": 10,
            "casual_leave": 5
        }
    }

    original_requests = [
        {
            "request_id": "380104e4-fc7a-4a6d-ac6b-7f316ba8278f",
            "employee_id": "EMP001",
            "employee_name": "Rahul",
            "leave_type": "annual",
            "days": 2,
            "submitted_at": "2026-12-22T11:33:27+00:00",
            "status": "Pending"
        }
    ]

    employee_path.write_text(
        json.dumps(original_employees, indent=4),
        encoding="utf-8"
    )

    leave_path.write_text(
        json.dumps(original_requests, indent=4),
        encoding="utf-8"
    )

    monkeypatch.setattr(
        manager,
        "EMPLOYEE_DATA_PATH",
        employee_path
    )

    monkeypatch.setattr(
        manager,
        "LEAVE_REQUESTS_PATH",
        leave_path
    )

    monkeypatch.setattr(
        manager,
        "TRANSACTION_JOURNAL_PATH",
        journal_path
    )

    return {
        "employee_path": employee_path,
        "leave_path": leave_path,
        "journal_path": journal_path,
        "original_employees": original_employees,
        "original_requests": original_requests
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_successful_multi_file_transaction(transaction_files):
    """Both files should be updated when the transaction succeeds."""

    files = transaction_files

    updated_employees = {
        "EMP001": {
            "name": "Rahul",
            "department": "Engineering",
            "annual_leave": 8,
            "casual_leave": 5
        }
    }

    updated_requests = [
        {
            **files["original_requests"][0],
            "status": "Approved"
        }
    ]

    manager.commit_json_transaction({
        files["employee_path"]: updated_employees,
        files["leave_path"]: updated_requests
    })

    assert read_json(files["employee_path"]) == updated_employees
    assert read_json(files["leave_path"]) == updated_requests

    assert not files["journal_path"].exists()


def test_failed_transaction_restores_both_files(
    transaction_files,
    monkeypatch
):
    """A failure during the second replacement must roll back both files."""

    files = transaction_files

    original_employees = files["original_employees"]
    original_requests = files["original_requests"]

    updated_employees = {
        "EMP001": {
            "name": "Rahul",
            "department": "Engineering",
            "annual_leave": 8,
            "casual_leave": 5
        }
    }

    updated_requests = [
        {
            **original_requests[0],
            "status": "Approved"
        }
    ]

    real_replace = os.replace
    failure_triggered = False

    def failing_replace(source, destination):

        nonlocal failure_triggered

        destination = manager.Path(destination)

        if (
            destination == files["leave_path"]
            and not failure_triggered
        ):
            failure_triggered = True
            raise OSError("Simulated file replacement failure")

        return real_replace(source, destination)

    monkeypatch.setattr(manager.os, "replace", failing_replace)

    with pytest.raises(RuntimeError, match="Transaction failed"):
        manager.commit_json_transaction({
            files["employee_path"]: updated_employees,
            files["leave_path"]: updated_requests
        })

    assert failure_triggered

    assert read_json(files["employee_path"]) == original_employees
    assert read_json(files["leave_path"]) == original_requests

    assert not files["journal_path"].exists()


def test_recovery_restores_interrupted_transaction(transaction_files):
    """A pending journal should restore the original files."""

    files = transaction_files

    transaction_id = "testtransaction123"

    employee_backup = (
        files["employee_path"].parent
        / f".employee_data.json.{transaction_id}.bak"
    )

    leave_backup = (
        files["leave_path"].parent
        / f".leave_requests.json.{transaction_id}.bak"
    )

    # Back up the original contents.
    employee_backup.write_bytes(
        files["employee_path"].read_bytes()
    )

    leave_backup.write_bytes(
        files["leave_path"].read_bytes()
    )

    # Simulate a partially completed transaction.
    modified_employees = {
        "EMP001": {
            "name": "Rahul",
            "department": "Engineering",
            "annual_leave": 8,
            "casual_leave": 5
        }
    }

    files["employee_path"].write_text(
        json.dumps(modified_employees),
        encoding="utf-8"
    )

    journal = {
        "transaction_id": transaction_id,
        "backups": {
            "employee_data.json": employee_backup.name,
            "leave_requests.json": leave_backup.name
        }
    }

    files["journal_path"].write_text(
        json.dumps(journal),
        encoding="utf-8"
    )

    manager.recover_pending_transaction()

    assert read_json(files["employee_path"]) == files["original_employees"]
    assert read_json(files["leave_path"]) == files["original_requests"]

    assert not files["journal_path"].exists()
    assert not employee_backup.exists()
    assert not leave_backup.exists()


def test_atomic_single_file_save(transaction_files):
    """Saving one JSON file should preserve the expected contents."""

    files = transaction_files

    updated_requests = [
        {
            **files["original_requests"][0],
            "status": "Rejected"
        }
    ]

    manager.save_json_file(
        files["leave_path"],
        updated_requests
    )

    assert read_json(files["leave_path"]) == updated_requests
    assert not files["journal_path"].exists()
