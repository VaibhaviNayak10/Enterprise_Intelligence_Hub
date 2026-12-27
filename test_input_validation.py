
import json
import pytest

from src.mcp_servers.employee_data import validate_employee_data
from src.mcp_servers.reimbursement_data import validate_reimbursement_data
from src.mcp_servers.leave_request_manager import (
    validate_leave_requests,
    submit_leave_request,
    process_leave_request,
    load_json_file
)


# --------------------------------------------------
# Employee Data Validation Tests
# --------------------------------------------------

def test_valid_employee_data():

    data = {
        "EMP001": {
            "name": "Rahul",
            "department": "Engineering",
            "annual_leave": 10,
            "casual_leave": 5
        }
    }

    assert validate_employee_data(data) == data


def test_negative_employee_leave_balance():

    data = {
        "EMP001": {
            "name": "Rahul",
            "department": "Engineering",
            "annual_leave": -5,
            "casual_leave": 5
        }
    }

    with pytest.raises(ValueError):
        validate_employee_data(data)


def test_missing_employee_field():

    data = {
        "EMP001": {
            "name": "Rahul",
            "department": "Engineering",
            "annual_leave": 10
        }
    }

    with pytest.raises(ValueError):
        validate_employee_data(data)


def test_boolean_employee_leave_balance():

    data = {
        "EMP001": {
            "name": "Rahul",
            "department": "Engineering",
            "annual_leave": True,
            "casual_leave": 5
        }
    }

    with pytest.raises(ValueError):
        validate_employee_data(data)


# --------------------------------------------------
# Reimbursement Validation Tests
# --------------------------------------------------

def test_valid_reimbursement_data():

    data = {
        "meal": {
            "daily_limit": 1000,
            "receipt_required": True,
            "description": "Meal expenses"
        }
    }

    assert validate_reimbursement_data(data) == data


def test_negative_reimbursement_limit():

    data = {
        "meal": {
            "daily_limit": -1000,
            "receipt_required": True,
            "description": "Meal expenses"
        }
    }

    with pytest.raises(ValueError):
        validate_reimbursement_data(data)


def test_invalid_receipt_requirement():

    data = {
        "meal": {
            "daily_limit": 1000,
            "receipt_required": "yes",
            "description": "Meal expenses"
        }
    }

    with pytest.raises(ValueError):
        validate_reimbursement_data(data)


def test_missing_reimbursement_field():

    data = {
        "meal": {
            "daily_limit": 1000,
            "receipt_required": True
        }
    }

    with pytest.raises(ValueError):
        validate_reimbursement_data(data)


# --------------------------------------------------
# Leave Request Validation Tests
# --------------------------------------------------

def valid_leave_request():

    return {
        "request_id": "380104e4-fc7a-4a6d-ac6b-7f316ba8278f",
        "employee_id": "EMP001",
        "employee_name": "Rahul",
        "leave_type": "annual",
        "days": 2,
        "submitted_at": "2026-12-22T11:33:27.360752+00:00",
        "status": "Approved"
    }


def test_valid_leave_request():

    data = [valid_leave_request()]

    assert validate_leave_requests(data) == data


def test_invalid_leave_request_uuid():

    request = valid_leave_request()
    request["request_id"] = "invalid-id"

    with pytest.raises(ValueError):
        validate_leave_requests([request])


def test_invalid_leave_type():

    request = valid_leave_request()
    request["leave_type"] = "medical"

    with pytest.raises(ValueError):
        validate_leave_requests([request])


def test_invalid_leave_status():

    request = valid_leave_request()
    request["status"] = "Cancelled"

    with pytest.raises(ValueError):
        validate_leave_requests([request])


def test_invalid_leave_days():

    request = valid_leave_request()
    request["days"] = -2

    with pytest.raises(ValueError):
        validate_leave_requests([request])


def test_duplicate_leave_request_ids():

    request1 = valid_leave_request()
    request2 = valid_leave_request()

    with pytest.raises(ValueError):
        validate_leave_requests([request1, request2])


def test_invalid_leave_timestamp():

    request = valid_leave_request()
    request["submitted_at"] = "invalid-date"

    with pytest.raises(ValueError):
        validate_leave_requests([request])


# --------------------------------------------------
# Leave Operation Input Tests
# --------------------------------------------------

def test_empty_employee_id():

    result = submit_leave_request(
        employee_id="",
        leave_type="annual",
        days=2
    )

    assert "Employee ID cannot be empty" in result


def test_invalid_leave_type_submission():

    result = submit_leave_request(
        employee_id="EMP001",
        leave_type="medical",
        days=2
    )

    assert "Leave type must be annual or casual" in result


def test_invalid_leave_days_submission():

    result = submit_leave_request(
        employee_id="EMP001",
        leave_type="annual",
        days=-2
    )

    assert "positive integer" in result


def test_boolean_leave_days_submission():

    result = submit_leave_request(
        employee_id="EMP001",
        leave_type="annual",
        days=True
    )

    assert "positive integer" in result


def test_invalid_request_id_processing():

    result = process_leave_request(
        request_id="invalid-id",
        decision="reject"
    )

    assert "Invalid leave request ID format" in result


def test_invalid_decision_processing():

    result = process_leave_request(
        request_id="380104e4-fc7a-4a6d-ac6b-7f316ba8278f",
        decision="cancel"
    )

    assert "Decision must be approve or reject" in result


# --------------------------------------------------
# JSON File Error Handling Tests
# --------------------------------------------------

def test_corrupted_json_file(tmp_path):

    file_path = tmp_path / "invalid.json"
    file_path.write_text(
        "{invalid json}",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_json_file(file_path)


def test_missing_json_file(tmp_path):

    file_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_json_file(file_path)
