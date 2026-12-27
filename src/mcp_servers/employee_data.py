
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMPLOYEE_DATA_PATH = PROJECT_ROOT / "data" / "employee_data.json"

REQUIRED_FIELDS = {
    "name": str,
    "department": str,
    "annual_leave": int,
    "casual_leave": int,
}


def validate_employee_data(data):
    """Validate the structure and values of employee records."""

    if not isinstance(data, dict):
        raise ValueError("Employee data must be a JSON object.")

    if not data:
        raise ValueError("Employee data cannot be empty.")

    for employee_id, employee in data.items():

        if not isinstance(employee_id, str) or not employee_id.strip():
            raise ValueError("Invalid employee ID in employee data.")

        if not isinstance(employee, dict):
            raise ValueError(
                f"Invalid record for employee {employee_id}."
            )

        for field, expected_type in REQUIRED_FIELDS.items():

            if field not in employee:
                raise ValueError(
                    f"Missing field '{field}' for employee {employee_id}."
                )

            value = employee[field]

            if expected_type is int:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(
                        f"'{field}' must be an integer for {employee_id}."
                    )
            elif not isinstance(value, expected_type):
                raise ValueError(
                    f"'{field}' must be a string for {employee_id}."
                )

        if not employee["name"].strip():
            raise ValueError(
                f"Employee name cannot be empty for {employee_id}."
            )

        if not employee["department"].strip():
            raise ValueError(
                f"Department cannot be empty for {employee_id}."
            )

        if employee["annual_leave"] < 0:
            raise ValueError(
                f"Annual leave cannot be negative for {employee_id}."
            )

        if employee["casual_leave"] < 0:
            raise ValueError(
                f"Casual leave cannot be negative for {employee_id}."
            )

    return data


def load_employee_data():

    try:
        with open(
            EMPLOYEE_DATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            employee_data = json.load(file)

        return validate_employee_data(employee_data)

    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Employee data file not found: {EMPLOYEE_DATA_PATH}"
        ) from error

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in employee data file: {error}"
        ) from error

    except OSError as error:
        raise OSError(
            f"Unable to read employee data file: {error}"
        ) from error


if __name__ == "__main__":

    employees = load_employee_data()

    for employee_id, details in employees.items():

        print(f"\nEmployee ID: {employee_id}")
        print(f"Name: {details['name']}")
        print(f"Department: {details['department']}")
        print(f"Annual Leave: {details['annual_leave']}")
        print(f"Casual Leave: {details['casual_leave']}")
