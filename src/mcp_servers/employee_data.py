import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMPLOYEE_DATA_PATH = PROJECT_ROOT / "data" / "employee_data.json"


def load_employee_data():

    try:
        with open(EMPLOYEE_DATA_PATH, "r", encoding="utf-8") as file:
            employee_data = json.load(file)

        return employee_data

    except FileNotFoundError:
        raise FileNotFoundError(
            f"Employee data file not found: {EMPLOYEE_DATA_PATH}"
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in employee data file: {error}"
        )


if __name__ == "__main__":

    employees = load_employee_data()

    for employee_id, details in employees.items():

        print(f"\nEmployee ID: {employee_id}")
        print(f"Name: {details['name']}")
        print(f"Department: {details['department']}")
        print(f"Annual Leave: {details['annual_leave']}")
        print(f"Casual Leave: {details['casual_leave']}")