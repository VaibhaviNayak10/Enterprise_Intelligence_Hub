
import json
import secrets
import bcrypt

from pathlib import Path

from src.mcp_servers.employee_data import load_employee_data
from src.mcp_servers.employee_auth import CREDENTIALS_PATH


def main():

    employees = load_employee_data()

    credentials = {}
    generated_accounts = []

    for employee_id in employees:

        password = secrets.token_urlsafe(12)

        password_hash = bcrypt.hashpw(
            password.encode("utf-8"),
            bcrypt.gensalt(rounds=12)
        ).decode("utf-8")

        credentials[employee_id] = {
            "password_hash": password_hash,
            "active": True,
            "must_change_password": True
        }

        generated_accounts.append({
            "employee_id": employee_id,
            "password": password
        })

    CREDENTIALS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = CREDENTIALS_PATH.with_suffix(".tmp")

    try:
        with open(temporary_path, "x", encoding="utf-8") as file:
            json.dump(credentials, file, indent=4)
            file.flush()

        temporary_path.replace(CREDENTIALS_PATH)

    finally:
        temporary_path.unlink(missing_ok=True)

    print("\nDEMO EMPLOYEE CREDENTIALS")
    print("=" * 45)

    for account in generated_accounts:
        print(f"Employee ID : {account['employee_id']}")
        print(f"Temporary Password : {account['password']}")
        print("-" * 45)

    print("\nSave these passwords securely.")
    print("They will not be stored in plaintext.")
    print("Run this script only once for initial provisioning.")


if __name__ == "__main__":
    main()
