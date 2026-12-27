
import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REIMBURSEMENT_DATA_PATH = (
    PROJECT_ROOT / "data" / "reimbursement_data.json"
)


def validate_reimbursement_data(data):
    """Validate reimbursement policy records."""

    if not isinstance(data, dict):
        raise ValueError(
            "Reimbursement data must be a JSON object."
        )

    if not data:
        raise ValueError(
            "Reimbursement data cannot be empty."
        )

    for category, policy in data.items():

        if not isinstance(category, str) or not category.strip():
            raise ValueError("Invalid reimbursement category.")

        if not isinstance(policy, dict):
            raise ValueError(
                f"Invalid policy structure for '{category}'."
            )

        required_fields = [
            "daily_limit",
            "receipt_required",
            "description"
        ]

        for field in required_fields:
            if field not in policy:
                raise ValueError(
                    f"Missing '{field}' in policy '{category}'."
                )

        daily_limit = policy["daily_limit"]

        if (
            isinstance(daily_limit, bool)
            or not isinstance(daily_limit, (int, float))
            or not math.isfinite(daily_limit)
            or daily_limit <= 0
        ):
            raise ValueError(
                f"Invalid daily limit for '{category}'."
            )

        if not isinstance(policy["receipt_required"], bool):
            raise ValueError(
                f"Receipt requirement must be Boolean for '{category}'."
            )

        if (
            not isinstance(policy["description"], str)
            or not policy["description"].strip()
        ):
            raise ValueError(
                f"Invalid description for '{category}'."
            )

    return data


def load_reimbursement_data():

    try:
        with open(
            REIMBURSEMENT_DATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            reimbursement_data = json.load(file)

        return validate_reimbursement_data(reimbursement_data)

    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Reimbursement data file not found: "
            f"{REIMBURSEMENT_DATA_PATH}"
        ) from error

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in reimbursement data file: {error}"
        ) from error

    except OSError as error:
        raise OSError(
            f"Unable to read reimbursement data file: {error}"
        ) from error


if __name__ == "__main__":

    data = load_reimbursement_data()

    print("\nReimbursement Policy Data:")

    for category, details in data.items():

        print(f"\nCategory: {category}")
        print(f"Daily Limit: Rs. {details['daily_limit']}")
        print(f"Receipt Required: {details['receipt_required']}")
        print(f"Description: {details['description']}")
