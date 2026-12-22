
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REIMBURSEMENT_DATA_PATH = (
    PROJECT_ROOT / "data" / "reimbursement_data.json"
)


def load_reimbursement_data():

    try:
        with open(
            REIMBURSEMENT_DATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            reimbursement_data = json.load(file)

        return reimbursement_data

    except FileNotFoundError:

        raise FileNotFoundError(
            f"Reimbursement data file not found: "
            f"{REIMBURSEMENT_DATA_PATH}"
        )

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Invalid JSON in reimbursement data file: {error}"
        )


if __name__ == "__main__":

    data = load_reimbursement_data()

    print("\nReimbursement Policy Data:")

    for category, details in data.items():

        print(f"\nCategory: {category}")
        print(f"Daily Limit: Rs. {details['daily_limit']}")
        print(f"Receipt Required: {details['receipt_required']}")
        print(f"Description: {details['description']}")
