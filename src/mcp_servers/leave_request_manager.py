
import json
import os
import time
import threading
from pathlib import Path
from datetime import datetime, timezone
from functools import wraps
from contextlib import contextmanager
from uuid import uuid4, UUID

from src.mcp_servers.employee_data import validate_employee_data


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMPLOYEE_DATA_PATH = PROJECT_ROOT / "data" / "employee_data.json"
LEAVE_REQUESTS_PATH = PROJECT_ROOT / "data" / "leave_requests.json"

TRANSACTION_JOURNAL_PATH = (
    PROJECT_ROOT / "data" / ".leave_transaction.json"
)

LOCK_FILE_PATH = PROJECT_ROOT / "data" / ".leave_data.lock"

LOCK_TIMEOUT_SECONDS = 30
LOCK_RETRY_INTERVAL = 0.05

VALID_LEAVE_TYPES = {"annual", "casual"}
VALID_STATUSES = {"pending", "approved", "rejected"}
VALID_DECISIONS = {"approve", "reject"}

# Thread-level synchronization and reentrant lock tracking.
_thread_lock = threading.RLock()
_lock_state = threading.local()


# --------------------------------------------------
# Cross-Process File Locking
# --------------------------------------------------

def _acquire_os_lock(lock_file):
    """
    Acquire an exclusive operating-system file lock.

    Windows uses msvcrt.
    Linux/macOS use fcntl.
    """

    if os.name == "nt":
        import msvcrt

        lock_file.seek(0, os.SEEK_END)

        if lock_file.tell() == 0:
            lock_file.write(b"\0")
            lock_file.flush()

        lock_file.seek(0)

        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS

        while True:
            try:
                msvcrt.locking(
                    lock_file.fileno(),
                    msvcrt.LK_NBLCK,
                    1
                )
                return

            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Timed out waiting for the leave data lock."
                    )

                time.sleep(LOCK_RETRY_INTERVAL)

    else:
        import fcntl

        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS

        while True:
            try:
                fcntl.flock(
                    lock_file.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB
                )
                return

            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Timed out waiting for the leave data lock."
                    )

                time.sleep(LOCK_RETRY_INTERVAL)


def _release_os_lock(lock_file):
    """Release the operating-system file lock."""

    if os.name == "nt":
        import msvcrt

        lock_file.seek(0)

        msvcrt.locking(
            lock_file.fileno(),
            msvcrt.LK_UNLCK,
            1
        )

    else:
        import fcntl

        fcntl.flock(
            lock_file.fileno(),
            fcntl.LOCK_UN
        )


@contextmanager
def data_file_lock():
    """
    Protect leave data operations across threads and processes.

    Nested calls in the same thread reuse the outer lock.
    """

    with _thread_lock:

        depth = getattr(_lock_state, "depth", 0)

        if depth > 0:
            _lock_state.depth = depth + 1

            try:
                yield

            finally:
                _lock_state.depth -= 1

            return

        LOCK_FILE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        lock_file = open(LOCK_FILE_PATH, "a+b")

        acquired = False

        try:
            _acquire_os_lock(lock_file)
            acquired = True

            _lock_state.depth = 1

            yield

        finally:
            _lock_state.depth = 0

            if acquired:
                _release_os_lock(lock_file)

            lock_file.close()


def with_data_lock(function):
    """Decorator for operations that access leave data."""

    @wraps(function)
    def wrapper(*args, **kwargs):

        with data_file_lock():
            return function(*args, **kwargs)

    return wrapper


# --------------------------------------------------
# Low-Level File Operations
# --------------------------------------------------

def _fsync_directory(directory: Path):
    """Best-effort directory synchronization."""

    if os.name == "nt":
        return

    try:
        descriptor = os.open(directory, os.O_RDONLY)

        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    except OSError:
        pass


def _write_bytes_atomically(file_path: Path, content: bytes):

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = file_path.with_name(
        f".{file_path.name}.{uuid4().hex}.tmp"
    )

    try:
        with open(temporary_path, "xb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, file_path)
        _fsync_directory(file_path.parent)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _serialize_json(data) -> bytes:

    return json.dumps(
        data,
        indent=4,
        ensure_ascii=False
    ).encode("utf-8")


# --------------------------------------------------
# Transaction Recovery
# --------------------------------------------------

@with_data_lock
def recover_pending_transaction():
    """
    Restore original files if an interrupted transaction exists.
    """

    journal_path = TRANSACTION_JOURNAL_PATH

    if not journal_path.exists():
        return

    try:
        with open(journal_path, "r", encoding="utf-8") as file:
            journal = json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "A leave transaction journal exists but cannot be read. "
            "Manual recovery is required."
        ) from error

    if not isinstance(journal, dict):
        raise RuntimeError(
            "Invalid leave transaction journal. "
            "Manual recovery is required."
        )

    transaction_id = journal.get("transaction_id")
    backups = journal.get("backups")

    if (
        not isinstance(transaction_id, str)
        or not transaction_id
        or not isinstance(backups, dict)
    ):
        raise RuntimeError(
            "Invalid leave transaction journal structure. "
            "Manual recovery is required."
        )

    allowed_targets = {
        EMPLOYEE_DATA_PATH.name: EMPLOYEE_DATA_PATH,
        LEAVE_REQUESTS_PATH.name: LEAVE_REQUESTS_PATH
    }

    if set(backups) != set(allowed_targets):
        raise RuntimeError(
            "Unexpected transaction targets in journal. "
            "Manual recovery is required."
        )

    backup_paths = {}

    for target_name, backup_name in backups.items():

        expected_backup_name = (
            f".{target_name}.{transaction_id}.bak"
        )

        if backup_name != expected_backup_name:
            raise RuntimeError(
                "Invalid backup filename in transaction journal."
            )

        backup_path = (
            TRANSACTION_JOURNAL_PATH.parent / backup_name
        )

        if not backup_path.is_file():
            raise RuntimeError(
                f"Transaction backup is missing: {backup_name}. "
                "Manual recovery is required."
            )

        backup_paths[target_name] = backup_path

    # Restore the original contents of both files.
    for target_name, target_path in allowed_targets.items():

        backup_path = backup_paths[target_name]

        try:
            original_content = backup_path.read_bytes()

            _write_bytes_atomically(
                target_path,
                original_content
            )

        except OSError as error:
            raise RuntimeError(
                f"Unable to restore {target_name}. "
                "Transaction backups have been preserved."
            ) from error

    try:
        journal_path.unlink()
        _fsync_directory(journal_path.parent)

    except OSError as error:
        raise RuntimeError(
            "Files were restored, but the transaction journal "
            "could not be removed."
        ) from error

    for backup_path in backup_paths.values():

        try:
            backup_path.unlink(missing_ok=True)

        except OSError:
            pass


# --------------------------------------------------
# Atomic JSON File Operations
# --------------------------------------------------

@with_data_lock
def load_json_file(file_path):

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Data file not found: {file_path}"
        ) from error

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {file_path}: {error}"
        ) from error

    except OSError as error:
        raise OSError(
            f"Unable to read {file_path}: {error}"
        ) from error


@with_data_lock
def save_json_file(file_path, data):
    """Save a single JSON file using atomic replacement."""

    recover_pending_transaction()

    try:
        content = _serialize_json(data)

        _write_bytes_atomically(
            Path(file_path),
            content
        )

    except (OSError, TypeError, ValueError) as error:
        raise OSError(
            f"Unable to save data to {file_path}: {error}"
        ) from error


# --------------------------------------------------
# Coordinated Multi-File Transaction
# --------------------------------------------------

@with_data_lock
def commit_json_transaction(updates: dict):
    """
    Commit updates to multiple JSON files.

    Backups and a transaction journal allow rollback if
    any file replacement fails.

    The data lock prevents concurrent modifications while
    this complete operation is running.
    """

    recover_pending_transaction()

    allowed_paths = {
        EMPLOYEE_DATA_PATH,
        LEAVE_REQUESTS_PATH
    }

    normalized_updates = {
        Path(path): data
        for path, data in updates.items()
    }

    if not normalized_updates:
        raise ValueError("Transaction contains no updates.")

    if not set(normalized_updates).issubset(allowed_paths):
        raise ValueError(
            "Transaction contains an unsupported data file."
        )

    transaction_id = uuid4().hex

    backup_paths = {}
    staged_paths = {}
    journal_written = False

    try:
        for target_path, data in normalized_updates.items():

            if not target_path.is_file():
                raise FileNotFoundError(
                    f"Transaction target does not exist: {target_path}"
                )

            original_content = target_path.read_bytes()

            backup_path = target_path.with_name(
                f".{target_path.name}.{transaction_id}.bak"
            )

            staged_path = target_path.with_name(
                f".{target_path.name}.{transaction_id}.tmp"
            )

            with open(backup_path, "xb") as backup_file:
                backup_file.write(original_content)
                backup_file.flush()
                os.fsync(backup_file.fileno())

            backup_paths[target_path.name] = backup_path

            with open(staged_path, "xb") as staged_file:
                staged_file.write(_serialize_json(data))
                staged_file.flush()
                os.fsync(staged_file.fileno())

            staged_paths[target_path] = staged_path

        journal = {
            "transaction_id": transaction_id,
            "backups": {
                target_name: backup_path.name
                for target_name, backup_path in backup_paths.items()
            }
        }

        _write_bytes_atomically(
            TRANSACTION_JOURNAL_PATH,
            _serialize_json(journal)
        )

        journal_written = True

        for target_path, staged_path in staged_paths.items():

            os.replace(staged_path, target_path)
            _fsync_directory(target_path.parent)

        # Remove journal after both replacements succeed.
        TRANSACTION_JOURNAL_PATH.unlink()
        _fsync_directory(TRANSACTION_JOURNAL_PATH.parent)

        journal_written = False

        for backup_path in backup_paths.values():

            try:
                backup_path.unlink(missing_ok=True)

            except OSError:
                pass

    except Exception as error:

        if journal_written:

            try:
                recover_pending_transaction()

            except Exception as recovery_error:
                raise RuntimeError(
                    "Transaction failed and automatic rollback "
                    "could not complete. Preserve the journal "
                    "and backup files for manual recovery."
                ) from recovery_error

        else:

            for backup_path in backup_paths.values():

                try:
                    backup_path.unlink(missing_ok=True)

                except OSError:
                    pass

        raise RuntimeError(
            f"Transaction failed. Original data was preserved "
            f"or restored. Details: {error}"
        ) from error

    finally:

        for staged_path in staged_paths.values():

            try:
                staged_path.unlink(missing_ok=True)

            except OSError:
                pass


# --------------------------------------------------
# Employee and Leave Request Validation
# --------------------------------------------------

def validate_leave_requests(requests):

    if not isinstance(requests, list):
        raise ValueError(
            "Leave request storage must contain a JSON list."
        )

    required_fields = {
        "request_id",
        "employee_id",
        "employee_name",
        "leave_type",
        "days",
        "submitted_at",
        "status"
    }

    seen_ids = set()

    for request in requests:

        if not isinstance(request, dict):
            raise ValueError(
                "Every leave request must be a JSON object."
            )

        missing_fields = required_fields - request.keys()

        if missing_fields:
            raise ValueError(
                f"Leave request is missing fields: "
                f"{', '.join(sorted(missing_fields))}."
            )

        request_id = request["request_id"]

        if not isinstance(request_id, str):
            raise ValueError("Leave request ID must be a string.")

        try:
            UUID(request_id)

        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError(
                f"Invalid UUID in leave request: {request_id}."
            ) from error

        if request_id in seen_ids:
            raise ValueError(
                f"Duplicate leave request ID: {request_id}."
            )

        seen_ids.add(request_id)

        for field in (
            "employee_id",
            "employee_name",
            "leave_type",
            "submitted_at",
            "status"
        ):

            if (
                not isinstance(request[field], str)
                or not request[field].strip()
            ):
                raise ValueError(
                    f"Invalid '{field}' in leave request {request_id}."
                )

        if request["leave_type"].lower() not in VALID_LEAVE_TYPES:
            raise ValueError(
                f"Invalid leave type in request {request_id}."
            )

        days = request["days"]

        if (
            isinstance(days, bool)
            or not isinstance(days, int)
            or days <= 0
        ):
            raise ValueError(
                f"Invalid leave days in request {request_id}."
            )

        if request["status"].lower() not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status in request {request_id}."
            )

        try:
            datetime.fromisoformat(request["submitted_at"])

        except ValueError as error:
            raise ValueError(
                f"Invalid submission timestamp in request {request_id}."
            ) from error

    return requests


@with_data_lock
def load_validated_employee_data():

    recover_pending_transaction()

    employees = load_json_file(EMPLOYEE_DATA_PATH)

    return validate_employee_data(employees)


@with_data_lock
def load_validated_leave_requests():

    recover_pending_transaction()

    requests = load_json_file(LEAVE_REQUESTS_PATH)

    return validate_leave_requests(requests)


# --------------------------------------------------
# Submit Leave Request
# --------------------------------------------------

@with_data_lock
def submit_leave_request(
    employee_id: str,
    leave_type: str,
    days: int
) -> str:

    try:
        if not isinstance(employee_id, str) or not employee_id.strip():
            return "Error: Employee ID cannot be empty."

        if not isinstance(leave_type, str) or not leave_type.strip():
            return "Error: Leave type cannot be empty."

        if (
            isinstance(days, bool)
            or not isinstance(days, int)
            or days <= 0
        ):
            return "Error: Leave days must be a positive integer."

        employee_id = employee_id.strip().upper()
        leave_type = leave_type.strip().lower()

        if leave_type not in VALID_LEAVE_TYPES:
            return "Error: Leave type must be annual or casual."

        employees = load_validated_employee_data()
        employee = employees.get(employee_id)

        if employee is None:
            return f"Error: Employee {employee_id} was not found."

        balance_key = f"{leave_type}_leave"
        available_balance = employee[balance_key]

        if days > available_balance:
            return (
                f"Error: Insufficient {leave_type} leave balance. "
                f"Available: {available_balance} days."
            )

        leave_requests = load_validated_leave_requests()

        request = {
            "request_id": str(uuid4()),
            "employee_id": employee_id,
            "employee_name": employee["name"],
            "leave_type": leave_type,
            "days": days,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
            "status": "Pending"
        }

        leave_requests.append(request)

        save_json_file(
            LEAVE_REQUESTS_PATH,
            leave_requests
        )

        return (
            "Leave request submitted successfully.\n"
            f"Request ID: {request['request_id']}\n"
            f"Employee: {employee['name']} ({employee_id})\n"
            f"Leave Type: {leave_type.title()}\n"
            f"Days Requested: {days}\n"
            "Status: Pending approval\n"
            "Your leave balance has not been reduced."
        )

    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        return f"Error: Unable to submit leave request. {error}"


# --------------------------------------------------
# Retrieve Leave Requests
# --------------------------------------------------

@with_data_lock
def get_leave_requests(employee_id=None, status=None):

    try:
        if employee_id is not None:

            if not isinstance(employee_id, str):
                raise ValueError("Employee ID must be a string.")

            employee_id = employee_id.strip().upper()

        if status is not None:

            if not isinstance(status, str):
                raise ValueError("Request status must be a string.")

            status = status.strip().lower()

            if status not in VALID_STATUSES:
                raise ValueError(
                    "Status must be Pending, Approved or Rejected."
                )

        requests = load_validated_leave_requests()

        if employee_id:
            requests = [
                request for request in requests
                if request["employee_id"] == employee_id
            ]

        if status:
            requests = [
                request for request in requests
                if request["status"].lower() == status
            ]

        return requests

    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        raise ValueError(
            f"Unable to retrieve leave requests: {error}"
        ) from error


@with_data_lock
def get_leave_request_by_id(request_id: str):

    if not isinstance(request_id, str) or not request_id.strip():
        return None

    try:
        UUID(request_id.strip())

    except (ValueError, TypeError, AttributeError):
        return None

    requests = load_validated_leave_requests()

    for request in requests:

        if request["request_id"] == request_id.strip():
            return request

    return None


# --------------------------------------------------
# Approve / Reject Leave Request
# --------------------------------------------------

@with_data_lock
def process_leave_request(
    request_id: str,
    decision: str
) -> str:

    try:
        if not isinstance(request_id, str) or not request_id.strip():
            return "Error: Request ID cannot be empty."

        if not isinstance(decision, str) or not decision.strip():
            return "Error: Decision cannot be empty."

        request_id = request_id.strip()

        try:
            UUID(request_id)

        except (ValueError, TypeError, AttributeError):
            return "Error: Invalid leave request ID format."

        decision = decision.strip().lower()

        if decision in ("approved", "approval"):
            decision = "approve"

        elif decision in ("rejected", "rejection"):
            decision = "reject"

        if decision not in VALID_DECISIONS:
            return "Error: Decision must be approve or reject."

        requests = load_validated_leave_requests()

        request = next(
            (
                item for item in requests
                if item["request_id"] == request_id
            ),
            None
        )

        if request is None:
            return "Error: Leave request not found."

        if request["status"].lower() != "pending":
            return (
                "Error: This request has already been processed. "
                f"Current status: {request['status']}"
            )

        employees = load_validated_employee_data()

        employee_id = request["employee_id"]
        employee = employees.get(employee_id)

        if employee is None:
            return "Error: Employee record not found."

        if decision == "approve":

            balance_key = f"{request['leave_type']}_leave"

            current_balance = employee[balance_key]
            requested_days = request["days"]

            if requested_days > current_balance:
                return (
                    "Error: Insufficient leave balance for approval. "
                    f"Available: {current_balance} days."
                )

            employee[balance_key] -= requested_days
            request["status"] = "Approved"

            commit_json_transaction({
                EMPLOYEE_DATA_PATH: employees,
                LEAVE_REQUESTS_PATH: requests
            })

        else:
            request["status"] = "Rejected"

            save_json_file(
                LEAVE_REQUESTS_PATH,
                requests
            )

        result_message = (
            "approved successfully"
            if decision == "approve"
            else "rejected successfully"
        )

        return (
            f"Leave request {result_message}.\n"
            f"Employee: {request['employee_name']} ({employee_id})\n"
            f"Leave Type: {request['leave_type']}\n"
            f"Days: {request['days']}\n"
            f"Final Status: {request['status']}"
        )

    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        return f"Error: Unable to process leave request. {error}"


# --------------------------------------------------
# Standalone Testing
# --------------------------------------------------

if __name__ == "__main__":

    requests = get_leave_requests(
        employee_id="EMP001",
        status="Pending"
    )

    print("\nPending Leave Requests:\n")

    for request in requests:
        print(request)
        print("-" * 50)
