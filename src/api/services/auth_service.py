
from src.mcp_servers.employee_auth import (
    authenticate_employee,
    verify_employee_token,
    change_employee_password,
)


def login_employee(employee_id: str, password: str):
    """
    Authenticate an employee using the existing authentication system.

    Returns:
        success, identity, token, message
    """

    return authenticate_employee(employee_id, password)


def get_employee_from_token(token: str):
    """
    Validate an employee session token.

    Returns:
        success, employee_identity
    """

    return verify_employee_token(token)


def update_employee_password(
    employee_id: str,
    current_password: str,
    new_password: str
):
    """
    Change an employee password using the existing
    password-management implementation.

    Returns:
        success, message
    """

    return change_employee_password(
        employee_id,
        current_password,
        new_password
    )
