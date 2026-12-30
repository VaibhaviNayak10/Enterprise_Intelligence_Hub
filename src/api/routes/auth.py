
import os

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Response,
    status,
)

from src.api.dependencies import (
    SESSION_COOKIE_NAME,
    get_current_employee,
)

from src.api.schemas.auth import (
    LoginRequest,
    PasswordChangeRequest,
    EmployeeResponse,
    AuthResponse,
)

from src.api.services.auth_service import (
    login_employee,
    update_employee_password,
)

from src.mcp_servers.employee_auth import SESSION_TTL


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)


COOKIE_SECURE = (
    os.getenv("COOKIE_SECURE", "false").lower() == "true"
)


def set_employee_cookie(response: Response, token: str):
    """Set the authenticated employee session cookie."""

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        path="/"
    )


@router.post("/login", response_model=AuthResponse)
async def login(
    request: LoginRequest,
    response: Response
):
    """Authenticate an employee and establish a session."""

    success, identity, token, message = login_employee(
        request.employee_id,
        request.password
    )

    if not success:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=message
        )

    # Temporary password must be changed before
    # an authenticated session can be established.
    if message == "PASSWORD_CHANGE_REQUIRED":
        return AuthResponse(
            message="Password change required.",
            employee=identity
        )

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unable to establish employee session."
        )

    set_employee_cookie(response, token)

    return AuthResponse(
        message="Employee authenticated successfully.",
        employee=identity
    )


@router.get("/me", response_model=EmployeeResponse)
async def get_me(
    employee: dict = Depends(get_current_employee)
):
    """Return the currently authenticated employee."""

    return employee


@router.post("/logout")
async def logout(response: Response):
    """Clear the employee session cookie."""

    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax"
    )

    return {
        "message": "Logged out successfully."
    }


@router.post("/change-password", response_model=AuthResponse)
async def change_password(
    request: PasswordChangeRequest,
    response: Response
):
    """
    Change an employee password and establish a new session.

    This endpoint supports the initial temporary-password
    change flow, where no session token exists yet.
    """

    success, message = update_employee_password(
        request.employee_id,
        request.current_password,
        request.new_password
    )

    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message
        )

    # Authenticate again using the new password.
    # This generates a fresh session token.
    auth_success, identity, token, auth_message = login_employee(
        request.employee_id,
        request.new_password
    )

    if not auth_success or not token:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Password changed, but session creation failed. Please log in again."
        )

    set_employee_cookie(response, token)

    return AuthResponse(
        message="Password changed and employee authenticated successfully.",
        employee=identity
    )
