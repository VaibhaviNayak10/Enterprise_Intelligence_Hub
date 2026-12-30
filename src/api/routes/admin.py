
import logging
import os

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Response,
    status
)

from src.api.dependencies import (
    ADMIN_SESSION_COOKIE_NAME,
    get_current_admin,
    get_current_admin_session
)

from src.api.schemas.admin import (
    AdminLoginRequest,
    AdminLoginResponse,
    AdminResponse,
    AdminLeaveRequestsResponse,
    AdminLeaveActionResponse
)

from src.api.services.admin_service import (
    AdminMCPError,
    get_pending_leave_requests,
    process_admin_leave_request
)

from src.mcp_servers.auth import (
    authenticate_admin,
    issue_admin_session_token,
    SESSION_TTL
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin",
    tags=["Administrator"]
)

COOKIE_SECURE = (
    os.getenv("COOKIE_SECURE", "false").lower() == "true"
)


# --------------------------------------------------
# Administrator Login
# --------------------------------------------------

@router.post(
    "/login",
    response_model=AdminLoginResponse
)
async def admin_login(
    credentials: AdminLoginRequest,
    response: Response
):
    success, message = authenticate_admin(
        credentials.username,
        credentials.password
    )

    if not success:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=message
        )

    try:
        session_token = issue_admin_session_token()

    except (RuntimeError, PermissionError):
        logger.exception(
            "Unable to issue administrator session token."
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Administrator session authentication is unavailable."
        )

    response.set_cookie(
        key=ADMIN_SESSION_COOKIE_NAME,
        value=session_token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=SESSION_TTL,
        path="/"
    )

    return AdminLoginResponse(
        message="Administrator login successful.",
        admin=AdminResponse(
            username=credentials.username.strip()
        )
    )


# --------------------------------------------------
# Administrator Profile
# --------------------------------------------------

@router.get(
    "/me",
    response_model=AdminResponse
)
async def get_admin_profile(
    admin: dict = Depends(get_current_admin)
):
    return AdminResponse(
        username=admin["username"]
    )


# --------------------------------------------------
# Administrator Logout
# --------------------------------------------------

@router.post("/logout")
async def admin_logout(response: Response):

    response.delete_cookie(
        key=ADMIN_SESSION_COOKIE_NAME,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        path="/"
    )

    return {
        "message": "Administrator logged out successfully."
    }


# --------------------------------------------------
# Get Pending Leave Requests
# --------------------------------------------------

@router.get(
    "/leave-requests",
    response_model=AdminLeaveRequestsResponse
)
async def get_admin_pending_leave_requests(
    admin_session: dict = Depends(get_current_admin_session)
):
    """
    Retrieve pending leave requests across all employees.

    Requires a valid administrator session.
    """

    try:
        result = await get_pending_leave_requests(
            admin_session_token=admin_session["session_token"]
        )

        return AdminLeaveRequestsResponse(
            message="Pending leave requests retrieved successfully.",
            requests=result
        )

    except AdminMCPError:
        logger.exception(
            "Failed to retrieve pending leave requests."
        )

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Unable to retrieve pending leave requests."
        )


# --------------------------------------------------
# Process Leave Request - Shared Handler
# --------------------------------------------------

async def _process_leave_decision(
    request_id: str,
    decision: str,
    admin_session: dict
):
    """
    Execute an administrator's explicit leave decision.
    """

    if not request_id or not request_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request ID cannot be empty."
        )

    try:
        result = await process_admin_leave_request(
            request_id=request_id.strip(),
            decision=decision,
            admin_session_token=admin_session["session_token"]
        )

        return AdminLeaveActionResponse(
            message=f"Leave request {decision} operation completed.",
            request_id=request_id.strip(),
            decision=decision,
            result=result
        )

    except AdminMCPError:
        logger.exception(
            "Failed to %s leave request: %s",
            decision,
            request_id
        )

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Unable to {decision} the leave request."
        )


# --------------------------------------------------
# Approve Leave Request
# --------------------------------------------------

@router.post(
    "/leave-requests/{request_id}/approve",
    response_model=AdminLeaveActionResponse
)
async def approve_leave_request(
    request_id: str,
    admin_session: dict = Depends(get_current_admin_session)
):
    """
    Approve a pending employee leave request.

    Calling this endpoint is the administrator's explicit confirmation.
    """

    return await _process_leave_decision(
        request_id=request_id,
        decision="approve",
        admin_session=admin_session
    )


# --------------------------------------------------
# Reject Leave Request
# --------------------------------------------------

@router.post(
    "/leave-requests/{request_id}/reject",
    response_model=AdminLeaveActionResponse
)
async def reject_leave_request(
    request_id: str,
    admin_session: dict = Depends(get_current_admin_session)
):
    """
    Reject a pending employee leave request.

    Calling this endpoint is the administrator's explicit confirmation.
    """

    return await _process_leave_decision(
        request_id=request_id,
        decision="reject",
        admin_session=admin_session
    )
