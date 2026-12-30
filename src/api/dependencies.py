
from fastapi import Cookie, Depends, HTTPException, status

from src.api.services.auth_service import get_employee_from_token


SESSION_COOKIE_NAME = "employee_session"


async def get_current_employee_session(
    employee_session: str | None = Cookie(default=None)
):
    """
    Validate the employee session cookie.

    Return the employee identity and verified session token
    for internal backend use.
    """

    if not employee_session:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required."
        )

    success, employee = get_employee_from_token(
        employee_session
    )

    if not success or not employee:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired employee session."
        )

    return {
        "employee": employee,
        "session_token": employee_session
    }


async def get_current_employee(
    session: dict = Depends(get_current_employee_session)
):
    """
    Return only the authenticated employee identity.

    Used by endpoints that do not need the session token.
    """

    return session["employee"]


from fastapi import Cookie, Depends, HTTPException

from src.mcp_servers.auth import verify_admin_session_token


ADMIN_SESSION_COOKIE_NAME = "admin_session"


async def get_current_admin_session(
    admin_session: str | None = Cookie(
        default=None,
        alias=ADMIN_SESSION_COOKIE_NAME
    )
):
    if not admin_session:
        raise HTTPException(
            status_code=401,
            detail="Administrator authentication required."
        )

    success, username = verify_admin_session_token(admin_session)

    if not success or not username:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired administrator session."
        )

    return {
        "username": username,
        "session_token": admin_session
    }


async def get_current_admin(
    session: dict = Depends(get_current_admin_session)
):
    return {"username": session["username"]}
