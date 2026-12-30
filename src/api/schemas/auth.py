
from pydantic import BaseModel, Field, ConfigDict


class LoginRequest(BaseModel):
    """Request schema for employee login."""

    employee_id: str = Field(
        min_length=1,
        max_length=32
    )

    password: str = Field(
        min_length=1,
        max_length=128
    )


class PasswordChangeRequest(BaseModel):
    """Request schema for changing an employee password."""

    employee_id: str = Field(
        min_length=1,
        max_length=32
    )

    current_password: str = Field(
        min_length=1,
        max_length=128
    )

    new_password: str = Field(
        min_length=12,
        max_length=128
    )


class EmployeeResponse(BaseModel):
    """Public employee identity returned by the API."""

    employee_id: str
    name: str
    department: str


class AuthResponse(BaseModel):
    """Standard authentication API response."""

    message: str
    employee: EmployeeResponse | None = None
