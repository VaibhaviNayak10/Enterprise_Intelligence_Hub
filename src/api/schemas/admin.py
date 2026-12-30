
from pydantic import BaseModel, Field


class AdminLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class AdminResponse(BaseModel):
    username: str


class AdminLoginResponse(BaseModel):
    message: str
    admin: AdminResponse


class AdminLeaveRequestsResponse(BaseModel):
    message: str
    requests: str


class AdminLeaveActionResponse(BaseModel):
    message: str
    request_id: str
    decision: str
    result: str
