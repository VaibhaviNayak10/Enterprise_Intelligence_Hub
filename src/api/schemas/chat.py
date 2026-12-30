
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ConversationCreateResponse(BaseModel):
    conversation_id: str
    created_at: datetime
    status: str = "created"


class ChatMessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)


class PendingApproval(BaseModel):
    tool: str
    arguments: dict
    message: str


class ChatMessageResponse(BaseModel):
    conversation_id: str
    status: Literal[
        "completed",
        "approval_required",
        "rejected",
        "error",
    ]
    response: str | None = None
    approval: PendingApproval | None = None


class ApprovalRequest(BaseModel):
    decision: Literal["approve", "reject"]


class ConversationResponse(BaseModel):
    conversation_id: str
    created_at: datetime
    updated_at: datetime
    status: str


class ConversationListResponse(BaseModel):
    conversations: list[ConversationResponse]
    total: int


# --------------------------------------------------
# Conversation History
# --------------------------------------------------

class ConversationHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime | None = None


class ConversationHistoryResponse(BaseModel):
    conversation_id: str
    messages: list[ConversationHistoryMessage]
    total: int
