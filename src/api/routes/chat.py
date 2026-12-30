
import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    status,
)

from src.api.dependencies import get_current_employee_session

from src.api.schemas.chat import (
    ConversationCreateResponse,
    ConversationListResponse,
    ConversationResponse,
    ConversationHistoryResponse,
    ChatMessageRequest,
    ChatMessageResponse,
    ApprovalRequest,
)

from src.api.services.chat_service import (
    create_conversation,
    list_conversations,
    get_conversation,
    get_conversation_history,
    send_message,
    resolve_approval,
    ConversationNotFoundError,
    PendingApprovalError,
    NoPendingApprovalError,
    GraphExecutionError,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Employee Chat"]
)


# --------------------------------------------------
# Create Conversation
# --------------------------------------------------

@router.post(
    "/conversations",
    response_model=ConversationCreateResponse,
    status_code=status.HTTP_201_CREATED
)
async def create_new_conversation(
    session: dict = Depends(get_current_employee_session)
):
    """Create a new conversation for the authenticated employee."""

    employee = session["employee"]

    try:
        return create_conversation(
            employee["employee_id"]
        )

    except GraphExecutionError:
        logger.exception("Unable to create conversation.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to create a new conversation."
        )


# --------------------------------------------------
# List Conversations
# --------------------------------------------------

@router.get(
    "/conversations",
    response_model=ConversationListResponse
)
async def get_employee_conversations(
    session: dict = Depends(get_current_employee_session)
):
    """List conversations belonging to the authenticated employee."""

    employee = session["employee"]

    try:
        return list_conversations(
            employee["employee_id"]
        )

    except GraphExecutionError:
        logger.exception("Unable to list conversations.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve conversations."
        )


# --------------------------------------------------
# Retrieve Conversation
# --------------------------------------------------

@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationResponse
)
async def get_employee_conversation(
    conversation_id: str,
    session: dict = Depends(get_current_employee_session)
):
    """Retrieve a conversation owned by the authenticated employee."""

    employee = session["employee"]

    try:
        return get_conversation(
            conversation_id,
            employee["employee_id"]
        )

    except ConversationNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found."
        )

    except GraphExecutionError:
        logger.exception("Unable to retrieve conversation.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve conversation."
        )


# --------------------------------------------------
# Retrieve Conversation History
# --------------------------------------------------

@router.get(
    "/conversations/{conversation_id}/history",
    response_model=ConversationHistoryResponse
)
async def get_employee_conversation_history(
    conversation_id: str,
    session: dict = Depends(get_current_employee_session)
):
    """Retrieve chronological messages from an owned conversation."""

    employee = session["employee"]

    try:
        return get_conversation_history(
            conversation_id=conversation_id,
            employee_id=employee["employee_id"]
        )

    except ConversationNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found."
        )

    except GraphExecutionError:
        logger.exception("Unable to retrieve conversation history.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve conversation history."
        )


# --------------------------------------------------
# Send Chat Message
# --------------------------------------------------

@router.post(
    "/conversations/{conversation_id}/messages",
    response_model=ChatMessageResponse
)
async def send_chat_message(
    conversation_id: str,
    request: ChatMessageRequest,
    http_request: Request,
    session: dict = Depends(get_current_employee_session)
):
    """Send a message to the existing LangGraph workflow."""

    employee = session["employee"]
    session_token = session["session_token"]

    graph = getattr(
        http_request.app.state,
        "graph",
        None
    )

    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI assistant is not currently available."
        )

    try:
        return await send_message(
            graph=graph,
            conversation_id=conversation_id,
            employee_id=employee["employee_id"],
            session_token=session_token,
            message=request.message
        )

    except ConversationNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found."
        )

    except PendingApprovalError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error)
        )

    except GraphExecutionError:
        logger.exception("Unable to process chat message.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process your request."
        )


# --------------------------------------------------
# Resolve Approval
# --------------------------------------------------

@router.post(
    "/conversations/{conversation_id}/approval",
    response_model=ChatMessageResponse
)
async def resolve_chat_approval(
    conversation_id: str,
    request: ApprovalRequest,
    http_request: Request,
    session: dict = Depends(get_current_employee_session)
):
    """Approve or reject a pending LangGraph operation."""

    employee = session["employee"]
    session_token = session["session_token"]

    graph = getattr(
        http_request.app.state,
        "graph",
        None
    )

    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI assistant is not currently available."
        )

    try:
        return await resolve_approval(
            graph=graph,
            conversation_id=conversation_id,
            employee_id=employee["employee_id"],
            session_token=session_token,
            decision=request.decision
        )

    except ConversationNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found."
        )

    except NoPendingApprovalError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error)
        )

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error)
        )

    except GraphExecutionError:
        logger.exception("Unable to resume approval workflow.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to resume the approval workflow."
        )
