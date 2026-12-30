
import asyncio
import logging
import sqlite3
import uuid

from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from langgraph.types import Command

from src.agents.state import AgentState


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONVERSATION_DB_PATH = PROJECT_ROOT / "data" / "conversations.sqlite"

_conversation_locks = defaultdict(asyncio.Lock)


# --------------------------------------------------
# Custom Exceptions
# --------------------------------------------------

class ConversationNotFoundError(Exception):
    pass


class PendingApprovalError(Exception):
    pass


class NoPendingApprovalError(Exception):
    pass


class GraphExecutionError(Exception):
    pass


# --------------------------------------------------
# Database Utilities
# --------------------------------------------------

def get_conversation_lock(conversation_id: str):
    return _conversation_locks[conversation_id]


@contextmanager
def get_db_connection():
    CONVERSATION_DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        CONVERSATION_DB_PATH,
        timeout=10,
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 10000")

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def initialize_conversation_database():
    """Initialize conversation metadata and message history tables."""

    with get_db_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                employee_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_conversations_employee
            ON conversations(employee_id)
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversation_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id)
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_conversation_messages
            ON conversation_messages(conversation_id, message_id)
        """)

    logger.info("Conversation database initialized.")


def get_current_timestamp():
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------
# Message History Utilities
# --------------------------------------------------

def save_conversation_message(
    conversation_id: str,
    role: str,
    content: str
):
    """Persist one user or assistant message."""

    if role not in ("user", "assistant"):
        raise ValueError("Invalid conversation message role.")

    if not isinstance(content, str) or not content.strip():
        return

    timestamp = get_current_timestamp()

    with get_db_connection() as connection:

        connection.execute(
            """
            INSERT INTO conversation_messages (
                conversation_id,
                role,
                content,
                created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                conversation_id,
                role,
                content.strip(),
                timestamp,
            )
        )


def get_conversation_history(conversation_id, employee_id):
    """Retrieve chronological messages for an owned conversation."""

    get_owned_conversation(
        conversation_id,
        employee_id
    )

    with get_db_connection() as connection:

        rows = connection.execute(
            """
            SELECT role, content, created_at
            FROM conversation_messages
            WHERE conversation_id = ?
            ORDER BY message_id ASC
            """,
            (conversation_id,)
        ).fetchall()

    messages = [
        {
            "role": row["role"],
            "content": row["content"],
            "timestamp": row["created_at"],
        }
        for row in rows
    ]

    return {
        "conversation_id": conversation_id,
        "messages": messages,
        "total": len(messages),
    }


def save_chat_exchange(
    conversation_id,
    user_message,
    assistant_message
):
    """Save a user message and its assistant response atomically."""

    with get_db_connection() as connection:

        timestamp = get_current_timestamp()

        if user_message and user_message.strip():

            connection.execute(
                """
                INSERT INTO conversation_messages (
                    conversation_id,
                    role,
                    content,
                    created_at
                )
                VALUES (?, 'user', ?, ?)
                """,
                (
                    conversation_id,
                    user_message.strip(),
                    timestamp,
                )
            )

        if assistant_message and assistant_message.strip():

            connection.execute(
                """
                INSERT INTO conversation_messages (
                    conversation_id,
                    role,
                    content,
                    created_at
                )
                VALUES (?, 'assistant', ?, ?)
                """,
                (
                    conversation_id,
                    assistant_message.strip(),
                    get_current_timestamp(),
                )
            )


# --------------------------------------------------
# Conversation Metadata
# --------------------------------------------------

def get_owned_conversation(conversation_id, employee_id):

    try:
        with get_db_connection() as connection:

            row = connection.execute(
                """
                SELECT * FROM conversations
                WHERE conversation_id = ? AND employee_id = ?
                """,
                (conversation_id, employee_id),
            ).fetchone()

    except sqlite3.Error as error:

        logger.exception("Unable to retrieve conversation metadata.")

        raise GraphExecutionError(
            "Unable to access conversation storage."
        ) from error

    if row is None:
        raise ConversationNotFoundError("Conversation not found.")

    return dict(row)


def create_conversation(employee_id):

    conversation_id = str(uuid.uuid4())
    timestamp = get_current_timestamp()

    try:
        with get_db_connection() as connection:

            connection.execute(
                """
                INSERT INTO conversations (
                    conversation_id,
                    employee_id,
                    created_at,
                    updated_at,
                    status
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    employee_id,
                    timestamp,
                    timestamp,
                    "active",
                ),
            )

    except sqlite3.Error as error:

        logger.exception("Unable to create conversation.")

        raise GraphExecutionError(
            "Unable to create a new conversation."
        ) from error

    logger.info(
        "Conversation created for employee: %s",
        employee_id,
    )

    return {
        "conversation_id": conversation_id,
        "created_at": timestamp,
        "status": "created",
    }


def list_conversations(employee_id):

    try:
        with get_db_connection() as connection:

            rows = connection.execute(
                """
                SELECT * FROM conversations
                WHERE employee_id = ?
                ORDER BY updated_at DESC
                """,
                (employee_id,),
            ).fetchall()

    except sqlite3.Error as error:

        logger.exception("Unable to list conversations.")

        raise GraphExecutionError(
            "Unable to retrieve conversations."
        ) from error

    return {
        "conversations": [dict(row) for row in rows],
        "total": len(rows),
    }


def get_conversation(conversation_id, employee_id):

    return get_owned_conversation(
        conversation_id,
        employee_id,
    )


def update_conversation_status(conversation_id, status):

    timestamp = get_current_timestamp()

    try:
        with get_db_connection() as connection:

            connection.execute(
                """
                UPDATE conversations
                SET status = ?, updated_at = ?
                WHERE conversation_id = ?
                """,
                (status, timestamp, conversation_id),
            )

    except sqlite3.Error as error:

        logger.exception(
            "Unable to update conversation status: %s",
            conversation_id,
        )

        raise GraphExecutionError(
            "Unable to update conversation status."
        ) from error


# --------------------------------------------------
# LangGraph Configuration
# --------------------------------------------------

def build_graph_config(conversation_id):

    return {
        "configurable": {
            "thread_id": conversation_id,
        }
    }


def build_employee_context(session_token):

    return {
        "employee_session_token": session_token,
    }


def build_new_message_state(message) -> AgentState:
    """
    Initialize fresh per-message state.

    Leave collection fields are deliberately omitted so that
    LangGraph can retain their previous checkpoint values.
    """

    return {
        "question": message,
        "query_type": "",
        "selected_skill": None,
        "skill_instructions": None,
        "retrieved_documents": [],
        "compressed_context": "",
        "pending_tool_name": None,
        "pending_tool_arguments": {},
        "tool_results": [],
        "requires_approval": False,
        "approval_status": None,
        "response": None,
        "error": None,
        "execution_status": "running",
    }


# --------------------------------------------------
# Graph Result Utilities
# --------------------------------------------------

def format_tool_results_fallback(tool_results):

    if not tool_results:
        return ""

    if isinstance(tool_results, str):
        return tool_results

    if isinstance(tool_results, list):

        return "\n".join(
            str(item.get("result", item))
            if isinstance(item, dict)
            else str(item)
            for item in tool_results
        )

    if isinstance(tool_results, dict):

        return "\n".join(
            f"{key}: {value}"
            for key, value in tool_results.items()
        )

    return str(tool_results)


def format_approval_message(approval):

    return (
        f"Approval required for {approval['tool']}.\n"
        f"Arguments: {approval['arguments']}\n"
        f"{approval['message']}"
    )


def process_graph_result(result, conversation_id):

    interrupts = result.get("__interrupt__", [])

    if interrupts:

        interrupt_value = interrupts[0].value

        if isinstance(interrupt_value, dict):

            approval = {
                "tool": interrupt_value.get(
                    "tool",
                    "Unknown operation",
                ),
                "arguments": interrupt_value.get(
                    "arguments",
                    {},
                ),
                "message": interrupt_value.get(
                    "message",
                    "Approval is required.",
                ),
            }

        else:

            approval = {
                "tool": "Unknown operation",
                "arguments": {},
                "message": str(interrupt_value),
            }

        update_conversation_status(
            conversation_id,
            "approval_required",
        )

        return {
            "conversation_id": conversation_id,
            "status": "approval_required",
            "response": None,
            "approval": approval,
        }

    if result.get("approval_status") == "rejected":

        update_conversation_status(
            conversation_id,
            "active",
        )

        return {
            "conversation_id": conversation_id,
            "status": "rejected",
            "response": "The operation was rejected. No changes were made.",
            "approval": None,
        }

    if result.get("error"):

        update_conversation_status(
            conversation_id,
            "error",
        )

        raise GraphExecutionError(
            result.get("error")
            or "LangGraph execution failed."
        )

    response = result.get("response")

    if not response:

        response = format_tool_results_fallback(
            result.get("tool_results")
        )

    if not response:

        response = (
            "Your request was processed, "
            "but no response was generated."
        )

    update_conversation_status(
        conversation_id,
        "active",
    )

    return {
        "conversation_id": conversation_id,
        "status": "completed",
        "response": response,
        "approval": None,
    }


def get_history_assistant_content(result, api_response):

    if api_response["status"] == "approval_required":

        return format_approval_message(
            api_response["approval"]
        )

    return api_response.get("response") or ""


# --------------------------------------------------
# Send Message
# --------------------------------------------------

async def send_message(
    graph,
    conversation_id,
    employee_id,
    session_token,
    message,
):

    lock = get_conversation_lock(conversation_id)

    async with lock:

        conversation = get_owned_conversation(
            conversation_id,
            employee_id,
        )

        if conversation["status"] == "approval_required":

            raise PendingApprovalError(
                "Resolve the pending approval before sending another message."
            )

        config = build_graph_config(conversation_id)
        context = build_employee_context(session_token)
        initial_state = build_new_message_state(message)

        try:

            result = await graph.ainvoke(
                initial_state,
                config=config,
                context=context,
            )

        except Exception as error:

            logger.exception(
                "LangGraph execution failed for conversation %s",
                conversation_id,
            )

            raise GraphExecutionError(
                "Unable to process the chat request."
            ) from error

        try:

            api_response = process_graph_result(
                result,
                conversation_id,
            )

            assistant_content = get_history_assistant_content(
                result,
                api_response,
            )

            save_chat_exchange(
                conversation_id,
                message,
                assistant_content,
            )

            return api_response

        except GraphExecutionError:
            raise

        except Exception as error:

            logger.exception(
                "Failed to process graph result for conversation %s",
                conversation_id,
            )

            raise GraphExecutionError(
                "Unable to process the chat response."
            ) from error


# --------------------------------------------------
# Resolve Approval
# --------------------------------------------------

async def resolve_approval(
    graph,
    conversation_id,
    employee_id,
    session_token,
    decision,
):

    lock = get_conversation_lock(conversation_id)

    async with lock:

        conversation = get_owned_conversation(
            conversation_id,
            employee_id,
        )

        if conversation["status"] != "approval_required":

            raise NoPendingApprovalError(
                "This conversation has no pending approval."
            )

        if decision not in ("approve", "reject"):

            raise ValueError("Invalid approval decision.")

        config = build_graph_config(conversation_id)
        context = build_employee_context(session_token)

        try:

            result = await graph.ainvoke(
                Command(resume=decision),
                config=config,
                context=context,
            )

        except Exception as error:

            logger.exception(
                "Approval workflow resumption failed for conversation %s",
                conversation_id,
            )

            raise GraphExecutionError(
                "Unable to resume the approval workflow."
            ) from error

        try:

            api_response = process_graph_result(
                result,
                conversation_id,
            )

            assistant_content = get_history_assistant_content(
                result,
                api_response,
            )

            decision_message = (
                "Approved the pending operation."
                if decision == "approve"
                else "Rejected the pending operation."
            )

            save_chat_exchange(
                conversation_id,
                decision_message,
                assistant_content,
            )

            return api_response

        except GraphExecutionError:
            raise

        except Exception as error:

            logger.exception(
                "Failed to process approval result for conversation %s",
                conversation_id,
            )

            raise GraphExecutionError(
                "Unable to process the approval response."
            ) from error
