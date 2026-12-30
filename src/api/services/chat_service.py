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


class ConversationNotFoundError(Exception):
    pass


class PendingApprovalError(Exception):
    pass


class NoPendingApprovalError(Exception):
    pass


class GraphExecutionError(Exception):
    pass


def get_conversation_lock(conversation_id: str):
    return _conversation_locks[conversation_id]


@contextmanager
def get_db_connection():
    CONVERSATION_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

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

    logger.info("Conversation metadata database initialized.")


def get_current_timestamp():
    return datetime.now(timezone.utc).isoformat()


def get_owned_conversation(conversation_id, employee_id):
    with get_db_connection() as connection:
        row = connection.execute(
            """
            SELECT * FROM conversations
            WHERE conversation_id = ? AND employee_id = ?
            """,
            (conversation_id, employee_id),
        ).fetchone()

    if row is None:
        raise ConversationNotFoundError("Conversation not found.")

    return dict(row)


def create_conversation(employee_id):
    conversation_id = str(uuid.uuid4())
    timestamp = get_current_timestamp()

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
    with get_db_connection() as connection:
        rows = connection.execute(
            """
            SELECT * FROM conversations
            WHERE employee_id = ?
            ORDER BY updated_at DESC
            """,
            (employee_id,),
        ).fetchall()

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

    with get_db_connection() as connection:
        connection.execute(
            """
            UPDATE conversations
            SET status = ?, updated_at = ?
            WHERE conversation_id = ?
            """,
            (status, timestamp, conversation_id),
        )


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

    The conversation thread ID remains unchanged, allowing
    LangGraph to resume the corresponding checkpoint.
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


def format_tool_results_fallback(tool_results):
    """Convert different MCP result formats into readable text."""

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


def process_graph_result(result, conversation_id):
    """Convert a LangGraph result into a Chat API response."""

    # 1. Handle an interrupted graph requiring approval.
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

    # 2. Handle explicit rejection.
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

    # 3. Handle graph or MCP execution errors.
    if result.get("error"):
        update_conversation_status(
            conversation_id,
            "error",
        )

        return {
            "conversation_id": conversation_id,
            "status": "error",
            "response": (
                result.get("response")
                or "Unable to process your request."
            ),
            "approval": None,
        }

    # 4. Obtain the final response.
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
            return process_graph_result(
                result,
                conversation_id,
            )

        except Exception as error:
            logger.exception(
                "Failed to process graph result for conversation %s",
                conversation_id,
            )

            raise GraphExecutionError(
                "Unable to process the chat response."
            ) from error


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
            return process_graph_result(
                result,
                conversation_id,
            )

        except Exception as error:
            logger.exception(
                "Failed to process approval result for conversation %s",
                conversation_id,
            )

            raise GraphExecutionError(
                "Unable to process the approval response."
            ) from error