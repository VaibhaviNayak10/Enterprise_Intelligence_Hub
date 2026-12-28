
import asyncio
import getpass
import logging
import uuid

from pathlib import Path

from langgraph.types import Command
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

from src.agents.graph import build_graph

from src.mcp_servers.employee_auth import (
    authenticate_employee,
    change_employee_password
)


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "agent_checkpoints.sqlite"
)

SERVER_PARAMS = StdioServerParameters(
    command="python",
    args=["-m", "src.mcp_servers.enterprise_server"]
)


# --------------------------------------------------
# MCP Result Handling
# --------------------------------------------------

def extract_mcp_result(result):
    if result.is_error:
        return "MCP operation failed."

    return "\n".join(
        item.text
        for item in result.content
        if hasattr(item, "text")
    )


# --------------------------------------------------
# Employee Authentication
# --------------------------------------------------

def employee_login():
    print("\n========== EMPLOYEE LOGIN ==========")

    employee_id = input("Employee ID: ").strip()
    password = getpass.getpass("Password: ")

    success, identity, token, message = authenticate_employee(
        employee_id,
        password
    )

    if not success:
        print(f"\nLogin failed: {message}")
        return None

    if message == "PASSWORD_CHANGE_REQUIRED":

        print("\nYour temporary password must be changed.")

        new_password = getpass.getpass("New password: ")
        confirm_password = getpass.getpass("Confirm new password: ")

        if new_password != confirm_password:
            print("Passwords do not match.")
            return None

        changed, change_message = change_employee_password(
            identity["employee_id"],
            password,
            new_password
        )

        if not changed:
            print(f"Password change failed: {change_message}")
            return None

        print("Password changed successfully.")

        success, identity, token, message = authenticate_employee(
            identity["employee_id"],
            new_password
        )

        password = ""
        new_password = ""
        confirm_password = ""

        if not success or not token:
            print("Unable to establish employee session.")
            return None

    if not token:
        print("Employee session could not be created.")
        return None

    print(f"\nWelcome, {identity['name']}.")
    print(f"Department: {identity['department']}")

    return token


# --------------------------------------------------
# Approval Handling
# --------------------------------------------------

def display_interrupt(interrupt):

    value = getattr(interrupt, "value", {})

    print("\n========== APPROVAL REQUIRED ==========")

    if isinstance(value, dict):

        print(f"Operation: {value.get('tool', 'Unknown')}")
        print(f"Arguments: {value.get('arguments', {})}")
        print(value.get("message", "Approval required."))

    else:
        print(value)


# --------------------------------------------------
# LangGraph Invocation
# --------------------------------------------------

async def invoke_employee_graph(
    question,
    session_token,
    graph
):

    thread_id = str(uuid.uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    context = {
        "employee_session_token": session_token
    }

    result = await graph.ainvoke(
        {"question": question},
        config=config,
        context=context
    )

    while result.get("__interrupt__"):

        for interrupt in result["__interrupt__"]:
            display_interrupt(interrupt)

        decision = input(
            "\nApprove this operation? (yes/no): "
        ).strip().lower()

        resume_value = (
            "approve"
            if decision in ("yes", "y")
            else "reject"
        )

        result = await graph.ainvoke(
            Command(resume=resume_value),
            config=config,
            context=context
        )

    return result


# --------------------------------------------------
# Employee Application
# --------------------------------------------------

async def run_employee_mode(graph):

    session_token = employee_login()

    if not session_token:
        return

    print("\n========== ENTERPRISE INTELLIGENCE HUB ==========")
    print("Ask questions about company policies and employee operations.")
    print("Type 'logout' to end your session.")

    try:

        while True:

            question = input(
                "\nAsk your enterprise assistant: "
            ).strip()

            if not question:
                continue

            if question.lower() in ("logout", "exit", "quit"):
                break

            print("\nProcessing your request...")

            try:

                result = await invoke_employee_graph(
                    question,
                    session_token,
                    graph
                )

                if result.get("error"):

                    print(f"\nError: {result['error']}")

                elif result.get("response"):

                    print(f"\nAssistant: {result['response']}")

                elif result.get("tool_results"):

                    for tool_result in result["tool_results"]:
                        print(
                            f"\n{tool_result['result']}"
                        )

                else:

                    print(
                        "\nThe request completed without a response."
                    )

            except Exception:

                logger.exception(
                    "Employee graph execution failed."
                )

                print("Unable to process the request.")

    finally:

        session_token = None

        print("\nEmployee session ended.")


# --------------------------------------------------
# Administrator Application
# --------------------------------------------------

async def run_administrator_mode():

    print("\n========== ADMINISTRATOR WORKFLOW ==========")

    username = input("Administrator username: ").strip()
    password = getpass.getpass("Administrator password: ")

    if not username or not password:
        print("Administrator credentials are required.")
        return

    try:

        async with stdio_client(SERVER_PARAMS) as (read, write):

            async with ClientSession(read, write) as session:

                await session.initialize()

                auth_result = await session.call_tool(
                    "authenticate_admin_tool",
                    arguments={
                        "username": username,
                        "password": password
                    }
                )

                auth_message = extract_mcp_result(auth_result)

                password = ""

                if (
                    auth_result.is_error
                    or auth_message.strip() != "ADMIN_AUTHENTICATED"
                ):

                    print(
                        f"\nAdministrator authentication failed: "
                        f"{auth_message}"
                    )

                    return

                print("\nAdministrator authenticated.")

                pending_result = await session.call_tool(
                    "get_pending_leave_requests_admin_tool",
                    arguments={}
                )

                print("\n========== PENDING LEAVE REQUESTS ==========")

                print(extract_mcp_result(pending_result))

                request_id = input(
                    "\nEnter request ID to process: "
                ).strip()

                if not request_id:
                    print("Request ID is required.")
                    return

                decision = input(
                    "Decision (approve/reject): "
                ).strip().lower()

                if decision not in ("approve", "reject"):
                    print("Invalid decision.")
                    return

                confirmation = input(
                    f"\nType YES to confirm {decision}: "
                ).strip()

                if confirmation != "YES":
                    print("Administrator operation cancelled.")
                    return

                result = await session.call_tool(
                    "process_leave_request_tool",
                    arguments={
                        "request_id": request_id,
                        "decision": decision,
                        "confirmed": True
                    }
                )

                print("\n========== OPERATION RESULT ==========")

                print(extract_mcp_result(result))

    except Exception:

        logger.exception(
            "Administrator operation failed."
        )

        print("Unable to complete administrator operation.")

    finally:

        password = ""


# --------------------------------------------------
# Application Entry Point
# --------------------------------------------------

async def main():

    print("\n========================================")
    print("     ENTERPRISE INTELLIGENCE HUB")
    print("========================================")

    print("\n1. Employee Login")
    print("2. Administrator Workflow")

    choice = input("\nSelect mode: ").strip()

    if choice == "2":

        await run_administrator_mode()
        return

    if choice != "1":

        print("Invalid selection.")
        return

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    async with AsyncSqliteSaver.from_conn_string(
        str(DATABASE_PATH)
    ) as checkpointer:

        await checkpointer.setup()

        graph = build_graph(checkpointer)

        await run_employee_mode(graph)


# --------------------------------------------------
# Run Application
# --------------------------------------------------

if __name__ == "__main__":

    asyncio.run(main())
