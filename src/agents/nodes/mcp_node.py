
import json
import logging
import re

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

from llm import generate_chat_response
from src.agents.state import AgentState


logger = logging.getLogger(__name__)


# --------------------------------------------------
# MCP Server Configuration
# --------------------------------------------------

SERVER_PARAMS = StdioServerParameters(
    command="python",
    args=["-m", "src.mcp_servers.enterprise_server"]
)


# --------------------------------------------------
# Tool Security Configuration
# --------------------------------------------------

EXCLUDED_TOOLS = {
    "authenticate_admin_tool",
    "process_leave_request_tool",
    "get_pending_leave_requests_admin_tool"
}

INJECTED_ARGUMENTS = {
    "employee_id",
    "session_token",
    "confirmed"
}

REQUEST_LEAVE_ARGUMENTS = {
    "leave_type",
    "days"
}


# --------------------------------------------------
# MCP Schema Helpers
# --------------------------------------------------

def get_tool_schema(tool):
    """Support both MCP SDK schema naming conventions."""

    schema = getattr(tool, "inputSchema", None)

    if schema is None:
        schema = getattr(tool, "input_schema", None)

    return schema or {}


def sanitize_tool_schema(tool):
    """Remove trusted execution arguments from the LLM-visible schema."""

    schema = dict(get_tool_schema(tool))
    properties = dict(schema.get("properties", {}))

    for field in INJECTED_ARGUMENTS:
        properties.pop(field, None)

    required = [
        field
        for field in schema.get("required", [])
        if field not in INJECTED_ARGUMENTS
    ]

    schema["properties"] = properties
    schema["required"] = required
    schema["additionalProperties"] = False

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema
        }
    }


# --------------------------------------------------
# Leave Detail Extraction
# --------------------------------------------------

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10
}


def extract_leave_type(question):
    """Extract an explicitly mentioned leave type."""

    question = question.lower()

    annual_match = re.search(r"\bannual\b", question)
    casual_match = re.search(r"\bcasual\b", question)

    if annual_match and casual_match:
        return None

    if annual_match:
        return "annual"

    if casual_match:
        return "casual"

    return None


def extract_leave_days(question):
    """Extract an explicitly mentioned number of leave days."""

    question = question.lower()

    pattern = (
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s*days?\b"
    )

    match = re.search(pattern, question)

    if not match:
        return None

    raw_value = match.group(1)

    if raw_value.isdigit():
        return int(raw_value)

    return NUMBER_WORDS[raw_value]


def is_leave_submission_intent(question):
    """Identify an intention to submit a leave request."""

    patterns = [
        r"\b(request|apply|submit|book|take)\b.*\bleave\b",
        r"\bleave\b.*\b(request|apply|submit|book)\b",
        r"\b(i want|i need|i would like|i wish)\b.*\bleave\b",
        r"\b(i am planning|i plan)\b.*\bleave\b"
    ]

    return any(
        re.search(pattern, question.lower())
        for pattern in patterns
    )


# --------------------------------------------------
# Leave Collection
# --------------------------------------------------

def collect_leave_details(state):
    """
    Combine leave information from the current message
    with details retained from previous messages.
    """

    question = state.get("question", "")

    previous_type = state.get("pending_leave_type")
    previous_days = state.get("pending_leave_days")

    current_type = extract_leave_type(question)
    current_days = extract_leave_days(question)

    # Reject contradictory leave types.
    if (
        previous_type
        and current_type
        and previous_type != current_type
    ):
        return {
            "response": (
                f"You previously requested {previous_type} leave, "
                f"but now mentioned {current_type} leave. "
                "Please confirm which leave type you want."
            ),
            "leave_collection_active": True,
            "execution_status": "leave_details_required"
        }

    leave_type = current_type or previous_type
    days = current_days if current_days is not None else previous_days

    # Validate duration.
    if days is not None and (
        isinstance(days, bool)
        or not isinstance(days, int)
        or days <= 0
    ):
        return {
            "response": "Please provide a valid positive number of leave days.",
            "leave_collection_active": True,
            "pending_leave_type": leave_type,
            "pending_leave_days": None,
            "execution_status": "leave_details_required"
        }

    # Ask only for missing details.
    missing = []

    if not leave_type:
        missing.append("leave type (annual or casual)")

    if days is None:
        missing.append("number of leave days")

    if missing:

        if len(missing) == 2:
            response = (
                "Before submitting your leave request, please specify "
                "the leave type (annual or casual) and number of leave days."
            )

        elif not leave_type:
            response = (
                "Would you like annual leave or casual leave?"
            )

        else:
            response = (
                f"How many days of {leave_type} leave would you like?"
            )

        return {
            "response": response,
            "pending_leave_type": leave_type,
            "pending_leave_days": days,
            "leave_collection_active": True,
            "execution_status": "leave_details_required"
        }

    # Both details are available.
    arguments = {
        "leave_type": leave_type,
        "days": days
    }

    logger.info(
        "Leave details collected: %s",
        arguments
    )

    return {
        "pending_leave_type": leave_type,
        "pending_leave_days": days,
        "pending_tool_name": "request_leave",
        "pending_tool_arguments": arguments,
        "requires_approval": True,
        "leave_collection_active": False,
        "execution_status": "mcp_tool_selected"
    }


# --------------------------------------------------
# MCP Argument Validation
# --------------------------------------------------

def validate_tool_arguments(tool_name, arguments, schema):
    """Validate model-generated arguments against the actual MCP schema."""

    if not isinstance(arguments, dict):
        return False, "Invalid MCP tool arguments."

    properties = schema.get("properties", {})
    allowed_arguments = set(properties.keys())

    unexpected = set(arguments.keys()) - allowed_arguments

    if unexpected:
        return (
            False,
            f"Unsupported arguments for {tool_name}: {sorted(unexpected)}"
        )

    required = set(schema.get("required", []))
    missing = required - set(arguments.keys())

    if missing:
        return (
            False,
            f"Missing required arguments for {tool_name}: {sorted(missing)}"
        )

    if tool_name == "request_leave":

        if set(arguments.keys()) - REQUEST_LEAVE_ARGUMENTS:
            return False, "Leave submission accepts only leave_type and days."

        leave_type = arguments.get("leave_type")

        if not isinstance(leave_type, str):
            return False, "Leave type must be a string."

        if leave_type.strip().lower() not in ("annual", "casual"):
            return False, "Leave type must be annual or casual."

        days = arguments.get("days")

        if (
            isinstance(days, bool)
            or not isinstance(days, int)
            or days <= 0
        ):
            return False, "Leave days must be a positive integer."

    return True, None


# --------------------------------------------------
# MCP Tool Selection Node
# --------------------------------------------------

async def mcp_node(state: AgentState) -> dict:
    """Select an MCP tool and collect missing leave details."""

    question = state["question"]

    # --------------------------------------------------
    # Continue Existing Leave Collection
    # --------------------------------------------------

    if state.get("leave_collection_active", False):

        logger.info(
            "Continuing existing leave detail collection."
        )

        return collect_leave_details(state)

    try:

        async with stdio_client(SERVER_PARAMS) as (read, write):

            async with ClientSession(read, write) as session:

                await session.initialize()

                response = await session.list_tools()

                available_tools = [
                    tool
                    for tool in response.tools
                    if tool.name not in EXCLUDED_TOOLS
                ]

                allowed_names = {
                    tool.name for tool in available_tools
                }

                tool_schemas = {
                    tool.name: get_tool_schema(tool)
                    for tool in available_tools
                }

                ollama_tools = [
                    sanitize_tool_schema(tool)
                    for tool in available_tools
                ]

                logger.info(
                    "Tools supplied to Ollama: %s",
                    json.dumps(ollama_tools, indent=2)
                )

                system_prompt = (
                    "You are an enterprise MCP tool-selection agent.\n\n"

                    "Select exactly one appropriate MCP tool for "
                    "the user's request.\n\n"

                    "GENERAL RULES:\n"
                    "1. Only select tools supplied in the tool schema.\n"
                    "2. Only provide arguments defined in that schema.\n"
                    "3. Never invent unsupported arguments.\n"
                    "4. Never generate employee IDs or session tokens.\n"
                    "5. Never generate confirmation values.\n"
                    "6. Never select administrator-only operations.\n"
                    "7. Do not execute tools yourself.\n\n"

                    "LEAVE SUBMISSION RULES:\n"
                    "The request_leave tool accepts exactly two "
                    "model-generated arguments:\n"
                    "- leave_type: annual or casual\n"
                    "- days: positive integer\n\n"

                    "Never invent missing leave details.\n"
                    "If the user has not provided the required details, "
                    "select request_leave only when appropriate. "
                    "The application will collect missing information.\n\n"

                    "Do not assume employee confirmation.\n\n"

                    "ADMINISTRATOR OPERATIONS:\n"
                    "Never select administrator approval, rejection "
                    "or administrator authentication tools.\n\n"

                    "If no appropriate tool can be selected, "
                    "respond normally."
                )

                messages = [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": question
                    }
                ]

                result = generate_chat_response(
                    messages,
                    tools=ollama_tools
                )

                logger.info(
                    "Ollama MCP response: %s",
                    json.dumps(result, indent=2)
                )

                tool_calls = result.get("tool_calls", [])

                if not tool_calls:

                    return {
                        "response": result.get(
                            "content",
                            "No suitable enterprise operation was selected."
                        ),
                        "execution_status": "mcp_no_tool_selected"
                    }

                if len(tool_calls) != 1:

                    return {
                        "error": "Multiple MCP tool calls are not supported.",
                        "execution_status": "failed"
                    }

                function = tool_calls[0].get("function", {})

                tool_name = function.get("name")
                arguments = function.get("arguments", {})

                if tool_name not in allowed_names:

                    return {
                        "error": "The selected MCP tool is not permitted.",
                        "execution_status": "failed"
                    }

                if isinstance(arguments, str):
                    arguments = json.loads(arguments)

                if not isinstance(arguments, dict):

                    return {
                        "error": "Invalid MCP tool arguments.",
                        "execution_status": "failed"
                    }

                if INJECTED_ARGUMENTS.intersection(arguments):

                    logger.warning(
                        "Ollama supplied protected MCP arguments."
                    )

                    return {
                        "error": "The model supplied protected arguments.",
                        "execution_status": "failed"
                    }

                # --------------------------------------------------
                # Leave-Specific Multi-Turn Collection
                # --------------------------------------------------

                if tool_name == "request_leave":

                    # Use explicit user-provided information.
                    # Do not trust model-generated leave defaults.
                    return collect_leave_details(state)

                # --------------------------------------------------
                # Validate Other MCP Tools
                # --------------------------------------------------

                valid, validation_error = validate_tool_arguments(
                    tool_name,
                    arguments,
                    tool_schemas[tool_name]
                )

                if not valid:

                    logger.warning(
                        "MCP argument validation failed: %s",
                        validation_error
                    )

                    return {
                        "error": validation_error,
                        "execution_status": "failed"
                    }

                logger.info(
                    "Selected MCP tool: %s",
                    tool_name
                )

                logger.info(
                    "Validated MCP arguments: %s",
                    arguments
                )

                return {
                    "pending_tool_name": tool_name,
                    "pending_tool_arguments": arguments,
                    "requires_approval": False,
                    "execution_status": "mcp_tool_selected"
                }

    except Exception as error:

        logger.exception("MCP tool selection failed.")

        return {
            "error": f"MCP tool selection failed: {error}",
            "execution_status": "failed"
        }
