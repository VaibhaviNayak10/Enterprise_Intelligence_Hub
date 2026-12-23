
import asyncio
import logging

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from llm import generate_chat_response
from src.skills.skill_manager import manage_skill


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


server_params = StdioServerParameters(
    command="python",
    args=["-m", "src.mcp_servers.enterprise_server"]
)


def is_enterprise_query(question):

    enterprise_keywords = [
        "company",
        "employee",
        "hr policy",
        "leave",
        "reimbursement",
        "salary",
        "probation",
        "attendance",
        "working hours",
        "working week",
        "holiday",
        "benefits",
        "handbook",
        "casual leave",
        "annual leave",
        "travel expenses",
        "company policy",
        "leave balance"
    ]

    question = question.lower()

    return any(
        keyword in question
        for keyword in enterprise_keywords
    )


def convert_mcp_tools(mcp_tools):

    ollama_tools = []

    for tool in mcp_tools:

        ollama_tools.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema
            }
        })

    return ollama_tools


def extract_tool_text(result):

    if result.is_error:
        return "Error: MCP tool execution failed."

    text_parts = []

    for item in result.content:

        if hasattr(item, "text"):
            text_parts.append(item.text)

    return "\n".join(text_parts)


def format_leave_balance(tool_result):

    return tool_result


def confirm_sensitive_action(tool_name, arguments):

    """
    Ask the user to confirm leave submission,
    approval, or rejection before executing the MCP tool.
    """

    if tool_name == "request_leave":

        print("\nLeave Request Details")
        print("---------------------")

        print("Employee ID:", arguments.get("employee_id"))
        print("Leave Type:", arguments.get("leave_type"))
        print("Days Requested:", arguments.get("days"))

        confirmation_message = (
            "\nDo you confirm submitting this leave request? (yes/no): "
        )

    elif tool_name == "process_leave_request_tool":

        decision = arguments.get("decision", "").strip().lower()

        if decision in ["approved", "approval"]:
            arguments["decision"] = "approve"

        elif decision in ["rejected", "rejection"]:
            arguments["decision"] = "reject"

        print("\nLeave Approval/Rejection Details")
        print("--------------------------------")

        print("Request ID:", arguments.get("request_id"))
        print("Decision:", arguments.get("decision"))

        confirmation_message = (
            "\nDo you confirm this approval/rejection action? (yes/no): "
        )

    else:

        return True

    confirmation = input(
        confirmation_message
    ).strip().lower()

    if confirmation not in ["yes", "y"]:

        print("\nAction cancelled by user.")
        return False

    arguments["confirmed"] = True

    return True


async def main():

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            print("\nConnected to Enterprise MCP Server.")

            # Discover MCP tools
            tools_response = await session.list_tools()

            mcp_tools = tools_response.tools

            print("\nAvailable MCP Tools:")

            for tool in mcp_tools:
                print("-", tool.name)

            ollama_tools = convert_mcp_tools(mcp_tools)

            # Get user question
            question = input(
                "\nAsk your enterprise assistant: "
            ).strip()

            if not question:
                print("Please enter a valid question.")
                return

            # Agent Skill selection
            print("\nSelecting Agent Skill...")

            skill_result = manage_skill(question)

            selected_skill = skill_result["skill"]
            skill_instructions = skill_result["instructions"]

            if selected_skill:
                print("Selected Skill:", selected_skill)

            else:
                print("No matching Agent Skill found.")

            # Build system prompt
            system_prompt = f"""
You are an Enterprise Intelligence Assistant.

Your task is to answer employee questions accurately.

Selected Agent Skill:
{selected_skill or "None"}

Agent Skill Instructions:
{skill_instructions or "No specific skill instructions available."}

Rules:
1. Use MCP tools when enterprise information is required.
2. Never invent employee information or company policies.
3. Follow the instructions of the selected Agent Skill.
4. Use tool results as the source of truth.
5. Do not request information the user has already provided.
"""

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

            # General question routing
            if not is_enterprise_query(question):

                print("\nGeneral question detected.")

                response = generate_chat_response(messages)

                print("\nEnterprise Assistant:")
                print(
                    response.get(
                        "content",
                        "No response generated."
                    )
                )

                return

            print("\nEnterprise question detected.")
            print("Ollama is analyzing available MCP tools...")

            # Ask Ollama to select MCP tool
            response = generate_chat_response(
                messages,
                tools=ollama_tools
            )

            tool_calls = response.get("tool_calls", [])

            if not tool_calls:

                print("\nNo MCP tool selected.")

                print("\nEnterprise Assistant:")
                print(
                    response.get(
                        "content",
                        "No response generated."
                    )
                )

                return

            # Execute MCP tool calls
            tool_results = []

            available_tool_names = {
                tool.name for tool in mcp_tools
            }

            for tool_call in tool_calls:

                function_data = tool_call.get("function", {})

                tool_name = function_data.get("name")
                arguments = function_data.get("arguments", {})

                if tool_name not in available_tool_names:

                    print("Invalid MCP tool requested:", tool_name)
                    continue

                if not isinstance(arguments, dict):

                    print("Invalid tool arguments.")
                    continue

                print("\nOllama selected tool:", tool_name)
                print("Arguments:", arguments)

                # Human confirmation for sensitive actions
                if tool_name in [
                    "request_leave",
                    "process_leave_request_tool"
                ]:

                    confirmed = confirm_sensitive_action(
                        tool_name,
                        arguments
                    )

                    if not confirmed:
                        continue

                # Execute MCP tool
                result = await session.call_tool(
                    name=tool_name,
                    arguments=arguments
                )

                tool_result = extract_tool_text(result)

                print("\nMCP Tool Result:")
                print(tool_result)

                tool_results.append({
                    "name": tool_name,
                    "result": tool_result
                })

            if not tool_results:

                print("\nNo valid MCP tool results received.")
                return

            # Deterministic response for leave balance
            leave_result = next(
                (
                    item["result"]
                    for item in tool_results
                    if item["name"] == "check_leave_balance"
                ),
                None
            )

            if leave_result is not None:

                print("\nEnterprise Assistant:")
                print(format_leave_balance(leave_result))

                return

            # Deterministic responses for leave write operations
            write_result = next(
                (
                    item["result"]
                    for item in tool_results
                    if item["name"] in [
                        "request_leave",
                        "process_leave_request_tool"
                    ]
                ),
                None
            )

            if write_result is not None:

                print("\nEnterprise Assistant:")
                print(write_result)

                return

            # LLM final response for other MCP tools
            final_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an enterprise assistant. "
                        "Answer using ONLY the MCP tool results below. "
                        "Do not invent facts, numbers, names, or policies. "
                        "If the results do not answer the question, "
                        "clearly state that."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Original question: {question}\n\n"
                        f"MCP tool results:\n{tool_results}\n\n"
                        "Provide a concise and accurate answer."
                    )
                }
            ]

            print("\nGenerating final response...")

            final_response = generate_chat_response(final_messages)

            print("\nEnterprise Assistant:")

            print(
                final_response.get(
                    "content",
                    "No response generated."
                )
            )


if __name__ == "__main__":

    asyncio.run(main())
