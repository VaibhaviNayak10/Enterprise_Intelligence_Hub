
import asyncio

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters


async def main():
    params = StdioServerParameters(
        command="python",
        args=["-m", "src.mcp_servers.enterprise_server"]
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            response = await session.list_tools()

            print("\nAVAILABLE MCP TOOLS")
            print("=" * 50)

            for tool in response.tools:
                schema = (
                    getattr(tool, "inputSchema", None)
                    or getattr(tool, "input_schema", None)
                )

                print(f"\nTool: {tool.name}")
                print(f"Description: {tool.description}")
                print(f"Schema: {schema}")


if __name__ == "__main__":
    asyncio.run(main())
