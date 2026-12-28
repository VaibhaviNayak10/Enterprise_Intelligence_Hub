
from src.agents.state import AgentState


state: AgentState = {
    "question": "What is the annual leave policy?",
    "query_type": "knowledge",
    "selected_skill": "hr-policy",
    "skill_instructions": "Follow HR policy instructions.",
    "retrieved_documents": [],
    "compressed_context": "",
    "mcp_tool_calls": [],
    "tool_results": [],
    "requires_approval": False,
    "approval_status": None,
    "response": None,
    "error": None,
    "execution_status": "initialized"
}

print("AgentState initialized successfully.")

for key, value in state.items():
    print(f"{key}: {value}")
