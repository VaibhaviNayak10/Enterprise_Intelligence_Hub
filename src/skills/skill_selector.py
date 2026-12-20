
import json
import re

from llm import generate_response
from src.skills.skill_discovery import discover_skills


def select_skill(query, skills=None):
    """
    Select the most appropriate skill using the local LLM.

    Args:
        query: Employee's question.
        skills: Previously discovered skills.
               If None, discover skills automatically.

    Returns:
        Dictionary containing selected_skill and reason.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    query = query.strip()

    # Discover available skills if not provided
    if skills is None:
        skills = discover_skills()

    if not skills:
        return {
            "selected_skill": None,
            "reason": "No skills are currently available."
        }

    # Prepare skill descriptions for the LLM
    skill_information = []

    for skill in skills:
        skill_information.append(
            f"Name: {skill['name']}\n"
            f"Description: {skill['description']}"
        )

    available_skills = "\n\n".join(skill_information)

    # Construct the selection prompt
    prompt = f"""
You are an intelligent enterprise AI skill selector.

Your task is to identify which available skill
is most relevant to the employee's question.

AVAILABLE SKILLS:

{available_skills}

EMPLOYEE QUESTION:
{query}

INSTRUCTIONS:

1. Understand the intent of the employee's question.
2. Select the single most relevant available skill.
3. Do not select a skill if none are relevant.
4. Never invent a skill name.
5. Return only valid JSON.
6. Do not include Markdown code fences.

OUTPUT FORMAT:

{{
    "selected_skill": "skill_name or null",
    "reason": "Brief explanation"
}}
"""

    # Get selection from Ollama
    response = generate_response(prompt)

    if not isinstance(response, str) or not response.strip():
        return {
            "selected_skill": None,
            "reason": "The LLM returned an empty response."
        }

    # Extract JSON from the response
    try:
        match = re.search(r"\{.*\}", response, re.DOTALL)

        if not match:
            raise ValueError("No JSON object found.")

        result = json.loads(match.group(0))

        selected_skill = result.get("selected_skill")
        reason = result.get("reason", "")

        # Handle no matching skill
        if selected_skill is None:
            return {
                "selected_skill": None,
                "reason": reason or "No suitable skill found."
            }

        # Validate selected skill
        valid_skill_names = {
            skill["name"] for skill in skills
        }

        if selected_skill not in valid_skill_names:
            return {
                "selected_skill": None,
                "reason": "LLM selected an unavailable skill."
            }

        return {
            "selected_skill": selected_skill,
            "reason": reason
        }

    except (ValueError, json.JSONDecodeError):
        return {
            "selected_skill": None,
            "reason": "Unable to parse the LLM selection."
        }


if __name__ == "__main__":

    test_queries = [
        "What is the meal reimbursement limit?",
        "Can I carry forward unused annual leave?",
        "What is the employee probation period?",
        "What is the company working week?"
    ]

    skills = discover_skills()

    for query in test_queries:

        print("\nQuestion:", query)

        result = select_skill(query, skills)

        print("Selected Skill:", result["selected_skill"])
        print("Reason:", result["reason"])

        print("-" * 60)
