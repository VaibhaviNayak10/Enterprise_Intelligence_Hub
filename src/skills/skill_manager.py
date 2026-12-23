
from src.skills.skill_discovery import discover_skills
from src.skills.skill_selector import select_skill
from src.skills.skill_loader import load_skill


def manage_skill(query):

    # Step 1: Discover available skills
    skills = discover_skills()

    # Step 2: Select the appropriate skill
    selection = select_skill(query, skills)

    selected_skill = selection["selected_skill"]

    # Step 3: Handle no matching skill
    if selected_skill is None:
        return {
            "skill": None,
            "instructions": None,
            "reason": selection["reason"]
        }

    # Step 4: Load selected skill instructions
    instructions = load_skill(selected_skill)

    return {
        "skill": selected_skill,
        "instructions": instructions,
        "reason": selection["reason"]
    }


if __name__ == "__main__":

    question = "What is the meal reimbursement limit?"

    result = manage_skill(question)

    print("\nSelected Skill:", result["skill"])
    print("\nReason:", result["reason"])
    print("\nLoaded Instructions:")
    print(result["instructions"])
