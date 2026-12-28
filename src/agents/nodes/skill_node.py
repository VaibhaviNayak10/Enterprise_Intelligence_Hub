
import logging

from src.skills.skill_manager import manage_skill
from src.agents.state import AgentState


logger = logging.getLogger(__name__)


def skill_node(state: AgentState) -> dict:

    question = state["question"]

    logger.info("Selecting Agent Skill...")

    try:
        skill_result = manage_skill(question)

        selected_skill = skill_result["skill"]
        skill_instructions = skill_result["instructions"]

        if selected_skill:
            logger.info(
                "Selected Agent Skill: %s",
                selected_skill
            )
        else:
            logger.info(
                "No matching skill found: %s",
                skill_result["reason"]
            )

        return {
            "selected_skill": selected_skill,
            "skill_instructions": skill_instructions,
            "execution_status": "skill_selected"
        }

    except Exception as error:

        logger.exception("Agent Skill selection failed.")

        return {
            "error": f"Skill selection failed: {error}",
            "execution_status": "failed"
        }
