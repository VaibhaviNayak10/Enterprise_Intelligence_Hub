
from pathlib import Path


# Locate the project's root skills directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = PROJECT_ROOT / "skills"


def load_skill(skill_name):
    """
    Load the complete instructions of a selected skill.

    Args:
        skill_name: Name of the skill to load.

    Returns:
        Complete SKILL.md content as a string.
    """

    if not isinstance(skill_name, str) or not skill_name.strip():
        raise ValueError("Skill name must be a non-empty string.")

    skill_name = skill_name.strip()

    # Prevent directory traversal
    if Path(skill_name).name != skill_name or skill_name in {".", ".."}:
        raise ValueError("Invalid skill name.")

    skill_file = SKILLS_DIR / skill_name / "SKILL.md"

    if not skill_file.is_file():
        raise FileNotFoundError(
            f"Skill '{skill_name}' does not exist."
        )

    try:
        content = skill_file.read_text(encoding="utf-8")

    except OSError as error:
        raise RuntimeError(
            f"Unable to read skill '{skill_name}'."
        ) from error

    if not content.strip():
        raise ValueError(
            f"Skill '{skill_name}' is empty."
        )

    return content


if __name__ == "__main__":

    skill_name = "reimbursement"

    try:
        instructions = load_skill(skill_name)

        print(f"\nLoaded Skill: {skill_name}")
        print("-" * 50)
        print(instructions)

    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print("Error:", error)
